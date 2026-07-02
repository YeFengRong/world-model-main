"""Commit human-approved report Markdown to a branch and open a pull request.

This script is the only part of the workflow that writes report files. It does
not use generated text from the review issue body directly; instead, it extracts
the Markdown that an owner, member, or collaborator explicitly approved in an
issue comment that starts with ``/approve-ai-draft``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from common import WorkflowError as CommonWorkflowError
from common import extract_metadata_from_review_body
from common import markdown_fence


APPROVAL_COMMAND = "/approve-ai-draft"
REVIEW_LABEL = "ai-review"
COMMITTED_LABEL = "ai-committed"
ALLOWED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
METADATA_MARKER_START = "<!-- AI_REPORT_METADATA_START -->"
METADATA_MARKER_END = "<!-- AI_REPORT_METADATA_END -->"
METADATA_REQUIRED_FIELDS = (
    "repo",
    "report_id",
    "target_file",
    "section_title",
    "source_task_issue",
)


class WorkflowError(RuntimeError):
    """Raised when the workflow should fail with a clear operator message."""


def main() -> None:
    """Run the approval workflow and convert expected failures to readable logs."""

    try:
        event = load_event()
        issue = event.get("issue") or {}
        comment = event.get("comment") or {}
        repository = event.get("repository") or {}
        repo_full_name = require_string(repository, "full_name", "repository.full_name")

        validate_review_issue(issue, comment)
        metadata = extract_metadata(require_string(issue, "body", "issue.body"))
        approved_files = extract_approved_files(require_string(comment, "body", "comment.body"), metadata)

        if metadata["repo"] != repo_full_name:
            raise WorkflowError(
                f"Review issue metadata targets repo {metadata['repo']!r}, but this workflow is running "
                f"in {repo_full_name!r}."
            )

        repo_root = Path.cwd().resolve()
        branch_name = build_branch_name(metadata["report_id"], metadata["source_task_issue"])

        prepare_branch(branch_name)
        write_approved_files(repo_root, approved_files)
        commit_report_files(list(approved_files), metadata["report_id"], metadata["source_task_issue"])
        push_branch(branch_name)

        github = GitHubClient(repo_full_name)
        pull_request = github.create_pull_request(
            title=f"Approve AI draft for {metadata['report_id']} - {metadata['section_title']}",
            head=branch_name,
            base=os.environ.get("GITHUB_BASE_BRANCH", "main"),
            body=build_pull_request_body(metadata, issue, comment),
        )
        pull_request_url = require_string(pull_request, "html_url", "pull_request.html_url")
        auto_merge_message = github.try_enable_auto_merge(pull_request)

        review_issue_number = require_int(issue, "number", "issue.number")
        github.create_issue_comment(
            review_issue_number,
            "\n".join(
                [
                    f"Committed the approved report Markdown and opened pull request: {pull_request_url}",
                    "",
                    auto_merge_message,
                ]
            ),
        )
        github.add_labels(review_issue_number, [COMMITTED_LABEL])

        print(f"Opened pull request: {pull_request_url}")
    except WorkflowError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        raise SystemExit(1) from exc


def load_event() -> dict[str, Any]:
    """Load the GitHub Actions event payload from ``GITHUB_EVENT_PATH``."""

    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise WorkflowError("GITHUB_EVENT_PATH is not set.")

    try:
        with Path(event_path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise WorkflowError(f"GitHub event file does not exist: {event_path}") from exc
    except json.JSONDecodeError as exc:
        raise WorkflowError(f"GitHub event file is not valid JSON: {event_path}") from exc


def validate_review_issue(issue: dict[str, Any], comment: dict[str, Any]) -> None:
    """Re-check issue-comment filters inside Python to protect manual runs."""

    body = require_string(comment, "body", "comment.body")
    if not body.startswith(APPROVAL_COMMAND):
        raise WorkflowError(f"Approval comment must start with {APPROVAL_COMMAND!r}.")

    association = require_string(comment, "author_association", "comment.author_association")
    if association not in ALLOWED_ASSOCIATIONS:
        allowed = ", ".join(sorted(ALLOWED_ASSOCIATIONS))
        raise WorkflowError(f"Approval author association {association!r} is not allowed. Allowed: {allowed}.")

    labels = issue_label_names(issue)
    if REVIEW_LABEL not in labels:
        raise WorkflowError(f"The issue must have the {REVIEW_LABEL!r} label.")
    if COMMITTED_LABEL in labels:
        raise WorkflowError(f"The issue already has the {COMMITTED_LABEL!r} label.")


def issue_label_names(issue: dict[str, Any]) -> set[str]:
    """Return normalized label names from a GitHub issue object."""

    labels = issue.get("labels")
    if not isinstance(labels, list):
        return set()

    names: set[str] = set()
    for label in labels:
        if isinstance(label, dict) and isinstance(label.get("name"), str):
            names.add(label["name"])
    return names


def extract_approved_markdown(comment_body: str) -> str:
    """Extract the exact Markdown approved by the issue comment.

    The preferred format is a fenced ``markdown`` block after the approval
    command. As a convenience for short sections, plain text after the first
    command line is also accepted.
    """

    if not comment_body.startswith(APPROVAL_COMMAND):
        raise WorkflowError(f"Approval comment must start with {APPROVAL_COMMAND!r}.")

    remainder = comment_body[len(APPROVAL_COMMAND) :].strip()
    if not remainder:
        raise WorkflowError("Approval comment did not include approved Markdown after the command.")

    fenced_match = re.search(
        r"(?P<fence>`{3,})(?:markdown|md)?[ \t]*\n(?P<content>.*?)\n(?P=fence)",
        remainder,
        flags=re.DOTALL | re.IGNORECASE,
    )
    approved = fenced_match.group("content") if fenced_match else remainder
    approved = approved.replace("\r\n", "\n").replace("\r", "\n").strip()

    if not approved:
        raise WorkflowError("Approved Markdown is empty after parsing the approval comment.")
    return approved + "\n"


def extract_approved_files(comment_body: str, metadata: dict[str, Any]) -> dict[str, str]:
    """Extract approved Markdown for every target file in the review metadata.

    Multi-file approvals use explicit ``AI_APPROVED_FILE`` markers. The
    historical single-file approval format remains valid when the review issue
    has only one target file.
    """

    target_files = target_files_from_metadata(metadata)
    marker_pattern = re.compile(
        r"<!--\s*AI_APPROVED_FILE:\s*(?P<path>.*?)\s*-->\s*"
        r"(?P<fence>`{3,})(?:markdown|md)?[ \t]*\n(?P<content>.*?)\n(?P=fence)",
        flags=re.DOTALL | re.IGNORECASE,
    )
    matches = list(marker_pattern.finditer(comment_body))

    if not matches:
        if len(target_files) != 1:
            raise WorkflowError(
                "Multi-file approval comments must include one AI_APPROVED_FILE marker for each target file."
            )
        return {target_files[0]: extract_approved_markdown(comment_body)}

    approved: dict[str, str] = {}
    for match in matches:
        path = match.group("path").strip()
        content = match.group("content").replace("\r\n", "\n").replace("\r", "\n").strip()
        if not content:
            raise WorkflowError(f"Approved Markdown block for {path!r} is empty.")
        if path in approved:
            raise WorkflowError(f"Approval comment contains duplicate Markdown for {path!r}.")
        approved[path] = content + "\n"

    expected = set(target_files)
    actual = set(approved)
    if actual != expected:
        raise WorkflowError(
            "Approval comment must include exactly the target files from the review issue metadata. "
            f"Expected: {sorted(expected)}. Found: {sorted(actual)}."
        )
    return approved


def target_files_from_metadata(metadata: dict[str, Any]) -> list[str]:
    """Return the normalized target file list from review metadata."""

    target_files = metadata.get("target_files")
    if isinstance(target_files, list) and target_files and all(isinstance(item, str) for item in target_files):
        return target_files
    target_file = metadata.get("target_file")
    if isinstance(target_file, str) and target_file.strip():
        return [target_file]
    raise WorkflowError("Review issue metadata must include target_files or target_file.")


def extract_metadata(issue_body: str) -> dict[str, Any]:
    """Extract and validate machine-readable metadata from the review issue."""

    try:
        return extract_metadata_from_review_body(issue_body)
    except CommonWorkflowError as exc:
        raise WorkflowError(str(exc)) from exc


def safe_repo_path(repo_root: Path, repo_path: str) -> Path:
    """Resolve a repository-relative path and reject traversal attempts."""

    candidate = Path(repo_path)
    if candidate.is_absolute() or candidate.drive:
        raise WorkflowError(f"Repository path must be relative, got: {repo_path}")

    resolved = (repo_root / candidate).resolve()
    if not resolved.is_relative_to(repo_root):
        raise WorkflowError(f"Repository path escapes the checkout: {repo_path}")
    return resolved


def build_branch_name(report_id: str, source_task_issue: int) -> str:
    """Build the required branch name with a sanitized report identifier."""

    safe_report_id = re.sub(r"[^A-Za-z0-9._-]+", "-", report_id).strip("-")
    if not safe_report_id:
        raise WorkflowError("Report identifier cannot be converted into a safe branch name.")
    return f"ai/{safe_report_id}/task-{source_task_issue}"


def prepare_branch(branch_name: str) -> None:
    """Create the approval branch from the configured base branch."""

    base_branch = os.environ.get("GITHUB_BASE_BRANCH", "main")
    run_git(["fetch", "origin", base_branch])

    remote_check = subprocess.run(
        ["git", "ls-remote", "--exit-code", "--heads", "origin", branch_name],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if remote_check.returncode == 0:
        raise WorkflowError(f"Remote branch already exists: {branch_name}")
    if remote_check.returncode not in {0, 2}:
        raise WorkflowError(f"Unable to check remote branch {branch_name!r}: {remote_check.stderr.strip()}")

    run_git(["checkout", "-B", branch_name, f"origin/{base_branch}"])


def write_approved_files(repo_root: Path, approved_files: dict[str, str]) -> None:
    """Write each human-approved Markdown block to its repository file."""

    for repo_path, approved_markdown in approved_files.items():
        target_path = safe_repo_path(repo_root, repo_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_text(approved_markdown, encoding="utf-8", newline="\n")


def commit_report_files(target_files: list[str], report_id: str, source_task_issue: int) -> None:
    """Stage and commit approved report files, failing on empty changes."""

    status = run_git(["status", "--short", "--", *target_files], capture_output=True)
    if not status.strip():
        raise WorkflowError("Approved Markdown did not change any target file; no pull request was opened.")

    run_git(["add", "--", *target_files])
    run_git(["commit", "-m", f"Approve AI draft for {report_id} task #{source_task_issue}"])


def push_branch(branch_name: str) -> None:
    """Push the newly created approval branch to the GitHub remote."""

    run_git(["push", "--set-upstream", "origin", branch_name])


def run_git(args: list[str], capture_output: bool = False) -> str:
    """Run a Git command and raise a workflow error on failure."""

    result = subprocess.run(
        ["git", *args],
        text=True,
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise WorkflowError(f"Git command failed: git {' '.join(args)}\n{stderr}")
    return result.stdout if capture_output and result.stdout else ""


def build_pull_request_body(
    metadata: dict[str, Any],
    issue: dict[str, Any],
    comment: dict[str, Any],
) -> str:
    """Create a concise pull request description with traceability links."""

    review_issue_url = require_string(issue, "html_url", "issue.html_url")
    approval_comment_url = require_string(comment, "html_url", "comment.html_url")
    source_task_issue = metadata["source_task_issue"]

    return (
        "This pull request writes human-approved Markdown from an AI draft review workflow.\n\n"
        f"- Report: `{metadata['report_id']}`\n"
        f"- Target files: {', '.join(f'`{path}`' for path in target_files_from_metadata(metadata))}\n"
        f"- Section: {metadata['section_title']}\n"
        f"- Source task issue: #{source_task_issue}\n"
        f"- Review issue: {review_issue_url}\n"
        f"- Approval comment: {approval_comment_url}\n"
        "\nAuto-merge is requested by the approval workflow after this pull request is opened.\n"
    )


class GitHubClient:
    """Small GitHub REST client that uses the Actions-provided token."""

    def __init__(self, repo_full_name: str) -> None:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise WorkflowError("GITHUB_TOKEN is not set.")

        self.repo_full_name = repo_full_name
        self.token = token
        self.api_url = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")

    def create_pull_request(self, title: str, head: str, base: str, body: str) -> dict[str, Any]:
        """Open a pull request from the approval branch into the base branch."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/pulls",
            {
                "title": title,
                "head": head,
                "base": base,
                "body": body,
                "maintainer_can_modify": True,
            },
        )

    def create_issue_comment(self, issue_number: int, body: str) -> dict[str, Any]:
        """Add a comment to a review issue."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/comments",
            {"body": body},
        )

    def add_labels(self, issue_number: int, labels: list[str]) -> dict[str, Any]:
        """Add labels to an issue without replacing existing labels."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/labels",
            {"labels": labels},
        )

    def try_enable_auto_merge(self, pull_request: dict[str, Any]) -> str:
        """Attempt to enable GitHub auto-merge for the created pull request."""

        if os.environ.get("AUTO_MERGE_ENABLED", "true").strip().lower() in {"0", "false", "no", "off"}:
            return "Auto-merge was not requested because AUTO_MERGE_ENABLED is false."

        pull_request_node_id = pull_request.get("node_id")
        if not isinstance(pull_request_node_id, str) or not pull_request_node_id:
            return "Auto-merge could not be enabled because the pull request response did not include node_id."

        merge_method = os.environ.get("AUTO_MERGE_METHOD", "SQUASH").strip().upper()
        if merge_method not in {"MERGE", "SQUASH", "REBASE"}:
            return f"Auto-merge could not be enabled because AUTO_MERGE_METHOD={merge_method!r} is invalid."

        mutation = """
        mutation EnablePullRequestAutoMerge($pullRequestId: ID!, $mergeMethod: PullRequestMergeMethod!) {
          enablePullRequestAutoMerge(input: {pullRequestId: $pullRequestId, mergeMethod: $mergeMethod}) {
            pullRequest {
              url
              autoMergeRequest {
                enabledAt
                mergeMethod
              }
            }
          }
        }
        """
        try:
            self.request_graphql(
                mutation,
                {"pullRequestId": pull_request_node_id, "mergeMethod": merge_method},
            )
        except WorkflowError as exc:
            return (
                "Auto-merge was requested but GitHub did not enable it. "
                f"The pull request remains open for manual merge. Error: {exc}"
            )
        return f"Auto-merge was enabled with merge method `{merge_method}`."

    @property
    def encoded_repo(self) -> str:
        """Return the repository path encoded for a REST URL."""

        owner, repo = self.repo_full_name.split("/", 1)
        return f"{quote(owner, safe='')}/{quote(repo, safe='')}"

    def request_json(self, method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one JSON request to GitHub and decode the response body."""

        data = json.dumps(payload).encode("utf-8")
        request = Request(
            f"{self.api_url}{path}",
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

        try:
            with urlopen(request, timeout=30) as response:
                response_body = response.read().decode("utf-8")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise WorkflowError(f"GitHub API request failed with HTTP {exc.code}: {error_body}") from exc
        except URLError as exc:
            raise WorkflowError(f"GitHub API request failed: {exc.reason}") from exc

        try:
            decoded = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise WorkflowError("GitHub API response was not valid JSON.") from exc

        if not isinstance(decoded, dict):
            raise WorkflowError("GitHub API response JSON was not an object.")
        return decoded

    def request_graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        """Send one GraphQL request to GitHub and return the decoded response."""

        decoded = self.request_json("POST", "/graphql", {"query": query, "variables": variables})
        errors = decoded.get("errors")
        if errors:
            raise WorkflowError(json.dumps(errors, sort_keys=True))
        data = decoded.get("data")
        if not isinstance(data, dict):
            raise WorkflowError("GitHub GraphQL response did not include a data object.")
        return data


def require_string(source: dict[str, Any], key: str, context: str) -> str:
    """Read a required string field from a JSON object."""

    value = source.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"Missing required string field: {context}")
    return value


def require_int(source: dict[str, Any], key: str, context: str) -> int:
    """Read a required integer field from a JSON object."""

    value = source.get(key)
    if not isinstance(value, int):
        raise WorkflowError(f"Missing required integer field: {context}")
    return value


if __name__ == "__main__":
    main()
