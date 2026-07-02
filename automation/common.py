"""Shared helpers for the AI-assisted GitHub report workflow.

The two workflow entry points deliberately share parsing, path validation,
metadata extraction, Markdown fencing, and GitHub API code. Centralizing these
behaviors reduces the probability that Workflow A and Workflow B interpret the
same issue body differently, which is important because Workflow B is allowed to
write report files after human approval.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


TASK_LABEL = "ai-report-task"
CREATED_LABEL = "ai-draft-created"
REVIEW_LABEL = "ai-review"
COMMITTED_LABEL = "ai-committed"
ERROR_LABEL = "ai-error"

APPROVAL_COMMAND = "/approve-ai-draft"
DEFAULT_BASE_BRANCH = "main"
DEFAULT_DRAFT_MODEL = "gpt-5.5"
DEFAULT_REVIEWER_MODEL = "gpt-5.4-mini"
DEFAULT_ANTHROPIC_MODEL = "claude-fable-5"

METADATA_MARKER_START = "<!-- AI_REPORT_METADATA_START -->"
METADATA_MARKER_END = "<!-- AI_REPORT_METADATA_END -->"

BASE_REQUIRED_TASK_FIELDS = (
    "repo",
    "report_id",
    "instruction_file",
    "background_file",
    "section_title",
    "task",
)
REQUIRED_TASK_FIELDS = (*BASE_REQUIRED_TASK_FIELDS, "target_file")
OPTIONAL_TASK_FIELDS = (
    "target_files",
    "max_rounds",
    "quality_bar",
)

REQUIRED_METADATA_FIELDS = (
    "repo",
    "report_id",
    "target_files",
    "section_title",
    "source_task_issue",
)


class WorkflowError(RuntimeError):
    """Raised when a workflow cannot safely continue."""


@dataclass(frozen=True)
class ReportTask:
    """A normalized report drafting task parsed from a GitHub issue."""

    repo: str
    report_id: str
    instruction_file: str
    background_file: str
    target_file: str
    target_files: tuple[str, ...]
    section_title: str
    task: str
    max_rounds: int | None
    quality_bar: str
    source_task_issue: int
    source_task_title: str
    source_task_url: str


def load_event() -> dict[str, Any]:
    """Load the GitHub Actions event payload from ``GITHUB_EVENT_PATH``."""

    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise WorkflowError("GITHUB_EVENT_PATH is not set.")

    try:
        with Path(event_path).open("r", encoding="utf-8") as handle:
            event = json.load(handle)
    except FileNotFoundError as exc:
        raise WorkflowError(f"GitHub event file does not exist: {event_path}") from exc
    except json.JSONDecodeError as exc:
        raise WorkflowError(f"GitHub event file is not valid JSON: {event_path}") from exc

    if not isinstance(event, dict):
        raise WorkflowError("GitHub event JSON must be an object.")
    return event


def event_repository_full_name(event: dict[str, Any]) -> str:
    """Read the repository name, preferring the Actions environment variable."""

    environment_repo = os.environ.get("GITHUB_REPOSITORY")
    if environment_repo:
        return environment_repo

    repository = event.get("repository")
    if isinstance(repository, dict):
        return require_string(repository, "full_name", "repository.full_name")
    raise WorkflowError("GitHub event payload does not include repository.full_name.")


def issue_label_names(issue: dict[str, Any]) -> set[str]:
    """Return the set of label names attached to a GitHub issue object."""

    labels = issue.get("labels")
    if not isinstance(labels, list):
        return set()

    names: set[str] = set()
    for label in labels:
        if isinstance(label, dict) and isinstance(label.get("name"), str):
            names.add(label["name"])
    return names


def parse_issue_fields(body: str) -> dict[str, str]:
    """Parse the report task fields from simple Markdown issue content.

    The parser accepts direct ``key: value`` lines, bullet-list lines, and simple
    two-column Markdown table rows. It intentionally ignores unrelated prose so
    that task issues can include additional human notes without breaking the
    automation.
    """

    fields: dict[str, str] = {}
    line_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?(?:\*\*)?([A-Za-z_][A-Za-z0-9_-]*)(?:\*\*)?\s*[:=]\s*(.*?)\s*$"
    )
    table_pattern = re.compile(r"^\s*\|\s*([A-Za-z_][A-Za-z0-9_-]*)\s*\|\s*(.*?)\s*\|\s*$")

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        match = line_pattern.match(line) or table_pattern.match(line)
        if not match:
            continue

        key = normalize_field_name(match.group(1))
        value = clean_field_value(match.group(2))
        if key in {*BASE_REQUIRED_TASK_FIELDS, "target_file", *OPTIONAL_TASK_FIELDS} and value and not looks_like_table_separator(value):
            fields[key] = value

    missing = [field for field in BASE_REQUIRED_TASK_FIELDS if field not in fields]
    if missing:
        raise WorkflowError(
            "The issue body is missing required report task fields. "
            f"Missing: {', '.join(missing)}. Required fields are: {', '.join(BASE_REQUIRED_TASK_FIELDS)}."
        )
    if "target_file" not in fields and "target_files" not in fields:
        raise WorkflowError("The issue body must include either target_file or target_files.")

    if not fields["task"].strip():
        raise WorkflowError("The task field must not be empty.")

    return fields


def normalize_field_name(value: str) -> str:
    """Normalize a user-facing field name to the internal snake-case key."""

    return value.strip().lower().replace("-", "_")


def clean_field_value(value: str) -> str:
    """Remove common Markdown decoration around a parsed field value."""

    cleaned = value.strip()
    cleaned = re.sub(r"\s+<!--.*?-->\s*$", "", cleaned)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"', "`"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def looks_like_table_separator(value: str) -> bool:
    """Detect Markdown table separator cells such as ``---`` or ``:---:``."""

    return bool(re.fullmatch(r":?-{3,}:?", value.strip()))


def build_report_task(fields: dict[str, str], issue: dict[str, Any], repo_full_name: str) -> ReportTask:
    """Convert parsed task fields into a typed object and validate ownership."""

    requested_repo = fields["repo"].strip()
    if requested_repo != repo_full_name:
        raise WorkflowError(
            f"The issue body targets repo {requested_repo!r}, but this workflow is running in "
            f"{repo_full_name!r}."
        )

    target_files = tuple(parse_target_files(fields))
    max_rounds = parse_optional_positive_int(fields.get("max_rounds"), "max_rounds")

    return ReportTask(
        repo=requested_repo,
        report_id=fields["report_id"].strip(),
        instruction_file=fields["instruction_file"].strip(),
        background_file=fields["background_file"].strip(),
        target_file=target_files[0],
        target_files=target_files,
        section_title=fields["section_title"].strip(),
        task=fields["task"].strip(),
        max_rounds=max_rounds,
        quality_bar=fields.get("quality_bar", "").strip(),
        source_task_issue=require_int(issue, "number", "issue.number"),
        source_task_title=require_optional_string(issue, "title", default=""),
        source_task_url=require_optional_string(issue, "html_url", default=""),
    )


def parse_target_files(fields: dict[str, str]) -> list[str]:
    """Parse one or more target files from task issue fields.

    ``target_file`` keeps the historical single-file format. ``target_files``
    accepts either a JSON array or a comma-separated list, which is convenient in
    Markdown issue bodies.
    """

    if "target_files" in fields:
        raw_value = fields["target_files"].strip()
        if raw_value.startswith("["):
            try:
                parsed_value = json.loads(raw_value)
            except json.JSONDecodeError as exc:
                raise WorkflowError("target_files must be valid JSON when it starts with '['.") from exc
            if not isinstance(parsed_value, list) or not all(isinstance(item, str) for item in parsed_value):
                raise WorkflowError("target_files JSON must be an array of strings.")
            target_files = [item.strip() for item in parsed_value if item.strip()]
        else:
            target_files = [item.strip() for item in raw_value.split(",") if item.strip()]
    else:
        target_files = [fields["target_file"].strip()]

    if not target_files:
        raise WorkflowError("At least one target file is required.")
    if len(set(target_files)) != len(target_files):
        raise WorkflowError("target_files must not contain duplicate paths.")
    return target_files


def parse_optional_positive_int(value: str | None, field_name: str) -> int | None:
    """Parse an optional positive integer from an issue field."""

    if value is None or not value.strip():
        return None
    try:
        parsed = int(value.strip())
    except ValueError as exc:
        raise WorkflowError(f"{field_name} must be a positive integer.") from exc
    if parsed < 1:
        raise WorkflowError(f"{field_name} must be at least 1.")
    return parsed


def safe_repo_path(repo_root: Path, repo_path: str) -> Path:
    """Resolve a repository-relative path and reject traversal attempts.

    GitHub repository paths are POSIX-style paths. The explicit backslash check
    prevents Windows path syntax from being used to bypass the POSIX traversal
    validation when the script is tested on Windows.
    """

    candidate_text = repo_path.strip()
    if not candidate_text:
        raise WorkflowError("Repository path must not be empty.")
    if "\\" in candidate_text:
        raise WorkflowError(f"Repository path must use forward slashes, got: {repo_path}")

    posix_path = PurePosixPath(candidate_text)
    local_path = Path(candidate_text)
    if posix_path.is_absolute() or local_path.is_absolute() or local_path.drive:
        raise WorkflowError(f"Repository path must be relative, got: {repo_path}")

    if any(part in {"", ".", ".."} for part in posix_path.parts):
        raise WorkflowError(f"Repository path must not contain empty, current, or parent segments: {repo_path}")

    resolved = (repo_root / Path(*posix_path.parts)).resolve()
    if not resolved.is_relative_to(repo_root):
        raise WorkflowError(f"Repository path escapes the checkout: {repo_path}")
    return resolved


def read_repo_file(repo_root: Path, repo_path: str) -> str:
    """Read a UTF-8 repository file after path validation."""

    path = safe_repo_path(repo_root, repo_path)
    if not path.exists():
        raise WorkflowError(f"Required repository file does not exist: {repo_path}")
    if not path.is_file():
        raise WorkflowError(f"Required repository path is not a file: {repo_path}")

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise WorkflowError(f"Repository file is not valid UTF-8 text: {repo_path}") from exc


def read_prompt_template(name: str) -> str:
    """Read one prompt template from ``automation/prompts``."""

    path = Path("automation/prompts") / name
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise WorkflowError(f"Prompt template is missing: {path}") from exc


def markdown_fence(language: str, content: str) -> str:
    """Wrap content in a Markdown code fence that cannot be closed accidentally."""

    longest_inner_fence = max((len(match.group(0)) for match in re.finditer(r"`{3,}", content)), default=2)
    fence = "`" * (longest_inner_fence + 1)
    return f"{fence}{language}\n{content.rstrip()}\n{fence}"


def build_metadata_block(metadata: dict[str, Any]) -> str:
    """Serialize review metadata inside explicit parser markers."""

    metadata_json = json.dumps(metadata, indent=2, sort_keys=True)
    return "\n".join(
        [
            METADATA_MARKER_START,
            markdown_fence("json", metadata_json),
            METADATA_MARKER_END,
        ]
    )


def extract_metadata_from_review_body(issue_body: str) -> dict[str, Any]:
    """Extract the machine-readable metadata block from a review issue body."""

    pattern = re.compile(
        re.escape(METADATA_MARKER_START) + r"\s*(?P<metadata>.*?)\s*" + re.escape(METADATA_MARKER_END),
        flags=re.DOTALL,
    )
    match = pattern.search(issue_body)
    if not match:
        raise WorkflowError("Review issue body does not contain AI report metadata markers.")

    metadata_text = match.group("metadata").strip()
    fenced_text = extract_first_fenced_block(metadata_text)
    if fenced_text is not None:
        metadata_text = fenced_text

    try:
        metadata = json.loads(metadata_text)
    except json.JSONDecodeError as exc:
        raise WorkflowError("Review issue metadata is not valid JSON.") from exc

    if not isinstance(metadata, dict):
        raise WorkflowError("Review issue metadata must be a JSON object.")

    if "target_files" not in metadata and "target_file" in metadata:
        metadata["target_files"] = [metadata["target_file"]]

    missing = [field for field in REQUIRED_METADATA_FIELDS if field not in metadata]
    if missing:
        raise WorkflowError(f"Review issue metadata is missing required fields: {', '.join(missing)}.")

    for field in ("repo", "report_id", "section_title"):
        if not isinstance(metadata[field], str) or not metadata[field].strip():
            raise WorkflowError(f"Review issue metadata field {field!r} must be a non-empty string.")

    target_files = metadata["target_files"]
    if not isinstance(target_files, list) or not target_files or not all(isinstance(item, str) for item in target_files):
        raise WorkflowError("Review issue metadata field 'target_files' must be a non-empty array of strings.")
    if len(set(target_files)) != len(target_files):
        raise WorkflowError("Review issue metadata field 'target_files' must not contain duplicate paths.")
    metadata["target_file"] = target_files[0]

    if not isinstance(metadata["source_task_issue"], int):
        raise WorkflowError("Review issue metadata field 'source_task_issue' must be an integer.")

    return metadata


def extract_first_fenced_block(text: str) -> str | None:
    """Return the first Markdown fenced-code payload, if one exists."""

    match = re.search(
        r"(?P<fence>`{3,})(?:[A-Za-z0-9_-]+)?[ \t]*\n(?P<content>.*?)\n(?P=fence)",
        text,
        flags=re.DOTALL,
    )
    return match.group("content") if match else None


def parse_bool(value: str | None, default: bool = False) -> bool:
    """Parse common environment-variable boolean spellings."""

    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise WorkflowError(f"Boolean environment value is invalid: {value!r}")


def safe_error_message(error: BaseException) -> str:
    """Return a log-safe error message with known secret values redacted."""

    message = str(error) or error.__class__.__name__
    for environment_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN"):
        secret_value = os.environ.get(environment_name)
        if secret_value:
            message = message.replace(secret_value, "[redacted]")
    return message[:3500]


def report_failure_to_issue(event: dict[str, Any], message: str) -> None:
    """Best-effort error reporting back to the source GitHub issue.

    The function intentionally never raises. If GitHub error reporting itself
    fails, the original workflow failure should remain the primary error.
    """

    issue = event.get("issue") if isinstance(event, dict) else None
    if not isinstance(issue, dict) or not isinstance(issue.get("number"), int):
        return

    try:
        repo_full_name = event_repository_full_name(event)
        github = GitHubClient(repo_full_name)
    except WorkflowError:
        return

    issue_number = issue["number"]
    comment_body = (
        "AI report draft workflow failed before creating a review issue.\n\n"
        f"{markdown_fence('text', message)}"
    )

    try:
        github.create_issue_comment(issue_number, comment_body)
    except WorkflowError:
        pass

    try:
        github.add_labels(issue_number, [ERROR_LABEL])
    except WorkflowError:
        pass


class GitHubClient:
    """Small GitHub REST client using the Actions-provided token."""

    def __init__(self, repo_full_name: str) -> None:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise WorkflowError("GITHUB_TOKEN is not set.")

        if "/" not in repo_full_name:
            raise WorkflowError(f"Repository name must use owner/name form, got: {repo_full_name}")

        self.repo_full_name = repo_full_name
        self.token = token
        self.api_url = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict[str, Any]:
        """Create a GitHub issue and return the decoded issue object."""

        response = self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues",
            {"title": title, "body": body, "labels": labels},
        )
        if not isinstance(response, dict):
            raise WorkflowError("GitHub create issue response was not a JSON object.")
        return response

    def create_issue_comment(self, issue_number: int, body: str) -> dict[str, Any]:
        """Add a comment to an issue or pull request conversation."""

        response = self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/comments",
            {"body": body},
        )
        if not isinstance(response, dict):
            raise WorkflowError("GitHub create comment response was not a JSON object.")
        return response

    def add_labels(self, issue_number: int, labels: list[str]) -> Any:
        """Add labels to an issue without replacing existing labels."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/labels",
            {"labels": labels},
        )

    def create_pull_request(self, title: str, head: str, base: str, body: str) -> dict[str, Any]:
        """Open a pull request and return the decoded pull request object."""

        response = self.request_json(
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
        if not isinstance(response, dict):
            raise WorkflowError("GitHub create pull request response was not a JSON object.")
        return response

    @property
    def encoded_repo(self) -> str:
        """Return the repository path encoded for a GitHub REST URL."""

        owner, repo = self.repo_full_name.split("/", 1)
        return f"{quote(owner, safe='')}/{quote(repo, safe='')}"

    def request_json(self, method: str, path: str, payload: dict[str, Any]) -> Any:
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
            return json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise WorkflowError("GitHub API response was not valid JSON.") from exc


def require_string(source: dict[str, Any], key: str, context: str) -> str:
    """Read a required non-empty string field from a JSON object."""

    value = source.get(key)
    if not isinstance(value, str) or not value.strip():
        raise WorkflowError(f"Missing required string field: {context}")
    return value


def require_optional_string(source: dict[str, Any], key: str, default: str) -> str:
    """Read an optional string field while preserving a predictable fallback."""

    value = source.get(key)
    return value if isinstance(value, str) else default


def require_int(source: dict[str, Any], key: str, context: str) -> int:
    """Read a required integer field from a JSON object."""

    value = source.get(key)
    if not isinstance(value, int):
        raise WorkflowError(f"Missing required integer field: {context}")
    return value
