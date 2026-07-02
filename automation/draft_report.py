"""Create a human-review issue for an AI-assisted report draft.

This script is intentionally read-only with respect to report files. It reads
the issue task, reads local report context files from the checked-out
repository, asks OpenAI for draft and review artifacts, and stores those
artifacts in a GitHub issue for human approval. It never writes generated report
text back into the repository.
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import common as shared
from model_clients import ModelClient, ModelConfig


TASK_LABEL = "ai-report-task"
CREATED_LABEL = "ai-draft-created"
REVIEW_LABEL = "ai-review"
ERROR_LABEL = "ai-error"
APPROVAL_COMMAND = "/approve-ai-draft"

REQUIRED_FIELDS = (
    "repo",
    "report_id",
    "instruction_file",
    "background_file",
    "target_file",
    "section_title",
    "task",
)

PROMPT_DIR = Path("automation/prompts")
METADATA_MARKER_START = "<!-- AI_REPORT_METADATA_START -->"
METADATA_MARKER_END = "<!-- AI_REPORT_METADATA_END -->"


class WorkflowError(RuntimeError):
    """Raised when the workflow should fail with a clear operator message."""


@dataclass(frozen=True)
class ReportTask:
    """A normalized task specification parsed from the source GitHub issue."""

    repo: str
    report_id: str
    instruction_file: str
    background_file: str
    target_file: str
    section_title: str
    task: str
    source_task_issue: int
    source_task_url: str


def main() -> None:
    """Run the draft workflow and convert expected failures to readable logs."""

    event: dict[str, Any] = {}
    try:
        event = load_event()
        issue = event.get("issue") or {}
        repository = event.get("repository") or {}
        repo_full_name = require_string(repository, "full_name", "repository.full_name")

        validate_source_issue(issue)
        fields = parse_issue_fields(require_string(issue, "body", "issue.body"))
        task = build_task(fields, issue, repo_full_name)

        repo_root = Path.cwd().resolve()
        instruction_text = read_repo_file(repo_root, task.instruction_file)
        background_text = read_repo_file(repo_root, task.background_file)
        target_text = read_repo_file(repo_root, task.target_file)

        draft_v1_prompt = render_prompt(
            read_prompt("draft_v1.md"),
            task,
            instruction_text,
            background_text,
            target_text,
            extra={},
        )

        client = OpenAI()
        draft_model = os.environ.get("OPENAI_DRAFT_MODEL") or "gpt-5.5"
        reviewer_model = os.environ.get("OPENAI_REVIEWER_MODEL") or "gpt-5.4-mini"
        reviewer_2_enabled = parse_bool(os.environ.get("REVIEWER_2_ENABLED"), default=False)

        draft_v1 = create_text_response(
            client=client,
            model=draft_model,
            prompt=draft_v1_prompt,
            effort=os.environ.get("OPENAI_DRAFT_REASONING_EFFORT", "medium"),
            max_output_tokens=int(os.environ.get("OPENAI_DRAFT_MAX_OUTPUT_TOKENS", "6000")),
        )

        reviewer_1_prompt = render_prompt(
            read_prompt("reviewer_1.md"),
            task,
            instruction_text,
            background_text,
            target_text,
            extra={"draft_v1": draft_v1},
        )
        reviewer_1_json = create_structured_review(
            client=client,
            model=reviewer_model,
            prompt=reviewer_1_prompt,
            effort=os.environ.get("OPENAI_REVIEW_REASONING_EFFORT", "low"),
            max_output_tokens=int(os.environ.get("OPENAI_REVIEW_MAX_OUTPUT_TOKENS", "3000")),
        )

        draft_v2_prompt = render_prompt(
            read_prompt("draft_v2.md"),
            task,
            instruction_text,
            background_text,
            target_text,
            extra={
                "draft_v1": draft_v1,
                "reviewer_1_json": json.dumps(reviewer_1_json, indent=2, sort_keys=True),
            },
        )
        draft_v2 = create_text_response(
            client=client,
            model=draft_model,
            prompt=draft_v2_prompt,
            effort=os.environ.get("OPENAI_DRAFT_REASONING_EFFORT", "medium"),
            max_output_tokens=int(os.environ.get("OPENAI_DRAFT_MAX_OUTPUT_TOKENS", "6000")),
        )

        reviewer_2_json = build_reviewer_2_placeholder(
            read_prompt("reviewer_2_placeholder.md"),
            reviewer_2_enabled=reviewer_2_enabled,
        )
        review_issue_body = build_review_issue_body(
            task=task,
            draft_v2=draft_v2,
            reviewer_1_json=reviewer_1_json,
            reviewer_2_json=reviewer_2_json,
            draft_model=draft_model,
            reviewer_model=reviewer_model,
            reviewer_2_enabled=reviewer_2_enabled,
        )

        github = GitHubClient(task.repo)
        review_issue = github.create_issue(
            title=f"AI review: {task.report_id} {task.section_title} from task #{task.source_task_issue}",
            body=review_issue_body,
            labels=[REVIEW_LABEL],
        )
        review_issue_url = require_string(review_issue, "html_url", "created review issue html_url")

        github.add_labels(task.source_task_issue, [CREATED_LABEL])
        github.create_issue_comment(
            task.source_task_issue,
            f"Created AI draft review issue: {review_issue_url}",
        )

        print(f"Created review issue: {review_issue_url}")
    except Exception as exc:
        message = safe_error_message(exc)
        print(f"::error::{message}", file=sys.stderr)
        report_failure_to_issue(event, message)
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


def parse_bool(value: str | None, default: bool) -> bool:
    """Parse common boolean environment-variable spellings."""

    if value is None or not value.strip():
        return default

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise WorkflowError(f"Boolean environment value is invalid: {value!r}")


def safe_error_message(error: BaseException) -> str:
    """Return an error message with known secret values redacted."""

    message = str(error) or error.__class__.__name__
    for environment_name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GITHUB_TOKEN"):
        secret_value = os.environ.get(environment_name)
        if secret_value:
            message = message.replace(secret_value, "[redacted]")
    return message[:3500]


def report_failure_to_issue(event: dict[str, Any], message: str) -> None:
    """Best-effort reporting for Workflow A failures.

    This function intentionally swallows its own failures. The original error is
    more important than a secondary failure while trying to add a comment or
    label to GitHub.
    """

    issue = event.get("issue") if isinstance(event, dict) else None
    repository = event.get("repository") if isinstance(event, dict) else None
    if not isinstance(issue, dict) or not isinstance(repository, dict):
        return
    if not isinstance(issue.get("number"), int):
        return

    repo_full_name = repository.get("full_name") or os.environ.get("GITHUB_REPOSITORY")
    if not isinstance(repo_full_name, str) or not repo_full_name.strip():
        return

    try:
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


def validate_source_issue(issue: dict[str, Any]) -> None:
    """Re-check workflow filters inside Python to avoid unsafe manual runs."""

    if issue.get("state") != "open":
        raise WorkflowError("The source issue is not open.")

    labels = issue_label_names(issue)
    if TASK_LABEL not in labels:
        raise WorkflowError(f"The source issue must have the {TASK_LABEL!r} label.")
    if CREATED_LABEL in labels:
        raise WorkflowError(f"The source issue already has the {CREATED_LABEL!r} label.")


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


def parse_issue_fields(body: str) -> dict[str, str]:
    """Parse task fields from simple Markdown lines or Markdown tables.

    Supported forms include ``repo: owner/name``, ``- repo: owner/name``, and
    ``| repo | owner/name |``. The parser is deliberately conservative because
    these fields control repository reads and later approval writes.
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
        if key in REQUIRED_FIELDS and value and not looks_like_table_separator(value):
            fields[key] = value

    missing = [field for field in REQUIRED_FIELDS if field not in fields]
    if missing:
        required = ", ".join(REQUIRED_FIELDS)
        absent = ", ".join(missing)
        raise WorkflowError(
            "The issue body is missing required report task fields. "
            f"Missing: {absent}. Required fields are: {required}."
        )

    return fields


def normalize_field_name(value: str) -> str:
    """Normalize user-provided field names to the internal key format."""

    return value.strip().lower().replace("-", "_")


def clean_field_value(value: str) -> str:
    """Remove common Markdown decoration around a field value."""

    cleaned = value.strip()
    cleaned = re.sub(r"\s+<!--.*?-->\s*$", "", cleaned)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"', "`"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def looks_like_table_separator(value: str) -> bool:
    """Detect Markdown table separator cells such as ``---`` or ``:---:``."""

    return bool(re.fullmatch(r":?-{3,}:?", value.strip()))


def build_task(fields: dict[str, str], issue: dict[str, Any], repo_full_name: str) -> ReportTask:
    """Build a typed task object and verify that it targets this repository."""

    requested_repo = fields["repo"]
    if requested_repo != repo_full_name:
        raise WorkflowError(
            f"The issue body targets repo {requested_repo!r}, but this workflow is running in "
            f"{repo_full_name!r}."
        )

    issue_number = require_int(issue, "number", "issue.number")
    issue_url = require_string(issue, "html_url", "issue.html_url")

    return ReportTask(
        repo=requested_repo,
        report_id=fields["report_id"],
        instruction_file=fields["instruction_file"],
        background_file=fields["background_file"],
        target_file=fields["target_file"],
        section_title=fields["section_title"],
        task=fields["task"],
        source_task_issue=issue_number,
        source_task_url=issue_url,
    )


def read_repo_file(repo_root: Path, repo_path: str) -> str:
    """Read a UTF-8 file after proving the path remains inside the checkout."""

    path = safe_repo_path(repo_root, repo_path)
    if not path.exists():
        raise WorkflowError(f"Required repository file does not exist: {repo_path}")
    if not path.is_file():
        raise WorkflowError(f"Required repository path is not a file: {repo_path}")

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise WorkflowError(f"Repository file is not valid UTF-8 text: {repo_path}") from exc


def safe_repo_path(repo_root: Path, repo_path: str) -> Path:
    """Resolve a repository-relative path and reject traversal attempts."""

    candidate = Path(repo_path)
    if candidate.is_absolute() or candidate.drive:
        raise WorkflowError(f"Repository path must be relative, got: {repo_path}")

    resolved = (repo_root / candidate).resolve()
    if not resolved.is_relative_to(repo_root):
        raise WorkflowError(f"Repository path escapes the checkout: {repo_path}")
    return resolved


def read_prompt(name: str) -> str:
    """Read one prompt template from ``automation/prompts``."""

    path = PROMPT_DIR / name
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise WorkflowError(f"Prompt template is missing: {path}") from exc


def render_prompt(
    template: str,
    task: ReportTask,
    instruction_text: str,
    background_text: str,
    target_text: str,
    extra: dict[str, str],
) -> str:
    """Render prompt templates using explicit ``{{placeholder}}`` replacement."""

    values = {
        "repo": task.repo,
        "report_id": task.report_id,
        "instruction_file": task.instruction_file,
        "background_file": task.background_file,
        "target_file": task.target_file,
        "section_title": task.section_title,
        "task": task.task,
        "source_task_issue": str(task.source_task_issue),
        "source_task_url": task.source_task_url,
        "instruction_text": instruction_text,
        "background_text": background_text,
        "target_text": target_text,
        **extra,
    }

    rendered = template
    for key, value in values.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def create_text_response(
    client: OpenAI,
    model: str,
    prompt: str,
    effort: str,
    max_output_tokens: int,
) -> str:
    """Call the Responses API and return Markdown text from the model."""

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "developer",
                "content": (
                    "You draft text-based report sections for GitHub review. "
                    "Use only the provided evidence. If evidence is missing, write exactly: Evidence needed. "
                    "Return only the requested Markdown section text. Do not include chat framing."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        reasoning={"effort": effort},
        max_output_tokens=max_output_tokens,
    )
    return extract_output_text(response)


def create_structured_review(
    client: OpenAI,
    model: str,
    prompt: str,
    effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    """Ask the reviewer model for schema-constrained JSON feedback."""

    response = client.responses.create(
        model=model,
        input=[
            {
                "role": "developer",
                "content": (
                    "You review report drafts for accuracy, instruction compliance, "
                    "clarity, and approval readiness. Return JSON that satisfies the schema."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        reasoning={"effort": effort},
        max_output_tokens=max_output_tokens,
        text={
            "format": {
                "type": "json_schema",
                "name": "report_draft_review",
                "strict": True,
                "schema": reviewer_schema(),
            }
        },
    )
    raw_text = extract_output_text(response)

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise WorkflowError("Reviewer 1 response was not valid JSON despite schema configuration.") from exc

    if not isinstance(parsed, dict):
        raise WorkflowError("Reviewer 1 response JSON must be an object.")
    return parsed


def reviewer_schema() -> dict[str, Any]:
    """Return the JSON Schema used for the first automated reviewer."""

    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "summary",
            "approval_readiness",
            "blocking_issues",
            "non_blocking_suggestions",
            "missing_context",
            "recommended_revision_notes",
        ],
        "properties": {
            "summary": {"type": "string"},
            "approval_readiness": {
                "type": "string",
                "enum": ["ready", "needs_minor_revision", "needs_major_revision"],
            },
            "blocking_issues": {"type": "array", "items": {"type": "string"}},
            "non_blocking_suggestions": {"type": "array", "items": {"type": "string"}},
            "missing_context": {"type": "array", "items": {"type": "string"}},
            "recommended_revision_notes": {"type": "array", "items": {"type": "string"}},
        },
    }


def extract_output_text(response: Any) -> str:
    """Extract text from an OpenAI response object and fail on empty output."""

    status = getattr(response, "status", None)
    if status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        raise WorkflowError(f"OpenAI response was incomplete: {details}")

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    raise WorkflowError("OpenAI response did not contain output text.")


def build_reviewer_2_placeholder(prompt_text: str, reviewer_2_enabled: bool) -> dict[str, Any]:
    """Create the second-reviewer placeholder requested by the workflow design."""

    return {
        "configured": False,
        "enabled_requested": reviewer_2_enabled,
        "status": "placeholder",
        "message": "External reviewer not configured yet.",
        "configuration_note": prompt_text.strip(),
        "findings": [],
    }


def build_review_issue_body(
    task: ReportTask,
    draft_v2: str,
    reviewer_1_json: dict[str, Any],
    reviewer_2_json: dict[str, Any],
    draft_model: str,
    reviewer_model: str,
    reviewer_2_enabled: bool,
) -> str:
    """Build the Markdown body for the human review issue."""

    metadata = {
        "source_task_issue": task.source_task_issue,
        "source_task_url": task.source_task_url,
        "repo": task.repo,
        "report_id": task.report_id,
        "instruction_file": task.instruction_file,
        "background_file": task.background_file,
        "target_file": task.target_file,
        "section_title": task.section_title,
        "task": task.task,
        "status": "draft_ready",
        "draft_model": draft_model,
        "reviewer_model": reviewer_model,
        "reviewer_2_enabled": reviewer_2_enabled,
    }

    metadata_json = json.dumps(metadata, indent=2, sort_keys=True)
    reviewer_1_text = json.dumps(reviewer_1_json, indent=2, sort_keys=True)
    reviewer_2_text = json.dumps(reviewer_2_json, indent=2, sort_keys=True)
    approval_example = f"{APPROVAL_COMMAND}\n{markdown_fence('markdown', draft_v2)}"

    return "\n".join(
        [
            "# AI Review Queue Item",
            "",
            "This issue contains an AI-generated draft for human review.",
            "",
            build_metadata_block(metadata),
            "",
            "## Metadata",
            "",
            markdown_fence("json", metadata_json),
            "",
            "## Draft v2",
            "",
            markdown_fence("markdown", draft_v2),
            "",
            "## Reviewer 1 JSON",
            "",
            markdown_fence("json", reviewer_1_text),
            "",
            "## Reviewer 2 JSON",
            "",
            markdown_fence("json", reviewer_2_text),
            "",
            "## Approval Instructions",
            "",
            "Review the draft above. If it is acceptable, comment on this issue with:",
            "",
            markdown_fence("markdown", approval_example),
            "",
            "You may edit the Markdown in the approval comment before submitting it. "
            f"The approval workflow writes exactly the approved Markdown from the comment to `{task.target_file}`, "
            f"commits it on a branch named `ai/{task.report_id}/task-{task.source_task_issue}`, "
            "and opens a pull request into `main`.",
            "",
        ]
    )


def markdown_fence(language: str, content: str) -> str:
    """Wrap content in a Markdown code fence that is longer than any inner fence."""

    longest_fence = max((len(match.group(0)) for match in re.finditer(r"`{3,}", content)), default=2)
    fence = "`" * (longest_fence + 1)
    return f"{fence}{language}\n{content.rstrip()}\n{fence}"


class GitHubClient:
    """Small GitHub REST client that uses the Actions-provided token."""

    def __init__(self, repo_full_name: str) -> None:
        token = os.environ.get("GITHUB_TOKEN")
        if not token:
            raise WorkflowError("GITHUB_TOKEN is not set.")

        self.repo_full_name = repo_full_name
        self.token = token
        self.api_url = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict[str, Any]:
        """Create a GitHub issue and return the decoded API response."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues",
            {"title": title, "body": body, "labels": labels},
        )

    def add_labels(self, issue_number: int, labels: list[str]) -> dict[str, Any]:
        """Add labels to an issue without replacing existing labels."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/labels",
            {"labels": labels},
        )

    def create_issue_comment(self, issue_number: int, body: str) -> dict[str, Any]:
        """Add a comment to an issue."""

        return self.request_json(
            "POST",
            f"/repos/{self.encoded_repo}/issues/{issue_number}/comments",
            {"body": body},
        )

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


def run_loop_workflow() -> None:
    """Run the multi-round draft and review workflow.

    This entry point supersedes the original two-draft implementation. It keeps
    the same safety boundary: the workflow reads repository files and creates a
    review issue, but it does not write report content to the repository.
    """

    event: dict[str, Any] = {}
    try:
        event = shared.load_event()
        issue = event.get("issue") or {}
        if not isinstance(issue, dict):
            raise shared.WorkflowError("GitHub event payload does not contain an issue object.")

        repo_full_name = shared.event_repository_full_name(event)
        validate_source_issue_for_loop(issue)
        fields = shared.parse_issue_fields(shared.require_string(issue, "body", "issue.body"))
        task = shared.build_report_task(fields, issue, repo_full_name)

        repo_root = Path.cwd().resolve()
        instruction_text = shared.read_repo_file(repo_root, task.instruction_file)
        background_text = shared.read_repo_file(repo_root, task.background_file)
        target_context = read_target_files_context(repo_root, task.target_files)

        max_rounds = task.max_rounds or env_positive_int("AI_MAX_REVIEW_ROUNDS", default=3)
        max_rounds = min(max_rounds, env_positive_int("AI_MAX_REVIEW_ROUNDS_LIMIT", default=6))

        model_client = ModelClient()
        writer_config = build_model_config("writer")
        reviewer_1_config = build_model_config("reviewer")
        reviewer_2_enabled = shared.parse_bool(os.environ.get("REVIEWER_2_ENABLED"), default=False)
        reviewer_2_config = build_model_config("reviewer_2") if reviewer_2_enabled else None

        loop_result = run_draft_review_loop(
            model_client=model_client,
            task=task,
            instruction_text=instruction_text,
            background_text=background_text,
            target_context=target_context,
            max_rounds=max_rounds,
            writer_config=writer_config,
            reviewer_1_config=reviewer_1_config,
            reviewer_2_config=reviewer_2_config,
        )

        review_issue_body = build_loop_review_issue_body(
            task=task,
            loop_result=loop_result,
            writer_config=writer_config,
            reviewer_1_config=reviewer_1_config,
            reviewer_2_config=reviewer_2_config,
            max_rounds=max_rounds,
        )

        github = GitHubClient(task.repo)
        review_issue = github.create_issue(
            title=f"AI review: {task.report_id} {task.section_title} from task #{task.source_task_issue}",
            body=review_issue_body,
            labels=[REVIEW_LABEL],
        )
        review_issue_url = shared.require_string(review_issue, "html_url", "created review issue html_url")

        github.add_labels(task.source_task_issue, [CREATED_LABEL])
        github.create_issue_comment(
            task.source_task_issue,
            f"Created AI draft review issue after {loop_result['completed_rounds']} review round(s): {review_issue_url}",
        )

        print(f"Created review issue: {review_issue_url}")
    except Exception as exc:
        message = shared.safe_error_message(exc)
        print(f"::error::{message}", file=sys.stderr)
        shared.report_failure_to_issue(event, message)
        raise SystemExit(1) from exc


def validate_source_issue_for_loop(issue: dict[str, Any]) -> None:
    """Validate that Workflow A should process the issue."""

    if issue.get("state") != "open":
        raise shared.WorkflowError("The source issue is not open.")

    labels = shared.issue_label_names(issue)
    if TASK_LABEL not in labels:
        raise shared.WorkflowError(f"The source issue must have the {TASK_LABEL!r} label.")
    if CREATED_LABEL in labels:
        raise shared.WorkflowError(f"The source issue already has the {CREATED_LABEL!r} label.")


def read_target_files_context(repo_root: Path, target_files: tuple[str, ...]) -> str:
    """Read all current target files into one prompt-friendly context block."""

    blocks: list[str] = []
    for target_file in target_files:
        current_text = shared.read_repo_file(repo_root, target_file)
        blocks.append(
            "\n".join(
                [
                    f"### {target_file}",
                    shared.markdown_fence("markdown", current_text),
                ]
            )
        )
    return "\n\n".join(blocks)


def build_model_config(role: str) -> ModelConfig:
    """Build a provider/model configuration for a writer or reviewer role."""

    provider_env_name = {
        "writer": "AI_WRITER_PROVIDER",
        "reviewer": "AI_REVIEWER_PROVIDER",
        "reviewer_2": "AI_REVIEWER_2_PROVIDER",
    }[role]
    provider = os.environ.get(provider_env_name, "openai").strip() or "openai"
    model = select_model_for_role(role, provider)
    reasoning_effort = os.environ.get(f"AI_{role.upper()}_REASONING_EFFORT", "medium")
    max_tokens = env_positive_int(f"AI_{role.upper()}_MAX_OUTPUT_TOKENS", default=8000)
    return ModelConfig(provider=provider, model=model, reasoning_effort=reasoning_effort, max_output_tokens=max_tokens)


def select_model_for_role(role: str, provider: str) -> str:
    """Select a model name while preserving provider-specific override options."""

    direct_override = os.environ.get(f"AI_{role.upper()}_MODEL")
    if direct_override:
        return direct_override

    normalized_provider = provider.strip().lower()
    if normalized_provider in {"openai", "open-ai", "chatgpt"}:
        if role == "writer":
            return os.environ.get("OPENAI_DRAFT_MODEL") or "gpt-5.5"
        if role == "reviewer":
            return os.environ.get("OPENAI_REVIEWER_MODEL") or "gpt-5.4-mini"
        return os.environ.get("OPENAI_REVIEWER_2_MODEL") or os.environ.get("OPENAI_REVIEWER_MODEL") or "gpt-5.4-mini"

    if normalized_provider in {"anthropic", "claude", "fable"}:
        if role == "writer":
            return os.environ.get("ANTHROPIC_DRAFT_MODEL") or "claude-fable-5"
        if role == "reviewer":
            return os.environ.get("ANTHROPIC_REVIEWER_MODEL") or "claude-fable-5"
        return os.environ.get("ANTHROPIC_REVIEWER_2_MODEL") or os.environ.get("ANTHROPIC_REVIEWER_MODEL") or "claude-fable-5"

    raise shared.WorkflowError(f"Unsupported provider {provider!r} for role {role!r}.")


def env_positive_int(name: str, default: int) -> int:
    """Read a positive integer from an environment variable."""

    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise shared.WorkflowError(f"{name} must be a positive integer.") from exc
    if value < 1:
        raise shared.WorkflowError(f"{name} must be at least 1.")
    return value


def run_draft_review_loop(
    model_client: ModelClient,
    task: shared.ReportTask,
    instruction_text: str,
    background_text: str,
    target_context: str,
    max_rounds: int,
    writer_config: ModelConfig,
    reviewer_1_config: ModelConfig,
    reviewer_2_config: ModelConfig | None,
) -> dict[str, Any]:
    """Run bounded writer-reviewer iterations and return the full transcript."""

    history: list[dict[str, Any]] = []
    current_draft: dict[str, Any] | None = None
    stop_reason = "max_rounds_reached"

    for round_number in range(1, max_rounds + 1):
        writer_prompt = render_loop_prompt(
            template=read_prompt("draft_v1.md" if round_number == 1 else "draft_v2.md"),
            task=task,
            instruction_text=instruction_text,
            background_text=background_text,
            target_context=target_context,
            extra={
                "round_number": str(round_number),
                "max_rounds": str(max_rounds),
                "target_files": "\n".join(f"- {path}" for path in task.target_files),
                "previous_draft_json": json.dumps(current_draft or {}, indent=2, sort_keys=True),
                "loop_history_json": json.dumps(history, indent=2, sort_keys=True),
            },
        )
        current_draft = model_client.generate_json(
            config=writer_config,
            system_prompt=writer_system_prompt(),
            user_prompt=writer_prompt,
            schema=draft_schema(),
        )
        validate_draft_files(current_draft, task.target_files)

        reviewer_1_json = model_client.generate_json(
            config=reviewer_1_config,
            system_prompt=reviewer_system_prompt("Reviewer 1"),
            user_prompt=render_reviewer_prompt(
                task=task,
                instruction_text=instruction_text,
                background_text=background_text,
                target_context=target_context,
                draft=current_draft,
                history=history,
                round_number=round_number,
                reviewer_name="Reviewer 1",
            ),
            schema=reviewer_schema_v2(),
        )

        reviewer_2_json = build_reviewer_2_placeholder(read_prompt("reviewer_2_placeholder.md"), reviewer_2_enabled=False)
        if reviewer_2_config is not None:
            reviewer_2_json = model_client.generate_json(
                config=reviewer_2_config,
                system_prompt=reviewer_system_prompt("Reviewer 2"),
                user_prompt=render_reviewer_prompt(
                    task=task,
                    instruction_text=instruction_text,
                    background_text=background_text,
                    target_context=target_context,
                    draft=current_draft,
                    history=history,
                    round_number=round_number,
                    reviewer_name="Reviewer 2",
                ),
                schema=reviewer_schema_v2(),
            )

        round_record = {
            "round": round_number,
            "draft": current_draft,
            "reviewer_1_json": reviewer_1_json,
            "reviewer_2_json": reviewer_2_json,
        }
        history.append(round_record)

        if reviewers_are_ready(reviewer_1_json, reviewer_2_json, reviewer_2_config is not None):
            stop_reason = "reviewer_ready"
            break

    if current_draft is None:
        raise shared.WorkflowError("The draft loop did not produce a draft.")

    return {
        "final_draft": current_draft,
        "history": history,
        "completed_rounds": len(history),
        "stop_reason": stop_reason,
    }


def render_loop_prompt(
    template: str,
    task: shared.ReportTask,
    instruction_text: str,
    background_text: str,
    target_context: str,
    extra: dict[str, str],
) -> str:
    """Render a writer prompt for either the first or later draft round."""

    quality_bar = task.quality_bar or default_quality_bar()
    values = {
        "repo": task.repo,
        "report_id": task.report_id,
        "instruction_file": task.instruction_file,
        "background_file": task.background_file,
        "target_file": task.target_file,
        "target_files": "\n".join(f"- {path}" for path in task.target_files),
        "section_title": task.section_title,
        "task": task.task,
        "quality_bar": quality_bar,
        "source_task_issue": str(task.source_task_issue),
        "source_task_url": task.source_task_url,
        "instruction_text": instruction_text,
        "background_text": background_text,
        "target_text": target_context,
        "target_context": target_context,
        **extra,
    }

    rendered = template
    for key, value in values.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def render_reviewer_prompt(
    task: shared.ReportTask,
    instruction_text: str,
    background_text: str,
    target_context: str,
    draft: dict[str, Any],
    history: list[dict[str, Any]],
    round_number: int,
    reviewer_name: str,
) -> str:
    """Render the reviewer prompt with the adjustable quality bar."""

    template = read_prompt("reviewer_1.md")
    values = {
        "repo": task.repo,
        "report_id": task.report_id,
        "instruction_file": task.instruction_file,
        "background_file": task.background_file,
        "target_file": task.target_file,
        "target_files": "\n".join(f"- {path}" for path in task.target_files),
        "section_title": task.section_title,
        "task": task.task,
        "quality_bar": task.quality_bar or default_quality_bar(),
        "round_number": str(round_number),
        "reviewer_name": reviewer_name,
        "instruction_text": instruction_text,
        "background_text": background_text,
        "target_text": target_context,
        "target_context": target_context,
        "draft_v1": json.dumps(draft, indent=2, sort_keys=True),
        "draft_json": json.dumps(draft, indent=2, sort_keys=True),
        "loop_history_json": json.dumps(history, indent=2, sort_keys=True),
    }

    rendered = template
    for key, value in values.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def writer_system_prompt() -> str:
    """Return system instructions for the writer model."""

    return (
        "You draft long-form analytical report files for GitHub review. "
        "Use only the supplied repository context and task instructions. "
        "When evidence is missing for a requested claim or section, write exactly 'Evidence needed'. "
        "Return only JSON that satisfies the requested schema."
    )


def reviewer_system_prompt(reviewer_name: str) -> str:
    """Return system instructions for a reviewer model."""

    return (
        f"{reviewer_name} reviews report drafts for evidence, reasoning quality, instruction compliance, "
        "and future maintainability. Return only JSON that satisfies the requested schema. "
        "Set approval_readiness to 'ready' only when no further AI revision is required before human review."
    )


def default_quality_bar() -> str:
    """Return the default reviewer acceptance standard."""

    return (
        "A draft is acceptable only when every proposed file follows the task, is grounded in the provided "
        "repository context, contains no unsupported factual claims, preserves useful existing context, and has "
        "no blocking issues. Optional stylistic improvements may remain, but no further AI revision should be necessary."
    )


def draft_schema() -> dict[str, Any]:
    """Return the structured schema for a writer draft."""

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["summary", "files"],
        "properties": {
            "summary": {"type": "string"},
            "files": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "content", "change_summary"],
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "change_summary": {"type": "string"},
                    },
                },
            },
        },
    }


def reviewer_schema_v2() -> dict[str, Any]:
    """Return the structured schema for reviewer feedback."""

    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "summary",
            "approval_readiness",
            "quality_score",
            "blocking_issues",
            "non_blocking_suggestions",
            "missing_context",
            "revision_instructions",
            "file_assessments",
        ],
        "properties": {
            "summary": {"type": "string"},
            "approval_readiness": {
                "type": "string",
                "enum": ["ready", "needs_minor_revision", "needs_major_revision"],
            },
            "quality_score": {"type": "integer"},
            "blocking_issues": {"type": "array", "items": {"type": "string"}},
            "non_blocking_suggestions": {"type": "array", "items": {"type": "string"}},
            "missing_context": {"type": "array", "items": {"type": "string"}},
            "revision_instructions": {"type": "array", "items": {"type": "string"}},
            "file_assessments": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["path", "assessment", "ready"],
                    "properties": {
                        "path": {"type": "string"},
                        "assessment": {"type": "string"},
                        "ready": {"type": "boolean"},
                    },
                },
            },
        },
    }


def validate_draft_files(draft: dict[str, Any], target_files: tuple[str, ...]) -> None:
    """Ensure the model proposed exactly the files requested by the issue."""

    files = draft.get("files")
    if not isinstance(files, list) or not files:
        raise shared.WorkflowError("Draft JSON must contain a non-empty files array.")

    seen_paths: list[str] = []
    for file_entry in files:
        if not isinstance(file_entry, dict):
            raise shared.WorkflowError("Each draft file entry must be a JSON object.")
        path = file_entry.get("path")
        content = file_entry.get("content")
        if not isinstance(path, str) or not path.strip():
            raise shared.WorkflowError("Each draft file entry must include a non-empty path.")
        if not isinstance(content, str) or not content.strip():
            raise shared.WorkflowError(f"Draft content for {path!r} is empty.")
        seen_paths.append(path)

    requested = set(target_files)
    proposed = set(seen_paths)
    if proposed != requested:
        raise shared.WorkflowError(
            "Draft JSON must propose exactly the requested target files. "
            f"Requested: {sorted(requested)}. Proposed: {sorted(proposed)}."
        )
    if len(seen_paths) != len(proposed):
        raise shared.WorkflowError("Draft JSON must not contain duplicate file paths.")


def reviewers_are_ready(reviewer_1_json: dict[str, Any], reviewer_2_json: dict[str, Any], reviewer_2_enabled: bool) -> bool:
    """Determine whether the loop can stop before reaching the maximum round count."""

    reviewer_1_ready = single_reviewer_ready(reviewer_1_json)
    reviewer_2_ready = single_reviewer_ready(reviewer_2_json) if reviewer_2_enabled else True
    return reviewer_1_ready and reviewer_2_ready


def single_reviewer_ready(review: dict[str, Any]) -> bool:
    """Interpret reviewer readiness with a conservative fallback."""

    blocking_issues = review.get("blocking_issues")
    quality_score = review.get("quality_score")
    no_blockers = isinstance(blocking_issues, list) and len(blocking_issues) == 0
    sufficient_score = isinstance(quality_score, int) and quality_score >= 4
    return review.get("approval_readiness") == "ready" and no_blockers and sufficient_score


def build_loop_review_issue_body(
    task: shared.ReportTask,
    loop_result: dict[str, Any],
    writer_config: ModelConfig,
    reviewer_1_config: ModelConfig,
    reviewer_2_config: ModelConfig | None,
    max_rounds: int,
) -> str:
    """Build the human review issue for the final loop result."""

    final_draft = loop_result["final_draft"]
    final_files = final_draft["files"]
    metadata = {
        "source_task_issue": task.source_task_issue,
        "source_task_title": task.source_task_title,
        "source_task_url": task.source_task_url,
        "repo": task.repo,
        "report_id": task.report_id,
        "instruction_file": task.instruction_file,
        "background_file": task.background_file,
        "target_file": task.target_file,
        "target_files": list(task.target_files),
        "section_title": task.section_title,
        "status": "draft_ready",
        "max_rounds": max_rounds,
        "completed_rounds": loop_result["completed_rounds"],
        "stop_reason": loop_result["stop_reason"],
        "writer_provider": writer_config.provider,
        "writer_model": writer_config.model,
        "reviewer_1_provider": reviewer_1_config.provider,
        "reviewer_1_model": reviewer_1_config.model,
        "reviewer_2_provider": reviewer_2_config.provider if reviewer_2_config else None,
        "reviewer_2_model": reviewer_2_config.model if reviewer_2_config else None,
    }

    final_file_sections = []
    approval_comment_parts = [APPROVAL_COMMAND]
    for file_entry in final_files:
        path = file_entry["path"]
        content = file_entry["content"]
        final_file_sections.extend(
            [
                f"### `{path}`",
                "",
                shared.markdown_fence("markdown", content),
                "",
                f"Change summary: {file_entry.get('change_summary', '')}",
                "",
            ]
        )
        approval_comment_parts.extend(
            [
                f"<!-- AI_APPROVED_FILE: {path} -->",
                shared.markdown_fence("markdown", content),
            ]
        )

    return "\n".join(
        [
            "# AI Review Queue Item",
            "",
            "This issue contains AI-generated file proposals for human review.",
            "",
            shared.build_metadata_block(metadata),
            "",
            "## Final Proposed Files",
            "",
            *final_file_sections,
            "## Draft And Review History",
            "",
            shared.markdown_fence("json", json.dumps(loop_result["history"], indent=2, sort_keys=True)),
            "",
            "## Approval Instructions",
            "",
            "Review and edit the proposed file contents. To approve, comment with this format:",
            "",
            shared.markdown_fence("markdown", "\n".join(approval_comment_parts)),
            "",
            "Workflow B writes exactly the Markdown blocks from the approval comment to the listed files, "
            "opens a pull request into `main`, and attempts to enable auto-merge.",
            "",
        ]
    )


if __name__ == "__main__":
    run_loop_workflow()
