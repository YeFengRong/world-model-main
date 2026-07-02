"""Tests for human approval parsing and review metadata extraction."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automation"))

from approve_report import extract_approved_files, extract_approved_markdown, extract_metadata
from common import build_metadata_block


class ApprovalParsingTests(unittest.TestCase):
    """Verify the boundary between human approval comments and file writes."""

    def test_extract_markdown_from_approval_comment(self) -> None:
        """Workflow B should use the Markdown approved in the comment."""

        comment_body = "/approve-ai-draft\n```markdown\n# Approved\n```"

        self.assertEqual(extract_approved_markdown(comment_body), "# Approved\n")

    def test_extract_markdown_from_longer_fence(self) -> None:
        """Approval parsing should tolerate drafts that contain inner fences."""

        comment_body = "/approve-ai-draft\n````markdown\n# Approved\n```\ninner\n````"

        self.assertEqual(extract_approved_markdown(comment_body), "# Approved\n```\ninner\n")

    def test_extract_review_metadata(self) -> None:
        """Workflow B should parse only the explicit machine-readable metadata."""

        body = "\n".join(
            [
                "# AI Review Queue Item",
                "",
                build_metadata_block(
                    {
                        "source_task_issue": 123,
                        "repo": "YeFengRong/world-model-main",
                        "report_id": "report-001",
                        "target_file": "reports/report-001/sections/04-risks.md",
                        "section_title": "Risks",
                    }
                ),
            ]
        )

        metadata = extract_metadata(body)

        self.assertEqual(metadata["source_task_issue"], 123)
        self.assertEqual(metadata["target_file"], "reports/report-001/sections/04-risks.md")

    def test_extract_multiple_approved_files(self) -> None:
        """Workflow B should require explicit approved Markdown for each file."""

        metadata = {
            "target_files": [
                "reports/report-001/sections/04-risks.md",
                "reports/report-001/outline.md",
            ]
        }
        comment_body = "\n".join(
            [
                "/approve-ai-draft",
                "<!-- AI_APPROVED_FILE: reports/report-001/sections/04-risks.md -->",
                "```markdown",
                "# Risks",
                "```",
                "<!-- AI_APPROVED_FILE: reports/report-001/outline.md -->",
                "```markdown",
                "# Outline",
                "```",
            ]
        )

        approved_files = extract_approved_files(comment_body, metadata)

        self.assertEqual(approved_files["reports/report-001/sections/04-risks.md"], "# Risks\n")
        self.assertEqual(approved_files["reports/report-001/outline.md"], "# Outline\n")


if __name__ == "__main__":
    unittest.main()
