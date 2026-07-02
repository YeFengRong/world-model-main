"""Tests for report task issue parsing and repository path validation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


# The workflow scripts are executed from the repository root with files inside
# automation/. Adding that directory here mirrors the import behavior used by
# GitHub Actions without requiring the project to be installed as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automation"))

from common import WorkflowError, parse_issue_fields, safe_repo_path


class IssueParsingTests(unittest.TestCase):
    """Verify that task issues are parsed conservatively."""

    def test_parse_required_fields_from_colon_lines(self) -> None:
        """All required task fields should be extracted from simple lines."""

        body = "\n".join(
            [
                "repo: YeFengRong/world-model-main",
                "report_id: report-001",
                "instruction_file: reports/report-001/instructions.md",
                "background_file: reports/report-001/background.md",
                "target_file: reports/report-001/sections/04-risks.md",
                "section_title: Risks",
                "task: Draft the risks section.",
            ]
        )

        fields = parse_issue_fields(body)

        self.assertEqual(fields["repo"], "YeFengRong/world-model-main")
        self.assertEqual(fields["target_file"], "reports/report-001/sections/04-risks.md")

    def test_reject_missing_required_field(self) -> None:
        """A task issue without every required field should fail early."""

        with self.assertRaises(WorkflowError):
            parse_issue_fields("repo: YeFengRong/world-model-main")

    def test_reject_parent_directory_path(self) -> None:
        """Repository paths must not be able to escape the checkout."""

        repo_root = Path.cwd().resolve()
        with self.assertRaises(WorkflowError):
            safe_repo_path(repo_root, "../outside.md")

    def test_parse_multiple_target_files(self) -> None:
        """Task issues can request updates to more than one report file."""

        body = "\n".join(
            [
                "repo: YeFengRong/world-model-main",
                "report_id: report-001",
                "instruction_file: reports/report-001/instructions.md",
                "background_file: reports/report-001/background.md",
                "target_files: reports/report-001/sections/04-risks.md, reports/report-001/outline.md",
                "section_title: Risks",
                "task: Draft the risks section and update the outline.",
            ]
        )

        fields = parse_issue_fields(body)

        self.assertIn("target_files", fields)
        self.assertNotIn("target_file", fields)


if __name__ == "__main__":
    unittest.main()
