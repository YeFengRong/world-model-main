"""Tests for the multi-round draft review issue contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automation"))

import draft_report
from common import ReportTask, extract_metadata_from_review_body
from model_clients import ModelConfig


class DraftLoopContractTests(unittest.TestCase):
    """Verify that Workflow A emits metadata Workflow B can consume."""

    def test_review_issue_body_contains_target_files_metadata(self) -> None:
        """The generated review issue should preserve the full target file list."""

        task = ReportTask(
            repo="YeFengRong/world-model-main",
            report_id="report-001",
            instruction_file="reports/report-001/instructions.md",
            background_file="reports/report-001/background.md",
            target_file="reports/report-001/sections/04-risks.md",
            target_files=(
                "reports/report-001/sections/04-risks.md",
                "reports/report-001/outline.md",
            ),
            section_title="Risks",
            task="Draft risks and update the outline.",
            max_rounds=2,
            quality_bar="Ready means no further AI revision is needed.",
            source_task_issue=123,
            source_task_title="Draft risks",
            source_task_url="https://github.com/YeFengRong/world-model-main/issues/123",
        )
        loop_result = {
            "completed_rounds": 1,
            "stop_reason": "reviewer_ready",
            "final_draft": {
                "summary": "Updated two files.",
                "files": [
                    {
                        "path": "reports/report-001/sections/04-risks.md",
                        "content": "# Risks\n\nEvidence needed",
                        "change_summary": "Drafted risks section.",
                    },
                    {
                        "path": "reports/report-001/outline.md",
                        "content": "# Outline\n\nUpdated.",
                        "change_summary": "Updated outline.",
                    },
                ],
            },
            "history": [],
        }

        body = draft_report.build_loop_review_issue_body(
            task=task,
            loop_result=loop_result,
            writer_config=ModelConfig(provider="openai", model="gpt-5.5"),
            reviewer_1_config=ModelConfig(provider="openai", model="gpt-5.4-mini"),
            reviewer_2_config=None,
            max_rounds=2,
        )
        metadata = extract_metadata_from_review_body(body)

        self.assertEqual(
            metadata["target_files"],
            [
                "reports/report-001/sections/04-risks.md",
                "reports/report-001/outline.md",
            ],
        )
        self.assertIn("AI_APPROVED_FILE: reports/report-001/outline.md", body)

    def test_reviewer_ready_requires_ready_score_and_no_blockers(self) -> None:
        """The loop should not stop merely because the reviewer sounds positive."""

        review = {
            "approval_readiness": "ready",
            "quality_score": 4,
            "blocking_issues": [],
        }
        blocked_review = {
            "approval_readiness": "ready",
            "quality_score": 4,
            "blocking_issues": ["Unsupported claim"],
        }

        self.assertTrue(draft_report.single_reviewer_ready(review))
        self.assertFalse(draft_report.single_reviewer_ready(blocked_review))


if __name__ == "__main__":
    unittest.main()
