# AI-Assisted GitHub Report Drafting Workflow

This repository uses GitHub Actions to draft text-based report sections and route
them through GitHub Issues for human review. The workflow replaces the previous
Pipedream design while preserving the same safety architecture.

## Safety Model

This is not a chat application. Workflow A reads repository files and creates a
review issue, but it does not write report files. Workflow B writes a report file
only after an owner, member, or collaborator comments with `/approve-ai-draft` on
an `ai-review` issue. The committed change is pushed to a branch and proposed by
pull request into `main`.

AI-generated report text is not committed before human approval. Workflow B uses
the approved Markdown from the approval comment, not the draft text stored in the
review issue.

## Required Secret

Create this repository secret in GitHub Actions settings:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY`, required only when a configured role uses `anthropic`

Do not put the OpenAI API key or GitHub token in files, issues, comments, pull
requests, or logs.

## Optional Repository Variables

These variables can be set in GitHub repository Actions variables:

- `OPENAI_DRAFT_MODEL`, default inside Python: `gpt-5.5`
- `OPENAI_REVIEWER_MODEL`, default inside Python: `gpt-5.4-mini`
- `REVIEWER_2_ENABLED`, default inside Python: `false`
- `AI_WRITER_PROVIDER`, default: `openai`
- `AI_REVIEWER_PROVIDER`, default: `openai`
- `AI_REVIEWER_2_PROVIDER`, default: `anthropic`
- `ANTHROPIC_DRAFT_MODEL`, default inside Python when used: `claude-fable-5`
- `ANTHROPIC_REVIEWER_MODEL`, default inside Python when used: `claude-fable-5`
- `ANTHROPIC_REVIEWER_2_MODEL`, default inside Python when used: `claude-fable-5`
- `AI_MAX_REVIEW_ROUNDS`, default: `3`
- `AI_MAX_REVIEW_ROUNDS_LIMIT`, default: `6`
- `AUTO_MERGE_ENABLED`, default: `true`
- `AUTO_MERGE_METHOD`, default: `SQUASH`

The default model identifiers are configurable so the repository remains usable
when an API account has access to different model names.

The currently documented API model identifiers are `gpt-5.5` and
`gpt-5.4-mini` for OpenAI, and `claude-fable-5` for Anthropic Claude Fable 5.
In the code, provider names are configurable because model access may vary by
account and may change over time.

## Required Labels

Create these labels before using the workflow:

- `ai-report-task`
- `ai-draft-created`
- `ai-review`
- `ai-committed`
- `ai-error`

## Creating A Draft Task

Open a GitHub issue with the label `ai-report-task` and a body like this:

```markdown
repo: YeFengRong/world-model-main
report_id: report-001
instruction_file: reports/report-001/instructions.md
background_file: reports/report-001/background.md
target_file: reports/report-001/sections/04-risks.md
section_title: Risks
task: Draft the risks section using only the provided background material.
```

For a multi-file task, use `target_files` instead:

```markdown
repo: YeFengRong/world-model-main
report_id: report-001
instruction_file: reports/report-001/instructions.md
background_file: reports/report-001/background.md
target_files: reports/report-001/sections/04-risks.md, reports/report-001/outline.md
section_title: Risks
task: Draft the risks section and update the outline for future AI sessions.
max_rounds: 4
quality_bar: Ready means the draft has no unsupported factual claims, preserves useful context, and needs no further AI revision before human review.
```

Workflow A creates a separate `ai-review` issue that contains machine-readable
metadata, the final proposed file contents, the draft-and-review history, and
approval instructions. The loop stops when the reviewer returns
`approval_readiness: "ready"` with no blocking issues, or when the configured
maximum number of rounds is reached.

## Approving A Draft

On the `ai-review` issue, an owner, member, or collaborator can approve edited
Markdown by commenting:

````markdown
/approve-ai-draft
<!-- AI_APPROVED_FILE: reports/report-001/sections/04-risks.md -->
```markdown
# 04. Risks

Evidence needed
```
````

For multi-file approval, include one `AI_APPROVED_FILE` marker and one Markdown
fence for each target file. Workflow B writes exactly those approved Markdown
blocks to the listed target files, creates a branch named
`ai/{report_id}/task-{source_task_issue}`, commits the changes, pushes the
branch, opens a pull request into `main`, and attempts to enable auto-merge.

## Local Validation

The parser tests do not require network access or secrets:

```powershell
python -m unittest discover -s tests
```
