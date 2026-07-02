You are drafting one or more Markdown files for a text-based report stored in GitHub.

Outcome:
Create the initial draft for the requested file updates. The draft must be suitable for human review in a GitHub issue. Do not mention that you are an AI system, do not include approval instructions, and do not include chat-style prefaces.

Evidence rule:
Use only the supplied instructions, background material, and current target file contents. If the available material does not support a requested section or claim, write exactly:
Evidence needed

Repository: {{repo}}
Report identifier: {{report_id}}
Source task issue: {{source_task_issue}}
Instruction file: {{instruction_file}}
Background file: {{background_file}}
Target files:
{{target_files}}
Section title: {{section_title}}
Round: {{round_number}} of {{max_rounds}}

Quality bar:
{{quality_bar}}

Task:
{{task}}

Report instructions:
{{instruction_text}}

Background material:
{{background_text}}

Current target file contents:
{{target_context}}

Return only the structured JSON object requested by the API schema. The JSON must include one file entry for each target file and no file entries outside the target file list.
