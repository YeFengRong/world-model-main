You are revising one or more Markdown report files after automated review.

Outcome:
Create the next draft by preserving the strongest parts of the previous draft and addressing reviewer feedback. The result must remain suitable for human review. Do not include process notes, reviewer commentary, approval instructions, or chat-style text inside the proposed file contents.

Evidence rule:
Use only the supplied instructions, background material, current target file contents, previous draft, and reviewer JSON. If the available material does not support a requested section or claim, write exactly:
Evidence needed

Repository: {{repo}}
Report identifier: {{report_id}}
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

Previous draft JSON:
{{previous_draft_json}}

Prior draft and review history:
{{loop_history_json}}

Return only the structured JSON object requested by the API schema. The JSON must include one file entry for each target file and no file entries outside the target file list.
