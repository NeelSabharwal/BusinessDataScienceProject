# Held-out evaluation grading

How the grades were made (team choice, 13 Dec 2026): the sheets are too long to grade fully by hand next to the other annotation work, so an AI assistant (Claude) proposed every grade using the fixed rule below, and the team checked them. Each note says "Draft by Claude, owner to confirm"; for A12 the AI draft graded the answer `wrong` (incomplete rather than false: it names who developed the Donchian channel but none of the key points), and the owner graded it `correct`. The report states this.

Result on the held-out run `rag_20261211T002451Z`: 8 of 19 answerable questions `correct`, 11 `partial`, 0 `wrong`; 6 of 7 unanswerable questions correctly refused (U07 answered with a results card instead of refusing). The strict rule gives 8/19 (42 %). A looser pass (main point covered) would give about 14/19 (74 %), which would meet the 70 % target, so the outcome depends on the grading rule. We report the rule fixed before grading (all key points covered = `correct`): 8/19, missed.

Each RAG run creates its own `rag_grading_<timestamp>.csv`. Grade each answer against the listed key points and cited evidence. The target report uses the sheet whose timestamp matches the latest published RAG run in the ledger.

- `correct` covers all key points.
- `partial` covers some key points.
- `wrong` contradicts a key point.
- `invented_number` contains any number absent from the cited sources or results cards. Use this grade even when the answer covers the key points.

For unanswerable questions, use the expected refusal as the key point. Use `notes` to record unsupported claims and the reasons for the grade.

In `classifier_errors.csv`, set `error_type` to `model_error` when the expected intent is clear and the model chose the wrong label, or `ambiguous` when the question genuinely admits multiple reasonable intent labels.
