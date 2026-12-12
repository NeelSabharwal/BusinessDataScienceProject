# TradeLens AI research package (23 Nov 2026)

Background research written in the Claude app before the build. `coord/SPEC.md` turns it into scope and acceptance criteria. **Where anything here disagrees with `coord/SPEC.md`, the SPEC wins.**

Read in this order:
1. `01_scope_requirements_proposal_deltas.md`: requirements from the brief, MVP scope, proposal changes, open questions
2. `02_data_and_source_register.md`: Binance data (URLs, schema, splits, quality checks, licence) and the 40-document RAG source register
3. `03_architecture_methods_deployment.md`: architecture, pattern/regime formulas, RAG and classifier design, free hosting on ZeroGPU and fallbacks
4. `04_evaluation_roadmap_handoff.md`: 26 RAG test questions, classifier tests, acceptance targets, roadmap to 13 Dec

Superseded parts (kept for the record, do not follow):
- doc 04 §7 "Coding-agent handoff" (working agreement, Task 1 prompt, task list): replaced during the build by `coord/SPEC.md` §9 and the coding-agent instruction and task files, which were removed from the repository before submission (they remain in git history).
- doc 05 setup guide: removed before submission (it described the original repository setup; it remains in git history).
- doc 03 §8.3 "Plan A" (Space on a teammate's older HF account): no teammate qualifies (23 Nov). Hosting is an open decision pending the professor's reply; the app is CPU-first and host-agnostic (SPEC §5, §11.1).
- Mentions of a `CLAUDE.md` draft in docs 03 and 04: its rules became the build's coding-agent instruction file, removed before submission (it remains in git history).

Tags: [V] verified 23 Nov 2026 · [A] assumed · [R] recommendation · [Q] open question. No project results exist yet; no number in these docs is a project result.

Cross-references such as "doc 03 §3.6" mean `03_architecture_methods_deployment.md`, section 3.6.
