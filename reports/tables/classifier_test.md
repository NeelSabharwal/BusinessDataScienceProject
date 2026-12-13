Source classifier_20261210T223030Z.json. Split held-out test: hard = 156 hand-written questions, outsider = 81 questions, synthetic test = 221 rows. 95 % bootstrap interval for hard macro-F1; McNemar exact test against the FT seed-42 model. The SPEC target `clf_beats_baselines` compares with B0–B4 only; the plain-prompt 7B comparison scores higher than the fine-tuned mean (0.809 vs 0.748).

| model | role | hard_macro_f1 | hard_macro_f1_95ci | mcnemar_p_vs_ft42 | hard_oos_recall | outsider_macro_f1 | outsider_oos_recall | synthetic_test_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | SPEC baseline | 0.048 | 0.033–0.062 | <0.001 | 0.0 | 0.037 | 0.0 | 0.044 |
| B1 | SPEC baseline | 0.5 | 0.423–0.570 | <0.001 | 0.115 | 0.57 | 0.107 | 0.574 |
| B2 | SPEC baseline | 0.634 | 0.551–0.703 | 0.036 | 0.269 | 0.551 | 0.321 | 0.719 |
| B3 | SPEC baseline | 0.658 | 0.579–0.727 | 0.081 | 0.846 | 0.511 | 0.857 | 0.737 |
| B4 Qwen/Qwen2.5-0.5B-Instruct | SPEC baseline | 0.417 | 0.343–0.485 | <0.001 | 0.077 | 0.474 | 0.214 | 0.49 |
| B4 Qwen/Qwen2.5-1.5B-Instruct | SPEC baseline | 0.473 | 0.391–0.549 | <0.001 | 0.269 | 0.665 | 0.571 | 0.784 |
| CMP B4 ollama:qwen2.5:7b-instruct | plain-prompt comparison (not a SPEC baseline) | 0.809 | 0.744–0.866 | 0.144 | 0.615 | 0.795 | 0.714 | 0.805 |
| FT 42 | fine-tuned SetFit (graded model) | 0.744 | 0.668–0.807 |  | 0.5 | 0.737 | 0.714 | 0.846 |
| FT 43 | fine-tuned SetFit (graded model) | 0.753 | 0.679–0.815 | 1.000 | 0.577 | 0.743 | 0.75 | 0.872 |
| FT 44 | fine-tuned SetFit (graded model) | 0.748 | 0.674–0.810 | 1.000 | 0.5 | 0.76 | 0.714 | 0.877 |
| CMP DistilBERT 42 | fine-tuned comparison | 0.763 | 0.690–0.829 | 0.711 | 0.615 | 0.594 | 0.607 | 0.834 |
