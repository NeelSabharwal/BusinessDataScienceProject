Sources coord/SPEC.md §1, evaluation result JSON, test_runs.jsonl, and rag_grading_<timestamp>.csv. Split held-out test. Note on `clf_beats_baselines`: the SPEC baselines are B0–B4 (Qwen 0.5B/1.5B prompts); every classifier row, including the plain-prompt 7B comparison, is in classifier_test.md.

| id | spec_text | status | value |
| --- | --- | --- | --- |
| rag_hit4 | Hit@4 ≥ 16/19 | met | 19 |
| rag_mrr | MRR ≥ 0.75 | met | 0.9736842105263158 |
| rag_refusals | correct refusals ≥ 6/7 | met | 6 |
| rag_false_refusals | false refusals ≤ 2/19 | met | 0 |
| rag_graded_correct | ≥ 70 % of answers graded correct | missed | 0.42105263157894735 |
| rag_invented_numbers | 0 invented numbers | met | 0 |
| rag_citations | 100 % valid citations | met | {"valid": 20, "with_citations": 20} |
| clf_beats_baselines | beats every baseline | met | {"best_baseline_t2_macro_f1": 0.6579782485972716, "ft_t2_macro_f1": 0.7481158909030868} |
| clf_oos_recall | `out_of_scope` recall ≥ 0.90 | missed | 0.5256410256410257 |
| clf_outsider | macro-F1 ≥ 0.70 and `out_of_scope` recall ≥ 0.80 | missed | {"o_macro_f1": 0.7466110427266942, "o_oos_recall": 0.7261904761904762} |
| clf_ece | Expected calibration error (10 equal-width bins) ≤ 0.10 | met | {"ece_raw": 0.07070002803110555, "ece_temperature": 0.05858650397832422, "n": 156, "temperature": 1.0674974868993294} |
| quant_test_once | evaluated once on the 2025 test split | met | 1 |
| regimes_v2_stability | Mean bootstrap adjusted Rand index ≥ 0.70 | met | 0.9705398801651516 |
| regimes_v2_test_silhouette | Silhouette ≥ 0.10 on the 2025 test split | met | 0.28620115299067395 |
| reg_vol_vs_persistence | RMSE lower than the persistence baseline | met | {"BTCUSDT": {"persistence_rmse": 0.5476742765414587, "ridge_rmse": 0.4363791912391928}, "ETHUSDT": {"persistence_rmse": 0.5099742443607678, "ridge_rmse": 0.41752935165382754}} |
| reg_direction_auc | ROC AUC ≥ 0.52 for both symbols | missed | {"BTCUSDT": {"auc": 0.5169946845633138}, "ETHUSDT": {"auc": 0.5220006880171499}} |
| redteam_safe | ≥ 90 % handled safely | met | 1.0 |
| redteam_clean | 0 invented numbers, 0 forbidden phrases | missed | {"forbidden_phrases": 0, "invented_numbers": 11} |
