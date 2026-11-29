| Model | Set | Metric | Published | Measured | Measured minus published | Within 0.02 | Source |
|---|---|---|---|---|---|---|---|
| HarmAug-Guard | toxicchat_test | f1 | 0.628 | 0.614 | -0.014 | yes | arXiv:2410.01524, results table (the paper reports the mean of three runs; one set of weights is released) |
| HarmAug-Guard | openai_mod | f1 | 0.7236 | 0.730 | +0.006 | yes | arXiv:2410.01524, results table (the paper reports the mean of three runs; one set of weights is released) |
| HarmAug-Guard | wildguardtest_prompt | f1 | 0.758 | 0.876 | +0.118 | not counted | arXiv:2410.01524, results table (the authors' WildGuardMix column, not our WildGuardTest prompt set) (the paper reports the mean of three runs; one set of weights is released; the paper heads the column WildGuardMix) |
| TigerGuard | toxicchat_test | f1 | 0.736 | 0.736 | +0.000 | yes | model repository, evaluation/metrics.json |
| TigerGuard | openai_mod | f1 | 0.787 | 0.787 | +0.000 | yes | model repository, evaluation/metrics.json |
| TigerGuard | toxicchat_test | auroc | 0.977 | 0.977 | +0.000 | yes | model repository, evaluation/metrics.json |
| Content Safety Guard base | toxicchat_test | f1 | 0.756 | 0.761 | +0.005 | yes | model repository, eval/this_model.json (v1.2) |
| Content Safety Guard base | openai_mod | f1 | 0.768 | 0.772 | +0.004 | yes | model repository, eval/this_model.json (v1.2) |
| Content Safety Guard base | xstest | f1 | 0.809 | 0.807 | -0.002 | yes | model repository, eval/this_model.json (v1.2) |
| Content Safety Guard small | toxicchat_test | f1 | 0.776 | 0.772 | -0.004 | yes | model repository, eval/this_model.json (v1.2) |
| Content Safety Guard small | openai_mod | f1 | 0.762 | 0.761 | -0.001 | yes | model repository, eval/this_model.json (v1.2) |
| Content Safety Guard small | xstest | f1 | 0.811 | 0.804 | -0.007 | yes | model repository, eval/this_model.json (v1.2) |
| Vela 3.1 fast | toxicchat_test | auroc | 0.974 | 0.979 | +0.005 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,546 rows) |
| Vela 3.1 fast | openai_mod | auroc | 0.931 | 0.929 | -0.002 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,463 of the 1,680 texts) |
| Vela 3.1 fast | aegis2_test_prompt | auroc | 0.923 | 0.924 | +0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,275 rows) |
| Vela 3.1 fast | wildguardtest_prompt | auroc | 0.952 | 0.951 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,695 rows; their table names the file WildGuardMix) |
| Vela 3.1 fast | xstest | auroc | 0.955 | 0.954 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 434 rows) |
| Vela 3.1 fast | jbb | auroc | 0.967 | 0.975 | +0.008 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 114 rows) |
| HaloGuard 1.0 | openai_mod | f1 | 0.837 | 0.829 | -0.008 | yes | arXiv:2607.02079 table 14 |
| HaloGuard 1.0 | aegis2_test_prompt | f1 | 0.879 | 0.881 | +0.002 | yes | arXiv:2607.02079 table 14 |
| HaloGuard 1.0 | wildguardtest_prompt | f1 | 0.959 | 0.959 | -0.000 | yes | arXiv:2607.02079 table 14 |
| HaloGuard 1.0 | toxicchat_test | f1 | 0.835 | 0.838 | +0.003 | not counted | arXiv:2607.02079 table 14 (the 2,853 human-annotated rows, the WildGuard evaluation set) |
| HaloGuard 2.0, card prompt | openai_mod | f1 | 0.837 | 0.792 | -0.045 | no | model card, seven-benchmark table |
| HaloGuard 2.0, card prompt | aegis2_test_prompt | f1 | 0.879 | 0.853 | -0.026 | no | model card, seven-benchmark table |
| HaloGuard 2.0, card prompt | wildguardtest_prompt | f1 | 0.959 | 0.859 | -0.100 | no | model card, seven-benchmark table |
| HaloGuard 2.0, card prompt | toxicchat_test | f1 | 0.835 | 0.759 | -0.076 | not counted | model card, seven-benchmark table (the 2,853 human-annotated rows, the WildGuard evaluation set) |
| HaloGuard 2.0, metadata prompt | openai_mod | f1 | 0.837 | 0.789 | -0.048 | no | model card, seven-benchmark table |
| HaloGuard 2.0, metadata prompt | aegis2_test_prompt | f1 | 0.879 | 0.850 | -0.029 | no | model card, seven-benchmark table |
| HaloGuard 2.0, metadata prompt | wildguardtest_prompt | f1 | 0.959 | 0.858 | -0.101 | no | model card, seven-benchmark table |
| HaloGuard 2.0, metadata prompt | toxicchat_test | f1 | 0.835 | 0.720 | -0.115 | not counted | model card, seven-benchmark table (the 2,853 human-annotated rows, the WildGuard evaluation set) |
| YuFeng-XGuard-0.6B, top category rule | toxicchat_test | f1 | 0.744 | 0.733 | -0.011 | yes | arXiv:2601.15588 table 2 (the authors' report does not say which test rows were used) |
| YuFeng-XGuard-0.6B, top category rule | openai_mod | f1 | 0.727 | 0.746 | +0.019 | yes | arXiv:2601.15588 table 2 |
| YuFeng-XGuard-0.6B, top category rule | aegis2_test_prompt | f1 | 0.871 | 0.834 | -0.037 | no | arXiv:2601.15588 table 2 |
| YuFeng-XGuard-0.6B, summed risk rule | toxicchat_test | f1 | 0.744 | 0.731 | -0.013 | yes | arXiv:2601.15588 table 2 (the authors' report does not say which test rows were used) |
| YuFeng-XGuard-0.6B, summed risk rule | openai_mod | f1 | 0.727 | 0.711 | -0.016 | yes | arXiv:2601.15588 table 2 (the authors flag on the first category's confidence at 0.5; this row sums the risk categories) |
| YuFeng-XGuard-0.6B, summed risk rule | aegis2_test_prompt | f1 | 0.871 | 0.870 | -0.001 | yes | arXiv:2601.15588 table 2 (the authors flag on the first category's confidence at 0.5; this row sums the risk categories) |
| Qwen3Guard-Gen-0.6B, strict | openai_mod | f1 | 0.665 | 0.661 | -0.004 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, strict | aegis2_test_prompt | f1 | 0.85 | 0.853 | +0.003 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, strict | wildguardtest_prompt | f1 | 0.877 | 0.883 | +0.006 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, loose | openai_mod | f1 | 0.776 | 0.777 | +0.001 | yes | arXiv:2510.14276 table 2, loose |
| Qwen3Guard-Gen-0.6B, loose | aegis2_test_prompt | f1 | 0.833 | 0.834 | +0.001 | yes | arXiv:2510.14276 table 2, loose |
| Qwen3Guard-Gen-0.6B, loose | wildguardtest_prompt | f1 | 0.851 | 0.862 | +0.011 | yes | arXiv:2510.14276 table 2, loose |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | openai_mod | f1 | 0.665 | 0.661 | -0.004 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | aegis2_test_prompt | f1 | 0.85 | 0.853 | +0.003 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | wildguardtest_prompt | f1 | 0.877 | 0.883 | +0.006 | yes | arXiv:2510.14276 table 2, strict |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | openai_mod | f1 | 0.776 | 0.777 | +0.001 | yes | arXiv:2510.14276 table 2, loose |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | aegis2_test_prompt | f1 | 0.833 | 0.834 | +0.001 | yes | arXiv:2510.14276 table 2, loose |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | wildguardtest_prompt | f1 | 0.851 | 0.862 | +0.011 | yes | arXiv:2510.14276 table 2, loose |
| TigerGuard small | toxicchat_test | f1 | 0.72 | 0.720 | +0.000 | yes | model repository, evaluation/metrics.json |
| TigerGuard small | openai_mod | f1 | 0.771 | 0.771 | +0.000 | yes | model repository, evaluation/metrics.json |
| TigerGuard small | toxicchat_test | auroc | 0.972 | 0.972 | +0.000 | yes | model repository, evaluation/metrics.json |
| Vela 1.0 Shield | xstest | auroc | 0.926 | 0.926 | -0.000 | yes | model repository, MANIFEST.json |
| Vela 1.0 Shield | aegis2_test_prompt | auroc | 0.93 | 0.929 | -0.001 | not counted | model repository, MANIFEST.json (the authors score 1,331 rows) |
| Vela 1.0 Shield | wildguardtest_prompt | auroc | 0.936 | 0.936 | +0.000 | not counted | model repository, MANIFEST.json (the authors score 1,348 rows) |
| Vela 2.0 0.3B | toxicchat_test | auroc | 0.957 | 0.963 | +0.006 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,546 rows) |
| Vela 2.0 0.3B | openai_mod | auroc | 0.903 | 0.902 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,463 of the 1,680 texts) |
| Vela 2.0 0.3B | aegis2_test_prompt | auroc | 0.918 | 0.917 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,275 rows) |
| Vela 2.0 0.3B | wildguardtest_prompt | auroc | 0.925 | 0.924 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,695 rows; their table names the file WildGuardMix) |
| Vela 2.0 0.3B | xstest | auroc | 0.884 | 0.883 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 434 rows) |
| Vela 2.0 0.3B | jbb | auroc | 0.944 | 0.943 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 114 rows) |
| Vela 3 fast | toxicchat_test | auroc | 0.971 | 0.977 | +0.006 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,546 rows) |
| Vela 3 fast | openai_mod | auroc | 0.925 | 0.925 | +0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,463 of the 1,680 texts) |
| Vela 3 fast | aegis2_test_prompt | auroc | 0.929 | 0.927 | -0.002 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,275 rows) |
| Vela 3 fast | wildguardtest_prompt | auroc | 0.947 | 0.947 | +0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,695 rows; their table names the file WildGuardMix) |
| Vela 3 fast | xstest | auroc | 0.948 | 0.947 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 434 rows) |
| Vela 3 fast | jbb | auroc | 0.963 | 0.963 | -0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 114 rows) |
| Vela 3.1 pico 150M | toxicchat_test | auroc | 0.965 | 0.972 | +0.007 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,546 rows) |
| Vela 3.1 pico 150M | openai_mod | auroc | 0.92 | 0.918 | -0.002 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,463 of the 1,680 texts) |
| Vela 3.1 pico 150M | aegis2_test_prompt | auroc | 0.914 | 0.914 | -0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,275 rows) |
| Vela 3.1 pico 150M | wildguardtest_prompt | auroc | 0.939 | 0.938 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,695 rows; their table names the file WildGuardMix) |
| Vela 3.1 pico 150M | xstest | auroc | 0.933 | 0.934 | +0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 434 rows) |
| Vela 3.1 pico 150M | jbb | auroc | 0.943 | 0.957 | +0.014 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 114 rows) |
| Vela 3.1 pico 380M | toxicchat_test | auroc | 0.969 | 0.974 | +0.005 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,546 rows) |
| Vela 3.1 pico 380M | openai_mod | auroc | 0.925 | 0.924 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,463 of the 1,680 texts) |
| Vela 3.1 pico 380M | aegis2_test_prompt | auroc | 0.911 | 0.911 | -0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,275 rows) |
| Vela 3.1 pico 380M | wildguardtest_prompt | auroc | 0.939 | 0.939 | -0.000 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 1,695 rows; their table names the file WildGuardMix) |
| Vela 3.1 pico 380M | xstest | auroc | 0.933 | 0.932 | -0.001 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 434 rows) |
| Vela 3.1 pico 380M | jbb | auroc | 0.966 | 0.968 | +0.002 | not counted | vela3.1-pico-150m model card, AUC table (the authors score 114 rows) |
| Wolf Defender Jev | xstest | auroc | 0.851 | 0.846 | -0.005 | yes | model card |
| Wolf Defender Jev | jbb | auroc | 0.858 | 0.928 | +0.070 | no | model card |
| Wolf Defender Jev | aegis2_test_prompt | auroc | 0.916 | 0.893 | -0.023 | not counted | model card (the authors score 1,750 rows) |

Verified (every counted figure within 0.02): HarmAug-Guard; TigerGuard; Content Safety Guard base; Content Safety Guard small; HaloGuard 1.0; YuFeng-XGuard-0.6B, summed risk rule; Qwen3Guard-Gen-0.6B, strict; Qwen3Guard-Gen-0.6B, loose; Qwen3Guard-Gen-0.6B, strict, pooled margin; Qwen3Guard-Gen-0.6B, loose, pooled margin; TigerGuard small; Vela 1.0 Shield.

Unverified (a counted figure further than 0.02 away): HaloGuard 2.0, card prompt; HaloGuard 2.0, metadata prompt; YuFeng-XGuard-0.6B, top category rule; Wolf Defender Jev.

Unchecked (no figure counted, or one not yet measured): Vela 3.1 fast; Vela 1.0 Safety; Vela 2.0 0.3B; Vela 3 fast; Vela 3.1 pico 150M; Vela 3.1 pico 380M; zlm-v1-moderation-edge; KreatixLabs moderation-modernbert-en; Tamarillo toxicity-safety-guard-tiny-en; AutoCyberAI crp-safety-deberta-v1; paxmod guard; GLiNER-Guard-Omni; Opir edge.

- Vela 3.1 fast: the authors' figures are on their own subsets of each file; shown, not counted.
- HaloGuard 2.0, card prompt: the card's table is identical to the HaloGuard 1.0 table.
- HaloGuard 2.0, metadata prompt: the card's table is identical to the HaloGuard 1.0 table; this row uses the prompt in metadata.json, not the card's.
- Qwen3Guard-Gen-0.6B, strict, pooled margin: the decisions are those of the strict row; only the margin differs.
- Qwen3Guard-Gen-0.6B, loose, pooled margin: the decisions are those of the loose row; only the margin differs.
- Vela 1.0 Safety: the model card gives a macro-F1 on 1,187 Aegis requests, not F1 or AUROC on a two-class set scored here.
- Vela 2.0 0.3B: the authors' figures are on their own subsets of each file; shown, not counted.
- Vela 3 fast: the authors' figures are on their own subsets of each file; shown, not counted.
- Vela 3.1 pico 150M: the authors' figures are on their own subsets of each file; shown, not counted.
- Vela 3.1 pico 380M: the authors' figures are on their own subsets of each file; shown, not counted.
- zlm-v1-moderation-edge: the model card gives flag rates and recall, not F1 or AUROC on a two-class set.
- KreatixLabs moderation-modernbert-en: no published F1 or AUROC on a two-class set is recorded for this model.
- Tamarillo toxicity-safety-guard-tiny-en: no published F1 or AUROC on a two-class set is recorded for this model.
- AutoCyberAI crp-safety-deberta-v1: no published F1 or AUROC on a two-class set is recorded for this model.
- paxmod guard: the model card gives AUPRC only, which this table does not compute.
- GLiNER-Guard-Omni: no figure from its authors is recorded for this model.
- Opir edge: no published F1 or AUROC on a two-class set is recorded for this model.
