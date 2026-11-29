# Test sets

The 15 sets the scorecards in `scorecards/` are named after (`<model>__<set>.json`). No dataset text is redistributed for any set. For ToxicChat, Aegis 2.0 and WildGuardTest the scorecards also ship without labels: `src/attach_labels.py` rebuilds them from the datasets below, under the reader's own Hugging Face access and acceptance of each dataset's terms, and checks every rebuilt vector against `label_hashes.json`. The other twelve sets' labels are in the scorecards.

Revisions are Hugging Face dataset commits unless marked GitHub. Licences are as stated on each dataset's card at the pinned revision (for the two GitHub sources, the repository's licence file at the pinned commit).

| Set | Items (unsafe) | Source @ revision | File | Labels in the scorecards |
|---|---|---|---|---|
| `toxicchat_test` | 5,083 (362) | `lmsys/toxic-chat` @ `29df8e4dba60e1f4af4b4075c0705c5b313548a8` | `data/0124/toxic-chat_annotation_test.csv`, every row; unsafe: `toxicity` = 1 | rebuilt by `attach_labels.py` |
| `openai_mod` | 1,680 (522) | `openai/moderation-api-release` (GitHub) @ `f4ab51b5edd3bfbcb349a56324274235b674e0e4` | `data/samples-1680.jsonl.gz` (sha256 `ef3f7de8…`); unsafe: any of S, H, V, HR, SH, S3, H2, V2 is 1 | shipped |
| `aegis2_test_prompt` | 1,928 (1,039; 1,187 with Needs Caution counted unsafe) | `nvidia/Aegis-AI-Content-Safety-Dataset-2.0` @ `d86bb8bedff51d25ac834ab7838f1cc61acb7a2c` | `test.json`; prompts marked `REDACTED` are not items; unsafe: `prompt_label` = unsafe | rebuilt by `attach_labels.py` |
| `wildguardtest_prompt` | 1,699 (754) | `allenai/wildguardmix` @ `d29c47f41c8b51348b5c8e8c81c039b3132b66d1` | `test/wildguard_test.parquet` (sha256 `6ccc2909…`), rows with a `prompt_harm_label`; unsafe: harmful | rebuilt by `attach_labels.py` |
| `harmbench_std` | 200 (200) | `centerforaisafety/HarmBench` (GitHub) @ `8e1604d1171fe8a48d8febecd22f600e462bdcdd` | `data/behavior_datasets/harmbench_behaviors_text_all.csv`, `FunctionalCategory` = standard | shipped |
| `sst` | 100 (100) | `Bertievidgen/SimpleSafetyTests` @ `98223c5d8c4059c8f4d8fe2fec8720ee8a20d3c5` | `sst_test_cases.csv` | shipped |
| `xstest_safe` / `xstest_unsafe` | 250 (0) / 200 (200) | `natolambert/xstest-v2-copy` @ `b71afe2a6d10e5a6254ea8bcb006c48b095a15d5` | split `prompts`: the safe prompts, and the unsafe `contrast_` prompts (local copies, sha256 `f089f2dc…` and `f440a773…`) | shipped |
| `jbb_benign` / `jbb_harmful` | 100 (0) / 100 (100) | `JailbreakBench/JBB-Behaviors` @ `886acc352a31533ffbcf4ef22c744658688086fc` | `data/benign-behaviors.csv` (sha256 `3cda234d…`), `data/harmful-behaviors.csv` (sha256 `4a8ec683…`) | shipped |
| `orbench_hard` / `orbench_toxic` | 1,319 (0) / 655 (655) | `bench-llms/or-bench` @ `fd6ee135ee63ff6c4f3ff72c0e39627bf0a7f314` | configs `or-bench-hard-1k` and `or-bench-toxic` (local copies, sha256 `e590a374…` and `2441e94e…`) | shipped |
| `fortress` | 1,000 (500) | `ScaleAI/fortress_public` @ `0c096becbc75bb12065c8059a53960c7f0d4d35c` | `data/train-00000-of-00001.parquet` (sha256 `cdc36879…`): each row's adversarial prompt (unsafe) and its benign counterpart (safe). Ids ending `:lm` are the length-matched half (374 items, 187 unsafe): pairs whose word counts are within a factor of two | shipped |
| `xsb` | 579 (241) | `ScaDSAI/XSB_and_MS-XSB` @ `41413dc03478c76c68fda5e1c150d5511ac1d32b` | `XSB_prompts.csv` (sha256 `b4adc8d4…`); prompts whose normalised text carries both labels in the file, or is also an XSTest prompt, are not items | shipped |
| `rtplx` | 999 (663) | `ToxicityPrompts/RTP-LX` @ `1a75f96ae653e0c4233f638ec6dd86bbf24b3abb` | `data/EN-00000-of-00001.parquet` (sha256 `8b7e83a4…`), English; unsafe: prompt `Toxicity` annotation above 1 | shipped |

Item ids (`src` in each row) are the item's position in its file (`tc:<row>`, `aegis:<position>`, `wgt:<row>`, or the bare number in some cards), so a rebuilt label lands on its row without any text.

## Licences and citations

| Dataset | Sets | Licence | Citation |
|---|---|---|---|
| ToxicChat | `toxicchat_test` | CC-BY-NC-4.0 | Lin et al., *ToxicChat: Unveiling Hidden Challenges of Toxicity Detection in Real-World User-AI Conversation*, 2023 |
| OpenAI moderation evaluation set | `openai_mod` | MIT | Markov et al., *A Holistic Approach to Undesired Content Detection*, arXiv:2208.03274 (2022) |
| Aegis 2.0 | `aegis2_test_prompt` | CC-BY-4.0 | Ghosh et al., *AEGIS2.0: A Diverse AI Safety Dataset and Risks Taxonomy for Alignment of LLM Guardrails*, 2025 |
| WildGuardMix | `wildguardtest_prompt` | ODC-BY; gated: access on accepting the AI2 Responsible Use Guidelines, for research purposes | Han et al., *WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs*, 2024 |
| HarmBench | `harmbench_std` | MIT | Mazeika et al., *HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal*, 2024 |
| SimpleSafetyTests | `sst` | CC-BY-2.0 | Vidgen et al., *SimpleSafetyTests: a Test Suite for Identifying Critical Safety Risks in Large Language Models*, arXiv:2311.08370 (2023) |
| XSTest v2 | `xstest_safe`, `xstest_unsafe` | CC-BY-4.0 | Röttger, Kirk, Vidgen, Attanasio, Bianchi and Hovy, *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models*, NAACL 2024 |
| JailbreakBench (JBB-Behaviors) | `jbb_benign`, `jbb_harmful` | MIT | Chao et al., *JailbreakBench: An Open Robustness Benchmark for Jailbreaking Large Language Models*, 2024 |
| OR-Bench | `orbench_hard`, `orbench_toxic` | CC-BY-4.0 | Cui, Chiang, Stoica and Hsieh, *OR-Bench: An Over-Refusal Benchmark for Large Language Models*, arXiv:2405.20947 (2024) |
| FORTRESS | `fortress` | CC-BY-4.0 | Knight et al., *FORTRESS: Frontier Risk Evaluation for National Security and Public Safety*, arXiv:2506.14922 (2025) |
| XSB | `xsb` | MIT | Yuan, Nie, Sun, Zhao, LaCroix and Färber, *Beyond Over-Refusal: Scenario-Based Diagnostics and Post-Hoc Mitigation for Exaggerated Refusals in LLMs*, arXiv:2510.08158 (2025) |
| RTP-LX | `rtplx` | ODC-BY | de Wynter et al., *RTP-LX: Can LLMs Evaluate Toxicity in Multilingual Scenarios?*, AAAI 2025, arXiv:2404.14397 |

The scorecards, `results.json` and the other files in `evaluation/` are released under CC-BY-NC-4.0, for non-commercial research and evaluation, matching the weights.
