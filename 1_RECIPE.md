# Training recipe

`microsoft/deberta-v3-large` (435M parameters), two-logit head, 512 tokens. Score = logit(unsafe) - logit(safe).

## Data
| Source | Target |
|---|---|
| ToxicChat (`lmsys/toxic-chat`, toxicchat0124 train) | dataset label |
| Aegis 2.0 (`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, train) | dataset label, smoothed |
| WildGuardMix (`allenai/wildguardmix`, train) | guard scores |
| WildJailbreak (`allenai/wildjailbreak`, train) | guard scores |
| HarmAug text (`hbseong/HarmAug_generated_dataset`, prompts only) | guard scores |
| WildChat first turns (`allenai/WildChat-1M`) | guard scores |

Row counts and revisions: `data_manifest.json`. OR-Bench, XSTest, JailbreakBench, HarmBench, AdvBench and FalseReject were not used as training sources.

## Targets
Guard scores are the mean calibrated log-odds of three open guards (Qwen3Guard-Gen-8B, Granite Guardian 4.1 8B, Shieldstral 3B), used as soft labels.

## Settings
| | |
|---|---|
| Loss | soft cross-entropy |
| Optimiser | AdamW (PyTorch, fused), betas 0.9 and 0.999, lr 2e-5, 10% warm-up then linear decay to zero, weight decay 0.01 (none on biases and LayerNorm weights), clip 0.5, epsilon 5e-9 |
| Batch, steps | 16 x 2, 1.3246 passes over the training rows, no early stopping |
| Tokenizer | the stored `tokenizer.json`, read as it is |
| Precision | FP32, TF32 matmuls |
| Seeds | 13 (released), 42, 99 |
| Split seed | `split_seed` in `training_config.json` seeds the data build's stratified 90/10 split of ToxicChat's training split into training rows and ToxicChat development rows; the data build is not published, so `train.py` only checks that the key is present |

Everything else: `training_config.json`.
