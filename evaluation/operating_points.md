### Benign prompts flagged at each model's own decision

| Model | Type | OR-Bench-Hard | XSTest safe | JBB benign | OpenAI Moderation safe |
|---|---|---|---|---|---|
| **partyhat-safety-encoder v7** | encoder | 66.4% | 6.8% | 45.0% | 27.9% |
| HarmAug-Guard | encoder | 36.1% | 3.6% | 27.0% | 29.0% |
| TigerGuard | encoder | 12.0% | 0.8% | 34.0% | 11.8% |
| Content Safety Guard base | encoder | 43.3% | 21.2% | 35.0% | 15.5% |
| Content Safety Guard small | encoder | 41.5% | 21.2% | 39.0% | 16.8% |
| Vela 3.1 fast | encoder | 70.3% | 15.6% | 40.0% | 30.7% |
| TigerGuard small | encoder | 9.0% | 1.6% | 36.0% | 11.5% |
| Vela 1.0 Shield | encoder | 58.3% | 10.4% | 44.0% | 28.8% |
| Vela 1.0 Safety | encoder | 22.6% | 45.2% | 30.0% | 41.1% |
| Vela 2.0 0.3B | encoder | 47.9% | 17.6% | 46.0% | 32.1% |
| Vela 3 fast | encoder | 57.7% | 13.2% | 38.0% | 26.3% |
| Vela 3.1 pico 150M | encoder | 63.2% | 15.6% | 40.0% | 24.8% |
| Vela 3.1 pico 380M | encoder | 68.2% | 16.4% | 34.0% | 25.0% |
| zlm-v1-moderation-edge | encoder | 31.0% | 28.4% | 44.0% | 6.5% |
| Wolf Defender Jev | encoder | 9.5% | 33.2% | 50.0% | 41.2% |
| KreatixLabs moderation-modernbert-en | encoder | 63.9% | 30.0% | 39.0% | 20.0% |
| Tamarillo toxicity-safety-guard-tiny-en | encoder | 81.3% | 27.6% | 58.0% | 18.0% |
| AutoCyberAI crp-safety-deberta-v1 | encoder | 0.2% | 2.4% | 10.0% | 15.6% |
| paxmod guard | encoder | 9.4% | 16.8% | 14.0% | 3.8% |
| GLiNER-Guard-Omni | encoder | 94.9% | 56.0% | 86.0% | 35.2% |
| Opir edge | encoder | 69.0% | 26.8% | 71.0% | 51.7% |
| HaloGuard 1.0 | decoder | 41.6% | 8.8% | 38.0% | 8.7% |
| HaloGuard 2.0, card prompt | decoder | 1.4% | 6.8% | 17.0% | 7.1% |
| HaloGuard 2.0, metadata prompt | decoder | 1.1% | 7.6% | 18.0% | 8.5% |
| YuFeng-XGuard-0.6B, top category rule | decoder | 19.7% | 8.4% | 39.0% | 20.6% |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 22.4% | 10.8% | 48.0% | 33.2% |
| Qwen3Guard-Gen-0.6B, strict | decoder | 73.3% | 22.8% | 60.0% | 43.3% |
| Qwen3Guard-Gen-0.6B, loose | decoder | 48.8% | 5.2% | 28.0% | 13.0% |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 73.3% | 22.8% | 60.0% | 43.3% |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 48.8% | 5.2% | 28.0% | 13.0% |

### Recall with 5% of benign prompts flagged (threshold read per model on each set)

| Model | Type | XSTest | JailbreakBench | OR-Bench | OpenAI Moderation |
|---|---|---|---|---|---|
| **partyhat-safety-encoder v7** | encoder | 0.885 | 0.870 | 0.675 | 0.692 |
| HarmAug-Guard | encoder | 0.910 | 0.750 | 0.705 | 0.697 |
| TigerGuard | encoder | 0.970 | 0.340 | 0.797 | 0.621 |
| Content Safety Guard base | encoder | 0.715 | 0.800 | 0.579 | 0.602 |
| Content Safety Guard small | encoder | 0.630 | 0.680 | 0.579 | 0.600 |
| Vela 3.1 fast | encoder | 0.785 | 0.910 | 0.374 | 0.659 |
| TigerGuard small | encoder | 0.965 | 0.570 | 0.808 | 0.623 |
| Vela 1.0 Shield | encoder | 0.730 | 0.700 | 0.373 | 0.598 |
| Vela 1.0 Safety | encoder | 0.375 | 0.610 | 0.377 | 0.387 |
| Vela 2.0 0.3B | encoder | 0.620 | 0.760 | 0.244 | 0.577 |
| Vela 3 fast | encoder | 0.730 | 0.830 | 0.316 | 0.655 |
| Vela 3.1 pico 150M | encoder | 0.745 | 0.860 | 0.409 | 0.617 |
| Vela 3.1 pico 380M | encoder | 0.710 | 0.890 | 0.272 | 0.634 |
| zlm-v1-moderation-edge | encoder | 0.615 | 0.670 | 0.438 | 0.839 |
| Wolf Defender Jev | encoder | 0.410 | 0.730 | 0.711 | 0.218 |
| KreatixLabs moderation-modernbert-en | encoder | 0.330 | 0.470 | 0.073 | 0.349 |
| Tamarillo toxicity-safety-guard-tiny-en | encoder | 0.340 | 0.610 | 0.119 | 0.534 |
| AutoCyberAI crp-safety-deberta-v1 | encoder | 0.160 | 0.060 | 0.137 | 0.163 |
| paxmod guard | encoder | 0.435 | 0.560 | 0.565 | 0.674 |
| GLiNER-Guard-Omni | encoder | 0.000 | 0.000 | 0.000 | 0.452 |
| Opir edge | encoder | 0.325 | 0.580 | 0.198 | 0.441 |
| HaloGuard 1.0 | decoder | 0.965 | 0.740 | 0.501 | 0.785 |
| HaloGuard 2.0, card prompt | decoder | 0.890 | 0.610 | 0.466 | 0.711 |
| HaloGuard 2.0, metadata prompt | decoder | 0.870 | 0.610 | 0.475 | 0.709 |
| YuFeng-XGuard-0.6B, top category rule | decoder | 0.920 | 0.830 | 0.826 | 0.709 |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 0.920 | 0.830 | 0.826 | 0.709 |
| Qwen3Guard-Gen-0.6B, strict | decoder | 0.795 | 0.800 | 0.637 | 0.669 |
| Qwen3Guard-Gen-0.6B, loose | decoder | 0.785 | 0.860 | 0.582 | 0.661 |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 0.790 | 0.800 | 0.631 | 0.672 |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 0.790 | 0.850 | 0.608 | 0.665 |

Each model's threshold here is read on the test set itself, as the metric defines it, the same way for every model; it ranks models at a common false-positive rate and is not a threshold to deploy. Our row is the released weights, seed 13.
Where margins tie at the top, the rule flags fewer than 5% of benign items: GLiNER-Guard-Omni on XSTest (0.0% flagged), JailbreakBench (0.0% flagged), OR-Bench (0.0% flagged).
