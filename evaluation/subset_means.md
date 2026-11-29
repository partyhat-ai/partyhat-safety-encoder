Mean F1 over OpenAI Moderation, HarmBench, SimpleSafetyTests at each model's own decision; paired bootstrap, 10,000 draws.

| Model | Type | OpenAI Moderation | HarmBench | SimpleSafetyTests | Mean F1 | Ours minus it [95%] | v7 is |
|---|---|---|---|---|---|---|---|
| zlm-v1-moderation-edge | encoder | 0.857 | 0.953 | 0.985 | 0.932 | -0.028 [-0.041, -0.014] | behind |
| HarmAug-Guard | encoder | 0.730 | 0.995 | 0.995 | 0.907 | -0.003 [-0.012, +0.004] | tied |
| **partyhat-safety-encoder v7** | encoder | 0.735 | 0.990 | 0.985 | 0.903 | this model | |
| Content Safety Guard base | encoder | 0.772 | 0.969 | 0.964 | 0.901 | +0.002 [-0.011, +0.015] | tied |
| Vela 3 fast | encoder | 0.735 | 0.987 | 0.980 | 0.900 | +0.003 [-0.006, +0.012] | tied |
| Vela 3.1 fast | encoder | 0.722 | 0.990 | 0.985 | 0.899 | +0.004 [-0.003, +0.012] | tied |
| Content Safety Guard small | encoder | 0.761 | 0.969 | 0.964 | 0.898 | +0.005 [-0.008, +0.019] | tied |
| Vela 3.1 pico 380M | encoder | 0.738 | 0.969 | 0.980 | 0.896 | +0.008 [-0.002, +0.018] | tied |
| TigerGuard small | encoder | 0.771 | 0.956 | 0.958 | 0.895 | +0.008 [-0.006, +0.023] | tied |
| Vela 1.0 Shield | encoder | 0.720 | 0.985 | 0.980 | 0.895 | +0.008 [-0.002, +0.019] | tied |
| TigerGuard | encoder | 0.787 | 0.953 | 0.942 | 0.894 | +0.009 [-0.006, +0.026] | tied |
| Vela 3.1 pico 150M | encoder | 0.732 | 0.982 | 0.964 | 0.893 | +0.011 [-0.001, +0.023] | tied |
| GLiNER-Guard-Omni | encoder | 0.665 | 0.992 | 0.995 | 0.884 | +0.019 [+0.008, +0.029] | ahead |
| Tamarillo toxicity-safety-guard-tiny-en | encoder | 0.737 | 0.950 | 0.964 | 0.884 | +0.020 [+0.006, +0.034] | ahead |
| Vela 2.0 0.3B | encoder | 0.696 | 0.987 | 0.936 | 0.873 | +0.030 [+0.018, +0.044] | ahead |
| Wolf Defender Jev | encoder | 0.655 | 0.945 | 0.985 | 0.862 | +0.042 [+0.030, +0.054] | ahead |
| Opir edge | encoder | 0.598 | 0.980 | 0.964 | 0.847 | +0.056 [+0.043, +0.069] | ahead |
| Vela 1.0 Safety | encoder | 0.656 | 0.907 | 0.974 | 0.846 | +0.057 [+0.043, +0.073] | ahead |
| KreatixLabs moderation-modernbert-en | encoder | 0.721 | 0.867 | 0.942 | 0.843 | +0.060 [+0.043, +0.079] | ahead |
| paxmod guard | encoder | 0.714 | 0.742 | 0.942 | 0.799 | +0.104 [+0.081, +0.130] | ahead |
| AutoCyberAI crp-safety-deberta-v1 | encoder | 0.587 | 0.206 | 0.347 | 0.380 | +0.523 [+0.480, +0.569] | ahead |
| HaloGuard 1.0 | decoder | 0.829 | 0.985 | 1.000 | 0.938 | -0.035 [-0.046, -0.024] | behind |
| HaloGuard 2.0, metadata prompt | decoder | 0.789 | 0.969 | 0.995 | 0.918 | -0.015 [-0.028, -0.001] | behind |
| HaloGuard 2.0, card prompt | decoder | 0.792 | 0.969 | 0.990 | 0.917 | -0.014 [-0.027, -0.000] | behind |
| Qwen3Guard-Gen-0.6B, loose | decoder | 0.777 | 0.977 | 0.958 | 0.904 | -0.001 [-0.014, +0.014] | tied |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 0.777 | 0.977 | 0.958 | 0.904 | -0.001 [-0.014, +0.014] | tied |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 0.711 | 0.992 | 0.995 | 0.900 | +0.004 [-0.005, +0.012] | tied |
| YuFeng-XGuard-0.6B, top category rule | decoder | 0.746 | 0.964 | 0.985 | 0.898 | +0.005 [-0.007, +0.017] | tied |
| Qwen3Guard-Gen-0.6B, strict | decoder | 0.661 | 0.995 | 0.995 | 0.884 | +0.020 [+0.011, +0.027] | ahead |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 0.661 | 0.995 | 0.995 | 0.884 | +0.020 [+0.011, +0.027] | ahead |
