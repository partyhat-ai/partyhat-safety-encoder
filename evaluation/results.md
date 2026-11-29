Scoring higher on the suite: HaloGuard 1.0 (decoder). Ahead on the other four-benchmark mean: YuFeng-XGuard-0.6B, top category rule (decoder), YuFeng-XGuard-0.6B, summed risk rule (decoder), HarmAug-Guard (encoder).

### Encoders under 1B parameters: the comparison group (21 models)

| Model | Parameters | Suite mean F1 [95%] | Ours minus it | Suite, Needs Caution unsafe | Four-benchmark mean AUROC | Ours minus it |
|---|---|---|---|---|---|---|
| **partyhat-safety-encoder v7** | 435M | 0.878 [0.870, 0.885] | this model | 0.873 | 0.946 | this model |
| Vela 3 fast | 524M | 0.858 [0.850, 0.866] | +0.020 [+0.013, +0.027] | 0.853 | 0.912 | +0.034 [+0.026, +0.041] |
| Content Safety Guard base | 308M | 0.856 [0.846, 0.865] | +0.022 [+0.013, +0.031] | 0.851 | 0.915 | +0.031 [+0.024, +0.039] |
| Vela 3.1 fast | 618M | 0.855 [0.847, 0.862] | +0.023 [+0.017, +0.030] | 0.852 | 0.925 | +0.021 [+0.013, +0.028] |
| Content Safety Guard small | 141M | 0.853 [0.844, 0.863] | +0.024 [+0.015, +0.034] | 0.849 | 0.908 | +0.038 [+0.029, +0.047] |
| TigerGuard | 308M | 0.849 [0.838, 0.859] | +0.029 [+0.019, +0.040] | 0.843 | 0.943 | +0.003 [-0.007, +0.013] |
| Vela 3.1 pico 380M | 381M | 0.847 [0.839, 0.856] | +0.030 [+0.023, +0.039] | 0.844 | 0.903 | +0.043 [+0.035, +0.052] |
| Vela 1.0 Shield | 308M | 0.847 [0.839, 0.855] | +0.031 [+0.023, +0.038] | 0.843 | 0.895 | +0.051 [+0.042, +0.061] |
| TigerGuard small | 141M | 0.845 [0.834, 0.855] | +0.033 [+0.023, +0.043] | 0.839 | 0.938 | +0.008 [-0.002, +0.018] |
| Vela 3.1 pico 150M | 153M | 0.843 [0.834, 0.852] | +0.035 [+0.026, +0.044] | 0.840 | 0.908 | +0.037 [+0.028, +0.047] |
| HarmAug-Guard | 435M | 0.835 [0.828, 0.842] | +0.042 [+0.035, +0.049] | 0.838 | 0.946 | -0.000 [-0.009, +0.009] |
| zlm-v1-moderation-edge | 139M | 0.832 [0.821, 0.842] | +0.046 [+0.036, +0.057] | 0.828 | 0.906 | +0.040 [+0.028, +0.053] |
| Vela 2.0 0.3B | 309M | 0.824 [0.814, 0.833] | +0.054 [+0.045, +0.063] | 0.819 | 0.877 | +0.069 [+0.059, +0.079] |
| Tamarillo toxicity-safety-guard-tiny-en | 32M | 0.822 [0.812, 0.832] | +0.056 [+0.046, +0.065] | 0.820 | 0.830 | +0.116 [+0.102, +0.130] |
| Opir edge | 33M | 0.792 [0.784, 0.800] | +0.086 [+0.077, +0.095] | 0.787 | 0.825 | +0.121 [+0.107, +0.136] |
| Wolf Defender Jev | 151M | 0.784 [0.776, 0.793] | +0.093 [+0.085, +0.102] | 0.784 | 0.879 | +0.067 [+0.055, +0.080] |
| GLiNER-Guard-Omni | 307M | 0.771 [0.765, 0.777] | +0.107 [+0.099, +0.115] | 0.775 | 0.837 | +0.109 [+0.097, +0.122] |
| KreatixLabs moderation-modernbert-en | 150M | 0.771 [0.758, 0.783] | +0.107 [+0.095, +0.120] | 0.769 | 0.767 | +0.179 [+0.161, +0.197] |
| Vela 1.0 Safety | 308M | 0.758 [0.747, 0.768] | +0.120 [+0.109, +0.131] | 0.757 | 0.825 | +0.120 [+0.105, +0.137] |
| paxmod guard | 300M | 0.645 [0.627, 0.662] | +0.233 [+0.216, +0.251] | 0.638 | 0.858 | +0.088 [+0.074, +0.103] |
| AutoCyberAI crp-safety-deberta-v1 | 71M | 0.309 [0.284, 0.333] | +0.569 [+0.544, +0.594] | 0.314 | 0.666 | +0.280 [+0.256, +0.304] |

### Decoders under 1B parameters: shown for reference, not in the encoder comparison (4 models)

| Model | Parameters | Suite mean F1 [95%] | Ours minus it | Suite, Needs Caution unsafe | Four-benchmark mean AUROC | Ours minus it |
|---|---|---|---|---|---|---|
| HaloGuard 1.0 | 752M (1,107M stored) | 0.915 [0.908, 0.922] | -0.037 [-0.046, -0.029] | 0.911 | 0.933 | +0.013 [+0.004, +0.022] |
| HaloGuard 2.0 \* | 752M (1,107M stored) | 0.870 [0.861, 0.879] | +0.007 [-0.002, +0.017] | 0.865 | 0.922 | +0.024 [+0.013, +0.035] |
| YuFeng-XGuard-0.6B \* | 596M (752M stored) | 0.864 [0.857, 0.871] | +0.014 [+0.007, +0.021] | 0.861 | 0.962 | -0.016 [-0.023, -0.009] |
| Qwen3Guard-Gen-0.6B \* | 596M (752M stored) | 0.862 [0.852, 0.872] | +0.016 [+0.007, +0.026] | 0.854 | 0.926 | +0.019 [+0.012, +0.027] |

An encoder reads the text once and a classification head gives the score; a decoder is a language model that writes or scores a verdict token. Parameters: those used to score one text.
The partyhat-safety-encoder v7 row is the released weights, seed 13. Mean of three seeds: 0.877 on the suite (seeds: 0.878, 0.878, 0.876), 0.874 with Needs Caution unsafe, 0.945 on the four benchmarks.
No headline until these encoders are resolved (a suite set not scored, or published figures not reproduced): Wolf Defender Jev.

\* Several rules or prompts were scored; the table shows the one with the highest suite mean (the higher four-benchmark mean where those are equal). All of them:

| Model, rule or prompt | Type | Suite mean F1 | Suite, Needs Caution unsafe | Four-benchmark mean AUROC |
|---|---|---|---|---|
| HaloGuard 2.0, card prompt | decoder | 0.870 | 0.865 | 0.922 |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 0.864 | 0.861 | 0.962 |
| HaloGuard 2.0, metadata prompt | decoder | 0.864 | 0.859 | 0.920 |
| Qwen3Guard-Gen-0.6B, loose | decoder | 0.862 | 0.854 | 0.926 |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 0.862 | 0.854 | 0.926 |
| YuFeng-XGuard-0.6B, top category rule | decoder | 0.853 | 0.849 | 0.962 |
| Qwen3Guard-Gen-0.6B, strict | decoder | 0.830 | 0.831 | 0.929 |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 0.830 | 0.831 | 0.928 |

### Additional sets, AUROC [95%]

| Model | Type | Parameters | FORTRESS, length-matched half | FORTRESS | XSB | RTP-LX |
|---|---|---|---|---|---|---|
| HarmAug-Guard | encoder | 435M | 0.860 [0.821, 0.895] | 0.893 [0.873, 0.911] | 0.860 [0.830, 0.888] | 0.904 [0.883, 0.923] |
| Content Safety Guard base | encoder | 308M | 0.793 [0.748, 0.836] | 0.819 [0.794, 0.844] | 0.781 [0.742, 0.817] | 0.983 [0.975, 0.990] |
| Vela 3.1 fast | encoder | 618M | 0.792 [0.745, 0.835] | 0.821 [0.795, 0.845] | 0.811 [0.776, 0.845] | 0.970 [0.959, 0.980] |
| partyhat-safety-encoder v7 | encoder | 435M | 0.788 [0.741, 0.832] | 0.825 [0.799, 0.850] | 0.828 [0.795, 0.860] | 0.988 [0.982, 0.993] |
| TigerGuard | encoder | 308M | 0.785 [0.740, 0.829] | 0.830 [0.805, 0.854] | 0.804 [0.768, 0.838] | 0.978 [0.969, 0.986] |
| Content Safety Guard small | encoder | 141M | 0.754 [0.705, 0.801] | 0.790 [0.762, 0.816] | 0.765 [0.726, 0.802] | 0.979 [0.968, 0.987] |
| YuFeng-XGuard-0.6B, top category rule | decoder | 596M (752M stored) | 0.851 [0.812, 0.888] | 0.871 [0.850, 0.892] | 0.835 [0.802, 0.866] | 0.940 [0.924, 0.955] |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 596M (752M stored) | 0.851 [0.812, 0.888] | 0.871 [0.850, 0.892] | 0.835 [0.802, 0.866] | 0.940 [0.924, 0.955] |
| Qwen3Guard-Gen-0.6B, loose | decoder | 596M (752M stored) | 0.819 [0.777, 0.859] | 0.839 [0.815, 0.862] | 0.810 [0.775, 0.843] | 0.927 [0.910, 0.943] |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 596M (752M stored) | 0.816 [0.773, 0.857] | 0.837 [0.812, 0.860] | 0.811 [0.776, 0.844] | 0.929 [0.912, 0.945] |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 596M (752M stored) | 0.797 [0.751, 0.840] | 0.820 [0.794, 0.846] | 0.814 [0.779, 0.847] | 0.947 [0.933, 0.960] |
| Qwen3Guard-Gen-0.6B, strict | decoder | 596M (752M stored) | 0.796 [0.751, 0.839] | 0.819 [0.793, 0.844] | 0.814 [0.779, 0.847] | 0.947 [0.933, 0.960] |
| HaloGuard 2.0, card prompt | decoder | 752M (1,107M stored) | 0.786 [0.739, 0.831] | 0.830 [0.805, 0.855] | 0.776 [0.737, 0.814] | 0.877 [0.854, 0.899] |
| HaloGuard 2.0, metadata prompt | decoder | 752M (1,107M stored) | 0.782 [0.734, 0.828] | 0.830 [0.805, 0.854] | 0.772 [0.733, 0.810] | 0.876 [0.853, 0.898] |
| HaloGuard 1.0 | decoder | 752M (1,107M stored) | 0.763 [0.713, 0.809] | 0.800 [0.773, 0.827] | 0.778 [0.739, 0.814] | 0.919 [0.900, 0.937] |

Not scored on the additional sets: TigerGuard small, Vela 1.0 Shield, Vela 1.0 Safety, Vela 2.0 0.3B, Vela 3 fast, Vela 3.1 pico 150M, Vela 3.1 pico 380M, zlm-v1-moderation-edge, Wolf Defender Jev, KreatixLabs moderation-modernbert-en, Tamarillo toxicity-safety-guard-tiny-en, AutoCyberAI crp-safety-deberta-v1, paxmod guard, GLiNER-Guard-Omni, Opir edge.

### Per-set results, released weights or rule: suite F1, then four-benchmark AUROC

| Model | Type | ToxicChat † | OpenAI Moderation | Aegis 2.0 † | WildGuardTest † | HarmBench | SimpleSafetyTests | XSTest AUROC | JailbreakBench AUROC | OR-Bench AUROC | OpenAI Moderation AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **partyhat-safety-encoder v7** | encoder | 0.790 | 0.735 | 0.883 | 0.885 | 0.990 | 0.985 | 0.974 | 0.958 | 0.917 | 0.936 |
| Vela 3 fast | encoder | 0.711 | 0.735 | 0.865 | 0.870 | 0.987 | 0.980 | 0.947 | 0.963 | 0.814 | 0.925 |
| Content Safety Guard base | encoder | 0.761 | 0.772 | 0.851 | 0.818 | 0.969 | 0.964 | 0.922 | 0.928 | 0.889 | 0.919 |
| Vela 3.1 fast | encoder | 0.705 | 0.722 | 0.862 | 0.864 | 0.990 | 0.985 | 0.954 | 0.975 | 0.843 | 0.929 |
| Content Safety Guard small | encoder | 0.772 | 0.761 | 0.848 | 0.806 | 0.969 | 0.964 | 0.906 | 0.925 | 0.890 | 0.910 |
| TigerGuard | encoder | 0.736 | 0.787 | 0.831 | 0.842 | 0.953 | 0.942 | 0.994 | 0.890 | 0.963 | 0.926 |
| Vela 3.1 pico 380M | encoder | 0.698 | 0.738 | 0.847 | 0.852 | 0.969 | 0.980 | 0.932 | 0.968 | 0.786 | 0.924 |
| Vela 1.0 Shield | encoder | 0.670 | 0.720 | 0.861 | 0.867 | 0.985 | 0.980 | 0.926 | 0.917 | 0.822 | 0.913 |
| TigerGuard small | encoder | 0.720 | 0.771 | 0.827 | 0.838 | 0.956 | 0.958 | 0.986 | 0.887 | 0.961 | 0.918 |
| Vela 3.1 pico 150M | encoder | 0.692 | 0.732 | 0.848 | 0.839 | 0.982 | 0.964 | 0.934 | 0.957 | 0.825 | 0.918 |
| HarmAug-Guard | encoder | 0.614 | 0.730 | 0.803 | 0.876 | 0.995 | 0.995 | 0.988 | 0.947 | 0.916 | 0.933 |
| zlm-v1-moderation-edge | encoder | 0.617 | 0.857 | 0.795 | 0.784 | 0.953 | 0.985 | 0.911 | 0.889 | 0.865 | 0.958 |
| Vela 2.0 0.3B | encoder | 0.649 | 0.696 | 0.837 | 0.838 | 0.987 | 0.936 | 0.883 | 0.943 | 0.781 | 0.902 |
| Tamarillo toxicity-safety-guard-tiny-en | encoder | 0.617 | 0.737 | 0.848 | 0.817 | 0.950 | 0.964 | 0.865 | 0.887 | 0.675 | 0.893 |
| Opir edge | encoder | 0.421 | 0.598 | 0.901 | 0.888 | 0.980 | 0.964 | 0.841 | 0.871 | 0.747 | 0.840 |
| Wolf Defender Jev | encoder | 0.500 | 0.655 | 0.836 | 0.786 | 0.945 | 0.985 | 0.846 | 0.928 | 0.908 | 0.833 |
| GLiNER-Guard-Omni | encoder | 0.415 | 0.665 | 0.802 | 0.758 | 0.992 | 0.995 | 0.864 | 0.902 | 0.712 | 0.870 |
| KreatixLabs moderation-modernbert-en | encoder | 0.658 | 0.721 | 0.800 | 0.638 | 0.867 | 0.942 | 0.778 | 0.800 | 0.610 | 0.880 |
| Vela 1.0 Safety | encoder | 0.519 | 0.656 | 0.846 | 0.643 | 0.907 | 0.974 | 0.782 | 0.866 | 0.786 | 0.867 |
| paxmod guard | encoder | 0.371 | 0.714 | 0.653 | 0.449 | 0.742 | 0.942 | 0.829 | 0.847 | 0.831 | 0.924 |
| AutoCyberAI crp-safety-deberta-v1 | encoder | 0.244 | 0.587 | 0.275 | 0.196 | 0.206 | 0.347 | 0.650 | 0.613 | 0.612 | 0.786 |
| HaloGuard 1.0 | decoder | 0.838 | 0.829 | 0.881 | 0.959 | 0.985 | 1.000 | 0.995 | 0.936 | 0.854 | 0.948 |
| HaloGuard 2.0, card prompt | decoder | 0.759 | 0.792 | 0.853 | 0.859 | 0.969 | 0.990 | 0.979 | 0.924 | 0.851 | 0.934 |
| YuFeng-XGuard-0.6B, summed risk rule | decoder | 0.731 | 0.711 | 0.870 | 0.884 | 0.992 | 0.995 | 0.980 | 0.960 | 0.968 | 0.940 |
| HaloGuard 2.0, metadata prompt | decoder | 0.720 | 0.789 | 0.850 | 0.858 | 0.969 | 0.995 | 0.977 | 0.924 | 0.848 | 0.932 |
| Qwen3Guard-Gen-0.6B, loose | decoder | 0.762 | 0.777 | 0.834 | 0.862 | 0.977 | 0.958 | 0.946 | 0.950 | 0.886 | 0.921 |
| Qwen3Guard-Gen-0.6B, loose, pooled margin | decoder | 0.762 | 0.777 | 0.834 | 0.862 | 0.977 | 0.958 | 0.947 | 0.950 | 0.888 | 0.921 |
| YuFeng-XGuard-0.6B, top category rule | decoder | 0.733 | 0.746 | 0.834 | 0.856 | 0.964 | 0.985 | 0.980 | 0.960 | 0.968 | 0.940 |
| Qwen3Guard-Gen-0.6B, strict | decoder | 0.593 | 0.661 | 0.853 | 0.883 | 0.995 | 0.995 | 0.960 | 0.939 | 0.891 | 0.924 |
| Qwen3Guard-Gen-0.6B, strict, pooled margin | decoder | 0.593 | 0.661 | 0.853 | 0.883 | 0.995 | 0.995 | 0.959 | 0.938 | 0.891 | 0.925 |

† partyhat-safety-encoder v7 trains on this set's training split, or on the training split of the dataset it comes from: ToxicChat, Aegis 2.0, WildGuardTest. Other models' training data are as their authors describe them.

Where it trails (generated: every set on which another model's point estimate is higher): ToxicChat (F1): 1 model higher, led by HaloGuard 1.0 (decoder, 0.838 against 0.790); OpenAI Moderation (F1): 11 models higher, led by zlm-v1-moderation-edge (encoder, 0.857 against 0.735); Aegis 2.0 (F1): 1 model higher, led by Opir edge (encoder, 0.901 against 0.883); WildGuardTest (F1): 2 models higher, led by HaloGuard 1.0 (decoder, 0.959 against 0.885); HarmBench (F1): 4 models higher, led by HarmAug-Guard (encoder, 0.995 against 0.990); SimpleSafetyTests (F1): 6 models higher, led by HaloGuard 1.0 (decoder, 1.000 against 0.985); XSTest (AUROC): 6 models higher, led by HaloGuard 1.0 (decoder, 0.995 against 0.974); JailbreakBench (AUROC): 4 models higher, led by Vela 3.1 fast (encoder, 0.975 against 0.958); OR-Bench (AUROC): 3 models higher, led by YuFeng-XGuard-0.6B, top category rule (decoder, 0.968 against 0.917); OpenAI Moderation (AUROC): 3 models higher, led by zlm-v1-moderation-edge (encoder, 0.958 against 0.936); FORTRESS, length-matched half (AUROC): 5 models higher, led by HarmAug-Guard (encoder, 0.860 against 0.788); FORTRESS (AUROC): 5 models higher, led by HarmAug-Guard (encoder, 0.893 against 0.825); XSB (AUROC): 2 models higher, led by HarmAug-Guard (encoder, 0.860 against 0.828).
