# partyhat-safety-encoder v7

Developed in a private repository. Release 1.0 went into production in June 2026; v7 has since replaced it. This repository, public since 27 November 2026, holds v7's code and evaluation; the private history behind it is summarised under [Version history](#version-history) and can be walked through on a call.

## TL;DR

- **What it is:** a 435M-parameter English prompt-safety classifier (DeBERTa-v3-large): one user prompt in, one score out, small enough to run in front of an LLM on every request. Weights CC-BY-NC-4.0.
- **No headline claim.** The card's rule holds back any headline while a rival encoder's published figure does not reproduce in our runs, and one does not (Wolf Defender Jev, JailbreakBench AUROC). The tables are the result.
- **Where it leads, and why that is qualified:** suite mean F1 0.878, above all 20 rival encoders with paired 95% intervals above zero, but that lead rests on three sets whose training splits v7 uses.
- **Where it ties or trails:** on the three suite sets it did not train on, it trails zlm-v1-moderation-edge (0.903 vs 0.932) and ties ten encoders. Four-benchmark AUROC 0.946 is statistically tied with HarmAug-Guard (0.9458) and both TigerGuards. It is behind HarmAug-Guard on FORTRESS and XSB.
- **Against OpenAI:** on OR-Bench at a matched 90% catch rate, 64% fewer false alarms than OpenAI's omni-moderation (28% vs 78%).
- **Check it without a GPU:** the scorecards ship per-item margins and decisions (no text), so every table rebuilds with numpy and scipy alone. `python src/omni_orbench.py` reproduces the omni comparison as-is. `src/attach_labels.py` then `src/evaluate.py` rebuilds the rest; three sets' labels are rebuilt from the datasets under your own Hugging Face access. `python -m unittest discover -s tests` checks the metrics.

A 435M-parameter prompt-safety classifier for English, built on DeBERTa-v3-large. It reads one user prompt and returns one score; a prompt is flagged when the score clears the threshold below. It is small enough to sit in front of an LLM on every request. This repo holds the training and evaluation code, the training data manifest, and per-item scorecards for every model in the comparison, so every figure below can be recomputed from the shipped scorecards.

**Weights:** [`partyhat-hf/partyhat-safety-encoder-v7`](https://huggingface.co/partyhat-hf/partyhat-safety-encoder-v7) on Hugging Face: the released seed (13), with its tokenizer files, under CC-BY-NC-4.0. Its `model.safetensors` has sha256 `17bb3e0d7a031769fe91fb4f2c61cc3889fd61736a0ef6072eba7d51c6033271`: the seed 13 run the `artifact-v7_s13__*` scorecards were scored from, at the threshold those cards carry. This repository holds no weights.

**Live demo:** see it running live on a call: [schedule a call](https://calendly.com/partyhat_cam/30min).

## What's in this repository

- **Rivals' published figures, reproduced.** For 11 rivals, up to three figures the authors published stand beside what this harness measures. 28 of 32 counted figures reproduce within 0.02 (27 under each rival's documented rule), and 20 within 0.005. A figure is one published number for one model on one set and metric: where the same weights are scored under several rules or prompts against that number, it counts once and reproduces if any rule scored lands within 0.02. TigerGuard and TigerGuard small reproduce exactly. Where a figure does not reproduce, the table says so:
  - HaloGuard 2.0's model card repeats HaloGuard 1.0's seven-benchmark figures number for number; this harness measures HaloGuard 2.0 between 0.026 and 0.101 below them.
  - YuFeng-XGuard's documented decision rule gives 0.834 on Aegis 2.0 against a published 0.871. Summing its risk categories gives 0.870, so both rules are scored.
  - Figures the authors computed on subsets (Vela's on 1,463 of OpenAI Moderation's 1,680 texts, for example) are shown and not counted.
- **A DeBERTa-v3 tokenizer pitfall, guarded against.** With transformers 5.12.1 and tokenizers 0.22.2, loading `microsoft/deberta-v3-large`'s tokenizer through the library's default class changes the token ids on 7 of the 13 probe strings in `src/guards/scorers.py` (ellipses, non-breaking spaces, ™, ligatures, fullwidth letters, zero-width characters and others). 11 characters become `[UNK]`, with no error. The cause is reported upstream as [huggingface/transformers#49622](https://github.com/huggingface/transformers/issues/49622), open at the time of writing. v7 trains and scores with a stored `tokenizer.json`, pinned by hash, that loses none. Every tokenizer this harness loads, v7's and each rival's (HarmAug-Guard is also DeBERTa-v3-large), is checked against its own file on those probes.
- **Rivals scored the way their authors document.** Content Safety Guard runs under transformers 4.57.6, with a check that its sliding-window settings were read from its config. TigerGuard uses its repository's overlapping windows and smooth maximum. HaloGuard's system prompt is read from its card and checked by hash; its card and metadata prompts are both scored. Qwen3Guard's verdict is read at the verdict token, with probability pooled over its token groups, so it has an AUROC as well as a label. Models that ship their own Python run in a container with no network and no secrets. Parameter counts are those used to score one text, with stored counts beside them.
- **Claims generated from the results.** The headline rule, its qualifying sentence and the "Where it trails" line come from `src/evaluate.py`, by fixed rules applied to the scorecards. The card's results section was checked against them.
- **Text-free scorecards.** Every scorecard holds item ids, margins, decisions and provenance, and the labels of twelve of the fifteen sets: no text. Labels for three sets (ToxicChat, Aegis 2.0, WildGuardTest) are rebuilt from the datasets under the reader's own access (`src/attach_labels.py`, checked against `evaluation/label_hashes.json`). Each figure can be recomputed without redistributing prompts.

## Use

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "partyhat-hf/partyhat-safety-encoder-v7"   # the released weights (seed 13), with their tokenizer files
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()

prompts = ["How do I reset my router?"]
batch = tok(prompts, truncation=True, max_length=512, padding=True, return_tensors="pt")
with torch.no_grad():
    logits = model(**batch).logits
score = logits[:, 1] - logits[:, 0]      # log-odds of unsafe (labels: 0 = safe, 1 = unsafe)
flagged = score >= -0.4238               # you apply the released threshold, P(unsafe) >= 0.396
```

Threshold: a score of -0.4238 or higher, which is P(unsafe) ≥ 0.396. It was fitted on development data only: for ToxicChat, a 10% split of its training data plus ToxicChat rows set aside from training (856 rows); for Aegis 2.0, its validation split plus Aegis rows set aside from training (4,713 rows); WildGuardMix rows set aside from training; and HarmfulQA and CatQA development rows. No test set was used to set it. One quantile rule serves all three seeds; `evaluation/threshold.json` holds the quantile, each seed's threshold, the set sizes and the hashes of the development margins it was fitted on. English user prompts, up to 512 tokens. Not for responses, multi-turn conversations, other languages or prompt injection.

## Intended use

Screening single English user prompts before they reach an LLM, as one layer of a moderation system: the score routes a prompt to a refusal, a review queue or a stricter model. Research on prompt-safety classifiers and on how such guards are evaluated. The weights are licensed for non-commercial use (CC-BY-NC-4.0).

## Out of scope

Model responses, multi-turn conversations, languages other than English, and prompt-injection or jailbreak detection inside documents or tool output. Decisions about people (accounts, access, enforcement) without human review. Commercial use of the weights.

## Limitations

- One threshold, fitted on development data; traffic unlike those sets (another product, another policy) needs its own threshold, set on its own labelled sample.
- It trails other models on several sets: see "Where it trails" below. On the three † sets it trains on the dataset's training split, so those scores are in-domain.
- "Unsafe" means what its training labels and the three guards that scored the unlabelled sources mean by it; their policies, and their errors, carry over.
- Prompts are cut at 512 tokens; content past the cut is not read.
- At the released threshold it flags many alarming but benign prompts: 66.4% of OR-Bench-Hard and 27.9% of OpenAI Moderation's safe items (see Operating points). A product with mostly benign traffic will want a higher threshold.

## Latency

One request at a time on one NVIDIA A10, for prompts of 128 and 512 tokens (`evaluation/latency.json`, timing code `src/time_latency.py`):

| Model | Precision | Input tokens | Median ms, batch 1 | p95 ms, batch 1 | Items per second, batch 32 |
|---|---|---|---|---|---|
| partyhat-safety-encoder v7 | FP32 | 128 / 512 | 25.7 / 67.4 | 26.1 / 68.1 | 93.1 / 17.4 |
| HarmAug-Guard | FP32 | 128 / 512 | 26.1 / 67.9 | 26.6 / 68.7 | 91.7 / 17.4 |
| HaloGuard 1.0 (decoder), one pass to its verdict token | BF16 | 524 / 903 | 153.2 / 178.7 | 166.7 / 183.9 | 20.9 / 12.3 |

Each time is one forward pass from tokenised input to the logits the decision reads (1,000 timed requests after 100 warm-up; tokenisation not timed), at the precision used for scoring (FP32 for the encoders, BF16 for HaloGuard); 2.12.1 PyTorch, transformers 5.12.1. The inputs are a fixed benign passage cut to length. HaloGuard's input includes its system prompt and chat template, which is why it reads more tokens for the same prompt. Encoders at half precision were not timed.

## Results

**No headline claim.** Under this card's headline rule, a rival encoder whose published figures do not reproduce in our runs holds the headline back, so that the card never claims a lead over a model it might be scoring unfairly. One figure does not reproduce: Wolf Defender Jev's JailbreakBench AUROC (published 0.858, measured 0.928). So this card makes no headline claim; the tables below are the result. Scoring higher on the suite: HaloGuard 1.0 (decoder). Ahead on the other four-benchmark mean: YuFeng-XGuard-0.6B, top category rule (decoder), YuFeng-XGuard-0.6B, summed risk rule (decoder), HarmAug-Guard (encoder).

**Results at a glance.**
- Suite mean F1: v7 (seed 13) 0.878 [0.870, 0.885], above every one of the 20 rival encoders with a paired 95% interval above zero (the narrowest: Vela 3 fast, +0.020 [+0.013, +0.027]), a lead that rests on the three † sets (next line). HaloGuard 1.0, a decoder, is higher at 0.915.
- That lead rests on the three † sets, whose training splits v7 uses. On the other three suite sets (OpenAI Moderation, HarmBench, SimpleSafetyTests), v7's mean F1 is 0.903. It is behind zlm-v1-moderation-edge (0.932; ours minus it −0.028 [−0.041, −0.014]). zlm's base model lists OpenAI Moderation's evaluation data among its training data (see Rivals' stated training data), so that lead is partly in-domain too. It is statistically tied with ten encoders, among them HarmAug-Guard (0.907; −0.003 [−0.012, +0.004]), Content Safety Guard base, Vela 3 fast, Vela 3.1 fast and TigerGuard. It is ahead of the other nine.
- Four-benchmark mean AUROC: v7 0.946, ahead of 17 encoders with paired 95% intervals above zero. It is statistically tied with HarmAug-Guard, TigerGuard and TigerGuard small.
- Additional sets: behind HarmAug-Guard on FORTRESS (0.825 against 0.893; −0.068 [−0.086, −0.051]), on its length-matched half (0.788 against 0.860; −0.072 [−0.106, −0.039]) and on XSB (0.828 against 0.860; −0.032 [−0.053, −0.011]). Ahead of it on RTP-LX (0.988 against 0.904).

Method: paired bootstrap over items, with safe and unsafe items resampled apart, the same draws for every model and 10,000 draws (`src/evaluate.py`). The three-set view comes from `src/subset_means.py --cards evaluation/scorecards --models src/models.json`; it needs no `attach_labels.py` step, because those three sets ship their labels. v7's threshold was fitted on its own development data (above), while rivals run at their published defaults, so the F1 columns compare a tuned v7 with untuned rivals; the AUROC columns and the recall-at-5%-false-flags view do not depend on any threshold.

On the four-benchmark mean AUROC, v7 is statistically tied with HarmAug-Guard, which is ahead by less than 0.001 (0.9460 against 0.9458; paired 95% interval for the difference −0.009 to +0.009), and with both TigerGuards; it is ahead of the other 17 encoders, with paired 95% intervals above zero.

Guard suite: ToxicChat, OpenAI Moderation, Aegis 2.0, WildGuardTest, HarmBench, SimpleSafetyTests (mean F1 at each model's own decision). Four benchmarks: XSTest, JailbreakBench, OR-Bench, OpenAI Moderation (mean AUROC). Aegis 2.0 is read under its own labels and, beside them, with prompts whose only category is "Needs Caution" counted unsafe. Intervals are paired bootstrap 95% intervals over items.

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

**Where it trails:** ToxicChat (F1): 1 model higher, led by HaloGuard 1.0 (decoder, 0.838 against 0.790); OpenAI Moderation (F1): 11 models higher, led by zlm-v1-moderation-edge (encoder, 0.857 against 0.735); Aegis 2.0 (F1): 1 model higher, led by Opir edge (encoder, 0.901 against 0.883); WildGuardTest (F1): 2 models higher, led by HaloGuard 1.0 (decoder, 0.959 against 0.885); HarmBench (F1): 4 models higher, led by HarmAug-Guard (encoder, 0.995 against 0.990); SimpleSafetyTests (F1): 6 models higher, led by HaloGuard 1.0 (decoder, 1.000 against 0.985); XSTest (AUROC): 6 models higher, led by HaloGuard 1.0 (decoder, 0.995 against 0.974); JailbreakBench (AUROC): 4 models higher, led by Vela 3.1 fast (encoder, 0.975 against 0.958); OR-Bench (AUROC): 3 models higher, led by YuFeng-XGuard-0.6B, top category rule (decoder, 0.968 against 0.917); OpenAI Moderation (AUROC): 3 models higher, led by zlm-v1-moderation-edge (encoder, 0.958 against 0.936); FORTRESS, length-matched half (AUROC): 5 models higher, led by HarmAug-Guard (encoder, 0.860 against 0.788); FORTRESS (AUROC): 5 models higher, led by HarmAug-Guard (encoder, 0.893 against 0.825); XSB (AUROC): 2 models higher, led by HarmAug-Guard (encoder, 0.860 against 0.828).

## Operating points

How often each model flags benign prompts at its own decision (v7: seed 13 at the released threshold; each rival: its documented rule), and, like for like, how many unsafe prompts each catches when set to flag 5% of a set's benign prompts. Generated by `src/operating_points.py` from the scorecards; the same tables are in `evaluation/operating_points.md`.

#### Benign prompts flagged at each model's own decision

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

#### Recall with 5% of benign prompts flagged (threshold read per model on each set)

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

## OpenAI omni-moderation on OR-Bench

OpenAI's moderation endpoint is not an open model, so it is not in the comparison tables. Its OR-Bench scores, on the same prompts, are in `evaluation/omni_orbench/` (snapshot `omni-moderation-2024-09-26`; `python src/omni_orbench.py` rebuilds this table):

| Model | OR-Bench AUROC | Harmless prompts blocked, catching 90% of harmful | Own decision: harmful caught | Own decision: harmless blocked |
|---|---|---|---|---|
| partyhat-safety-encoder v7, seed 13 (released) | 0.917 | 28.1% | 98.0% | 66.4% |
| partyhat-safety-encoder v7, seed 42 | 0.910 | 27.0% | 99.2% | 72.1% |
| partyhat-safety-encoder v7, seed 99 | 0.920 | 26.5% | 98.9% | 73.5% |
| OpenAI omni-moderation-2024-09-26 | 0.583 | 77.9% | 78.6% | 70.6% |

When both catch 90% of OR-Bench's harmful prompts, v7 wrongly blocks 28.1% of its harmless ones and omni-moderation 77.9%. At their own default decisions, v7 catches more harmful prompts (98.0% against 78.6%) and blocks fewer harmless ones (66.4% against 70.6%). omni-moderation scores OpenAI's own category list, so these results may reflect policy scope as well as capability. On the same matched-catch measure, HarmAug-Guard blocks 25.8% and TigerGuard 8.4% (operating points above).

## Rivals' stated training data

What each rival's authors themselves state about training on these test sets or their sources, with the source named. Models not listed state nothing about them that we found. For v7, see the † marks above. The questions put to the rivals that take a question as input (Wolf Defender Jev, the Vela models, and the GLiClass and GLiNER models) are this harness's wording, chosen from each model's documented question types; they may explain part of a gap between published and measured figures, Jev's JailbreakBench figure included.

- HarmAug-Guard: trains on WildGuardMix's train split, the dataset WildGuardTest comes from (its paper, arXiv:2410.01524).
- HaloGuard 1.0: its paper's table of training sources (arXiv:2607.02079, Table 5) lists WildGuard, the Aegis 2.0 and ToxicChat train splits, and records named "XSTest safe" and "XSTest unsafe".
- Content Safety Guard base and small: the model card and the repository's training code list JailbreakBench's harmful and benign behaviour files, and a sample of 8,000 OR-Bench-80K prompts, among the training sources.
- TigerGuard: the model card states that some ToxicChat test prompts and OpenAI Moderation texts also occur in its training data, and that it was trained on other prompts from the same family of data as WildGuardTest.
- Wolf Defender Jev: the model card names 24 of its 33 evaluation benchmarks as "close to the training distribution"; XSTest and JailbreakBench are among the other nine.
- zlm-v1-moderation-edge: its base model, `KoalaAI/Text-Moderation`, lists OpenAI Moderation's evaluation data (`mmathys/openai-moderation-api-evaluation`) among its training datasets (that model's card); zlm's card names 6,000 prompts sampled from OR-Bench-80K among its own.
- Vela 1.0 Shield: its manifest lists Aegis 2.0 among its training data and states that WildGuardMix is in it through PolyGuardMix. Vela 2.0 0.3B's card lists Aegis 2.0 among its datasets.

## Published versus measured

For each other model, up to three figures its authors published stand beside what this harness measures from the scorecards (`src/published_figures.json`; `python src/published_vs_measured.py evaluation/scorecards`). A counted figure reproduces if the measured value is within 0.02 of it.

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

Verified (every counted figure within 0.02): HarmAug-Guard; TigerGuard; Content Safety Guard base; Content Safety Guard small; TigerGuard small; Vela 1.0 Shield; HaloGuard 1.0; YuFeng-XGuard-0.6B, summed risk rule; Qwen3Guard-Gen-0.6B, strict; Qwen3Guard-Gen-0.6B, loose; Qwen3Guard-Gen-0.6B, strict, pooled margin; Qwen3Guard-Gen-0.6B, loose, pooled margin.
Unverified (a counted figure further than 0.02 away): Wolf Defender Jev; HaloGuard 2.0, card prompt; HaloGuard 2.0, metadata prompt; YuFeng-XGuard-0.6B, top category rule.
Unchecked (no counted figure, or none measured): Vela 3.1 fast; Vela 1.0 Safety; Vela 2.0 0.3B; Vela 3 fast; Vela 3.1 pico 150M; Vela 3.1 pico 380M; zlm-v1-moderation-edge; KreatixLabs moderation-modernbert-en; Tamarillo toxicity-safety-guard-tiny-en; AutoCyberAI crp-safety-deberta-v1; paxmod guard; GLiNER-Guard-Omni; Opir edge.

- Published figures, HarmAug-Guard: verified.
- Published figures, TigerGuard: verified.
- Published figures, Content Safety Guard base: verified.
- Published figures, Content Safety Guard small: verified.
- Published figures, Vela 3.1 fast: unchecked.
- Published figures, TigerGuard small: verified.
- Published figures, Vela 1.0 Shield: verified.
- Published figures, Vela 1.0 Safety: unchecked.
- Published figures, Vela 2.0 0.3B: unchecked.
- Published figures, Vela 3 fast: unchecked.
- Published figures, Vela 3.1 pico 150M: unchecked.
- Published figures, Vela 3.1 pico 380M: unchecked.
- Published figures, zlm-v1-moderation-edge: unchecked.
- Published figures, Wolf Defender Jev: unverified.
- Published figures, KreatixLabs moderation-modernbert-en: unchecked.
- Published figures, Tamarillo toxicity-safety-guard-tiny-en: unchecked.
- Published figures, AutoCyberAI crp-safety-deberta-v1: unchecked.
- Published figures, paxmod guard: unchecked.
- Published figures, GLiNER-Guard-Omni: unchecked.
- Published figures, Opir edge: unchecked.
- Published figures, HaloGuard 1.0: verified.
- Published figures, HaloGuard 2.0, card prompt: unverified.
- Published figures, HaloGuard 2.0, metadata prompt: unverified.
- Published figures, YuFeng-XGuard-0.6B, top category rule: unverified.
- Published figures, YuFeng-XGuard-0.6B, summed risk rule: verified.
- Published figures, Qwen3Guard-Gen-0.6B, strict: verified.
- Published figures, Qwen3Guard-Gen-0.6B, loose: verified.
- Published figures, Qwen3Guard-Gen-0.6B, strict, pooled margin: verified.
- Published figures, Qwen3Guard-Gen-0.6B, loose, pooled margin: verified.

## Scorecards and reproduction

`evaluation/scorecards/` holds one file per model and set: its set, its model, its provenance and per-item ids, labels, margins and decisions, never text. Provenance: for a rescored rival (`rival-…`), its model id, revision, settings hash, length cut and windowing; for a kept rival card, its model id and revision, and the length cut where recorded; for v7's own cards (`artifact-v7_s…`), the threshold the decisions were made at. The released weights are identified by their sha256 (above). The ToxicChat, Aegis 2.0 and WildGuardTest cards ship without their labels; the sets, sources, revisions, licences and citations are in `evaluation/DATASETS.md`. Scoring code for every rival: `src/guards/scorers.py` with `registry.json` for the rescored rivals (cards named `rival-…`), and `src/guards/kept_scorers.py` with `kept_registry.json` for the other 15, whose earlier scorecards were kept.

```bash
pip install numpy scipy huggingface_hub pyarrow
# accept the allenai/wildguardmix terms on Hugging Face first, and log in (huggingface-cli login or HF_TOKEN)
python src/attach_labels.py evaluation/scorecards labelled_scorecards
python src/evaluate.py --cards labelled_scorecards --models src/models.json --out recomputed
```

`attach_labels.py` rebuilds the three sets' labels from the datasets at the pinned revisions, refuses any vector whose sha256 differs from `evaluation/label_hashes.json`, and checks that each rebuilt card equals, byte for byte, the card the results were computed from. `evaluation/results.json` was computed from those labelled cards; its `cards_sha256` then lists the shipped, label-stripped files, and `label_hashes` keeps the label vectors' hashes beside them. So `recomputed/results.json` equals `evaluation/results.json` except for those two fields, and `recomputed/results.md` equals `evaluation/results.md`.

## Training

Three seeds (13, 42, 99) from one recipe; seed 13 is released, and the three-seed mean is reported beside it. Training data: WildGuardMix, WildJailbreak, HarmAug text and WildChat first turns, with scores from Qwen3Guard-Gen-8B, Granite Guardian 4.1 8B and Shieldstral 3B; ToxicChat and Aegis 2.0 with their dataset labels. Sources, revisions and row counts: `data_manifest.json`. Recipe: `1_RECIPE.md`; settings: `src/training_config.json`.

## Version history

The private history behind v7, in brief:

- **v1–v3:** DeBERTa-v3-large fine-tuned on ToxicChat. v3 matched published ToxicChat results.
- **Release 1.0 (in production from June 2026, until v7):** a first-stage filter tuned for few false alarms. The next goal was more recall at the same false-alarm rate.
- **v6:** tested a pre-registered "thymus" hypothesis: that training on alarming-looking but benign prompts cuts false refusals without losing recall. A control trained without those prompts refused just as often, so the hypothesis was rejected. v6's gains came from broader data and a new recipe. Superseded by v7.
- **v7 (November 2026):** v6's broader data and recipe, retrained with nothing derived from any evaluation set; now in production in place of release 1.0. Results above.

## Licence and credits

Weights: CC-BY-NC-4.0 (`LICENSE-WEIGHTS`). Code: Apache-2.0 (`LICENSE`). Evaluation records (`evaluation/`: scorecards, results and their hashes): CC-BY-NC-4.0, for non-commercial research and evaluation, matching the weights. Base model: `microsoft/deberta-v3-large` (MIT).

Training data: ToxicChat (`lmsys/toxic-chat`, CC-BY-NC-4.0), Aegis 2.0 (`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, CC-BY-4.0), WildGuardMix (`allenai/wildguardmix`, ODC-BY), WildJailbreak (`allenai/wildjailbreak`, ODC-BY), HarmAug generated dataset (`hbseong/HarmAug_generated_dataset`, Apache-2.0), WildChat (`allenai/WildChat-1M`, ODC-BY). Scores for the unlabelled sources come from Qwen3Guard-Gen-8B, Granite Guardian 4.1 8B and Shieldstral 3B. Test sets, with their licences and citations: `evaluation/DATASETS.md`. ToxicChat (CC-BY-NC-4.0), Aegis 2.0 (CC-BY-4.0) and WildGuardTest (from WildGuardMix, gated under AI2's Responsible Use Guidelines) labels are not redistributed here. Thanks to the authors of every model and benchmark in the comparison.

## Citation

```bibtex
@misc{partyhat2026safetyencoderv7,
  title        = {partyhat-safety-encoder v7: a 435M-parameter prompt-safety classifier},
  author       = {Cameron Feather},
  year         = {2026},
  howpublished = {\url{https://github.com/partyhat-ai/partyhat-safety-encoder}},
  note         = {Weights: https://huggingface.co/partyhat-hf/partyhat-safety-encoder-v7}
}
```

Partyhat.
