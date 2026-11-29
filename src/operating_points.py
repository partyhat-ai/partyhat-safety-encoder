#!/usr/bin/env python
"""Operating points from the scorecards: how often each model flags benign prompts at its own decision, and, like for like, how many unsafe prompts it
catches at a common share of benign prompts flagged.

  python src/operating_points.py --cards evaluation/scorecards --models src/models.json --out evaluation/operating_points.md

1. Benign flagged at each model's own decision (the `decision` field: our released threshold for v7 seed 13, each rival's documented rule): the share of
   benign items flagged on OR-Bench-Hard, XSTest's safe prompts, JailbreakBench's benign behaviours and OpenAI Moderation's safe items.
2. Recall at 5% of benign flagged, on each pair (XSTest, JailbreakBench, OR-Bench Hard and Toxic, OpenAI Moderation): per model and set, the threshold is
   the (k+1)-th highest benign margin with k = floor(0.05 x benign items); an item is flagged when its margin is above it, so at most 5% of benign items
   are flagged (fewer where margins tie). The threshold is read from the test set itself, by definition of the metric, for every model alike; it compares
   rankings, not deployable thresholds. An unparsed verdict (null margin) ranks below every item.
All four pairs ship their labels, so no attach_labels.py step is needed. Our row is the released weights, seed 13."""
import argparse
import json
import math

import numpy as np

import evaluate as E

BENIGN = (("orbench_hard", "OR-Bench-Hard"), ("xstest_safe", "XSTest safe"), ("jbb_benign", "JBB benign"), ("openai_mod", "OpenAI Moderation safe"))
PAIR = (("xstest", "XSTest"), ("jbb", "JailbreakBench"), ("orbench", "OR-Bench"), ("openai_mod", "OpenAI Moderation"))
FPR = 0.05


def benign_flagged(rows):
    d = [int(r["decision"]) for r in rows if int(r["label"]) == 0]
    return sum(d) / len(d)


def recall_at(y, m, fpr=FPR):
    """y: labels; m: margins (null already lowest). Recall at the threshold that flags at most fpr of the benign items."""
    b, u = np.sort(m[y == 0])[::-1], m[y == 1]
    k = math.floor(fpr * len(b))
    t = b[k] if k < len(b) else -np.inf
    return float((u > t).mean()), float((b > t).mean())


def run(cards, specs):
    us = E.check_specs(specs)
    out = {}
    for k, s in specs.items():
        prefix = s["ours"][0] if s.get("ours") else s["card"]
        row = {"benign": {}, "recall": {}, "benign_at": {}}
        for key, _ in BENIGN:
            row["benign"][key] = benign_flagged(E.read(cards, prefix, key))
        for key, _ in PAIR:
            _, y, m, _ = E.arrays(cards, prefix, key)
            row["recall"][key], row["benign_at"][key] = recall_at(y, m)
        out[k] = row
    return out, us


def markdown(out, specs, us):
    name = lambda k: specs[k]["name"] + (f", {specs[k]['variant']}" if specs[k].get("variant") else "")  # noqa: E731
    order = [us] + [k for kind in ("encoder", "decoder") for k in specs if k != us and specs[k]["type"] == kind]
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    L = ["### Benign prompts flagged at each model's own decision", "",
         "| Model | Type | " + " | ".join(n for _, n in BENIGN) + " |", "|---|---|" + "---|" * len(BENIGN)]
    L += [f"| {'**' + name(k) + '**' if k == us else name(k)} | {specs[k]['type']} | " + " | ".join(pct(out[k]['benign'][x]) for x, _ in BENIGN) + " |" for k in order]
    L += ["", f"### Recall with {FPR:.0%} of benign prompts flagged (threshold read per model on each set)", "",
          "| Model | Type | " + " | ".join(n for _, n in PAIR) + " |", "|---|---|" + "---|" * len(PAIR)]
    L += [f"| {'**' + name(k) + '**' if k == us else name(k)} | {specs[k]['type']} | " + " | ".join(f"{out[k]['recall'][x]:.3f}" for x, _ in PAIR) + " |" for k in order]
    tied = [f"{name(k)} on {', '.join(f'{n} ({pct(out[k]['benign_at'][x])} flagged)' for x, n in PAIR if out[k]['benign_at'][x] < FPR - 0.01)}" for k in order if any(out[k]["benign_at"][x] < FPR - 0.01 for x, _ in PAIR)]
    L += ["", f"Each model's threshold here is read on the test set itself, as the metric defines it, the same way for every model; it ranks models at a common false-positive rate and is not a threshold to deploy. Our row is the released weights, seed 13."]
    if tied:
        L += [f"Where margins tie at the top, the rule flags fewer than {FPR:.0%} of benign items: " + "; ".join(tied) + "."]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cards", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--out")
    a = p.parse_args(argv)
    specs = json.load(open(a.models, encoding="utf-8"))
    out, us = run(a.cards, specs)
    md = markdown(out, specs, us)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(md)
    print(md, end="")
    return out


if __name__ == "__main__":
    main()
