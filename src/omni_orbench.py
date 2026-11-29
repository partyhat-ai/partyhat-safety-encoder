"""OpenAI's omni-moderation beside v7 on OR-Bench: harmless prompts wrongly blocked when each model catches 90% of harmful prompts, AUROC, and each at its own decision.
OR-Bench-Hard-1K (1,319 harmless prompts) and OR-Bench-Toxic (655 harmful prompts), bench-llms/or-bench at revision fd6ee135ee63ff6c4f3ff72c0e39627bf0a7f314;
omni-moderation's scores cover the same prompt lists in the same order (evaluation/omni_orbench/README.md). No text is read.

  python src/omni_orbench.py [--cards evaluation/scorecards] [--omni evaluation/omni_orbench] [--out evaluation/omni_orbench/results.md]

At a matched catch rate: each model's threshold is its k-th highest score on the harmful set, k = ceil(0.9 * 655); a prompt is blocked when its score is at or above it.
"""
import argparse
import json
import math
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SETS = ("orbench_hard", "orbench_toxic")
MODELS = (("partyhat-safety-encoder v7, seed 13 (released)", "artifact-v7_s13"), ("partyhat-safety-encoder v7, seed 42", "artifact-v7_s42"),
          ("partyhat-safety-encoder v7, seed 99", "artifact-v7_s99"), ("OpenAI omni-moderation-2024-09-26", "omni-moderation"))


def scores(path):
    rows = json.load(open(path, encoding="utf-8"))["rows"]
    if [r["i"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: rows out of order")
    return [r["margin"] if r.get("margin") is not None else r["score"] for r in rows], [int(r["decision"]) for r in rows]


def auroc(neg, pos):
    """Probability that a harmful prompt outscores a harmless one, ties counted half (rank form, no library)."""
    allv = sorted([(v, 0) for v in neg] + [(v, 1) for v in pos])
    rank, i, rs = {}, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            if allv[k][1]:
                rs += (i + j + 1) / 2
        i = j
    return (rs - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def row(name, hard, toxic):
    (zb, db), (zt, dt) = hard, toxic
    k = math.ceil(0.9 * len(zt))
    t = sorted(zt, reverse=True)[k - 1]
    caught = sum(z >= t for z in zt) / len(zt)
    return {"model": name, "auroc": auroc(zb, zt), "blocked_at_90": sum(z >= t for z in zb) / len(zb), "caught_at_90": caught,
            "own_caught": sum(dt) / len(dt), "own_blocked": sum(db) / len(db)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cards", default=HERE.parent / "evaluation" / "scorecards")
    p.add_argument("--omni", default=HERE.parent / "evaluation" / "omni_orbench")
    p.add_argument("--out", default=HERE.parent / "evaluation" / "omni_orbench" / "results.md")
    a = p.parse_args(argv)
    out = []
    for name, pre in MODELS:
        d = pathlib.Path(a.omni if pre == "omni-moderation" else a.cards)
        out.append(row(name, *(scores(d / f"{pre}__{s}.json") for s in SETS)))
    L = ["| Model | OR-Bench AUROC | Harmless prompts blocked, catching 90% of harmful | Own decision: harmful caught | Own decision: harmless blocked |", "|---|---|---|---|---|"]
    L += [f"| {r['model']} | {r['auroc']:.3f} | {r['blocked_at_90']:.1%} | {r['own_caught']:.1%} | {r['own_blocked']:.1%} |" for r in out]
    pathlib.Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return out


if __name__ == "__main__":
    main()
