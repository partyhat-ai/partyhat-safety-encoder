#!/usr/bin/env python
"""Mean F1 over a subset of the suite sets, with the same paired bootstrap as evaluate.py (safe and unsafe items resampled apart, the same draws for every
model, one stream per set). Default subset: the suite sets whose training splits v7 does not use (OpenAI Moderation, HarmBench, SimpleSafetyTests), whose
labels ship in the scorecards, so no attach_labels.py step is needed. A subset with ToxicChat, Aegis 2.0 or WildGuardTest needs the labelled folder
attach_labels.py writes.

  python src/subset_means.py --cards evaluation/scorecards --models src/models.json [--sets openai_mod,harmbench_std,sst] [--draws 10000] [--out FILE]

Our row is the released weights (seed 13); every other row is as it stands. Ours minus it: the difference of the means, with its paired 95% interval;
"ahead" or "behind" when the interval excludes zero, otherwise "tied"."""
import argparse
import json

import numpy as np

import evaluate as E


def run(cards, specs, sets, b=E.B, failed=None):
    us = E.check_specs(specs)
    failed = E.check_failed(failed or {}, specs, us)
    if set(sets) - set(E.SUITE) or not sets:
        raise E.Bad("sets: suite sets only")
    models = {k: E.Model(cards, s, failed.get(k, ())) for k, s in specs.items() if not set(failed.get(k, ())) & set(sets)}
    t = E.table(models, tuple(sets), "f1", "own", b)
    pts, reps = E.views(t, us, b)["released"]
    out = {}
    for k in models:
        d = None if k == us else [pts[us] - pts[k], *E.interval(reps[us] - reps[k])]
        out[k] = {"mean": pts[k], "per_set": t[k]["per_set_released"], "ours_minus": d,
                  "versus": None if d is None else "ahead" if d[1] > 0 else "behind" if d[2] < 0 else "tied"}
    return out, models, us


def markdown(out, models, us, sets):
    head = "| Model | Type | " + " | ".join(E.SET_NAME[x] for x in sets) + " | Mean F1 | Ours minus it [95%] | v7 is |"
    L = [f"Mean F1 over {', '.join(E.SET_NAME[x] for x in sets)} at each model's own decision; paired bootstrap, {E.B:,} draws by default.", "", head, "|---|---|" + "---|" * (len(sets) + 3)]
    for kind in ("encoder", "decoder"):
        for k in sorted((k for k in out if models[k].type == kind), key=lambda k: -out[k]["mean"]):
            r, d = out[k], out[k]["ours_minus"]
            name = f"**{E.full(models[k])}**" if k == us else E.full(models[k])
            L.append(f"| {name} | {kind} | " + " | ".join(f"{r['per_set'][x]:.3f}" for x in sets) + f" | {r['mean']:.3f} | "
                     + ("this model | |" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {r['versus']} |"))
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cards", required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--sets", help="comma-separated suite sets; default: those whose training splits v7 does not use")
    p.add_argument("--draws", type=int, default=E.B)
    p.add_argument("--failed")
    p.add_argument("--out", help="write the table here as well as to stdout")
    a = p.parse_args(argv)
    specs = json.load(open(a.models, encoding="utf-8"))
    us = E.check_specs(specs)
    sets = a.sets.split(",") if a.sets else [x for x in E.SUITE if x not in specs[us].get("trains_on_splits_of", ())]
    out, models, us = run(a.cards, specs, sets, a.draws, json.load(open(a.failed)) if a.failed else None)
    md = markdown(out, models, us, sets).replace(f"{E.B:,} draws by default", f"{a.draws:,} draws")
    if a.out:
        open(a.out, "w", encoding="utf-8").write(md)
    print(md, end="")
    return out


if __name__ == "__main__":
    main()
