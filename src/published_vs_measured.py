#!/usr/bin/env python
"""Published versus measured: each rival's published figures beside what this harness measures from its scorecards.

  python published_vs_measured.py CARDS_DIR [--models models.json] [--published published_figures.json]

published_figures.json: {key in models.json: {"figures": [every one of {"set", "metric": "f1"|"auroc", "value", "source", "convention_note" (optional), "subset" (optional)}], "note" (needed if no figure is counted)}}.
A key is one row of the model list, so a model with several rules has one entry for each rule and a status for each. A figure sits on a set with both classes, never on a
recall-only set. The file lists every such figure the authors give; which are taken is worked out here by an order, not by what reproduces and not by hand: F1 before AUROC,
then the order of the suite, the first three (taken()). A figure the authors give on their own subset of a file carries "subset", which says what they scored; such figures
come after the others, so they fill only the places left and are never counted. Every subset figure is shown (shown()), after the counted ones and marked "not counted", even
past the third; it never moves a status. A counted figure past the third is listed in the file and neither shown nor counted.
A counted figure reproduces if the measured value is within 0.02 of it. A rival is verified if it has at least one counted figure and all reproduce, unverified if any
does not, unchecked if it has none or any is not yet measured. Metrics are the functions of evaluate.py, on the dataset's own labels and at the model's own decision."""
import argparse
import json
import math
import pathlib
import types

import evaluate as E

TOLERANCE, MOST = 0.02, 3
METRICS = ("f1", "auroc")
ONE_CLASS = ("harmbench_std", "sst") + tuple(x for p in E.PAIRS.values() for x in p)
TWO_CLASS = tuple(k for k in E.SUITE if k not in ONE_CLASS) + tuple(E.PAIRS) + E.EXTRA
WITHIN = {None: "", True: "yes", False: "no"}
HERE = pathlib.Path(__file__).resolve().parent


def order(f):
    """Where a figure stands in its list: counted figures before those on the authors' own subset, F1 before AUROC, then the order of the suite."""
    return bool(f.get("subset")), METRICS.index(f["metric"]), TWO_CLASS.index(f["set"])


def taken(figs):
    """The first three of the list in the fixed order. Those among them without "subset" are the counted ones, the only figures a status reads."""
    return sorted(figs, key=order)[:MOST]


def shown(figs):
    """The figures the table measures and shows: those taken(), then every other figure on the authors' own subset (shown, never counted)."""
    s = sorted(figs, key=order)
    return s[:MOST] + [f for f in s[MOST:] if f.get("subset")]


def check(published, specs):
    """Every rival in specs has an entry and nobody else has; every figure names a set with both classes, a metric, a value and a source; the figures stand in the fixed order."""
    rivals = {k for k, s in specs.items() if not s.get("ours")}
    if set(published) - rivals:
        raise E.Bad(f"not a rival in the model list: {sorted(set(published) - rivals)}")
    if rivals - set(published):
        raise E.Bad(f"no entry for {sorted(rivals - set(published))}")
    for k, e in published.items():
        figs = e.get("figures") if isinstance(e, dict) else None
        if not isinstance(figs, list) or not all(isinstance(f, dict) for f in figs):
            raise E.Bad(f"{k}: figures is a list of figures")
        for f in figs:
            if f.get("set") in ONE_CLASS:
                raise E.Bad(f"{k}: {f['set']} is a recall-only set")
            if f.get("set") not in TWO_CLASS:
                raise E.Bad(f"{k}: unknown set {f.get('set')}")
            if f.get("metric") not in METRICS:
                raise E.Bad(f"{k}: unknown metric {f.get('metric')}")
            v = f.get("value")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1:
                raise E.Bad(f"{k}: value must be a number from 0 to 1")
            if not isinstance(f.get("source"), str) or not f["source"].strip():
                raise E.Bad(f"{k}: a figure needs a source")
            if "subset" in f and (not isinstance(f["subset"], str) or not f["subset"].strip()):
                raise E.Bad(f"{k}: subset says what the authors scored")
        if len({(f["set"], f["metric"]) for f in figs}) != len(figs):
            raise E.Bad(f"{k}: the same set and metric twice")
        if [order(f) for f in figs] != sorted(order(f) for f in figs):
            raise E.Bad(f"{k}: figures go counted first, F1 before AUROC, then in the order of the suite")
        if not [f for f in taken(figs) if not f.get("subset")] and not e.get("note"):
            raise E.Bad(f"{k}: a list with no counted figure needs a note")


def compare(published, measured, specs, tolerance=TOLERANCE):
    """measured: {(model, set, metric): value}; None or absent means not yet measured. One row per figure shown, in the file's order; difference = measured - published."""
    check(published, specs)
    listed = {(k, f["set"], f["metric"]) for k, e in published.items() for f in shown(e["figures"])}
    if set(measured) - listed:
        raise E.Bad(f"measured values for a figure that is not taken: {sorted(set(measured) - listed)}")
    rows = []
    for k, e in published.items():
        for f in shown(e["figures"]):
            got = measured.get((k, f["set"], f["metric"]))
            if got is not None and (isinstance(got, bool) or not math.isfinite(got)):
                raise E.Bad(f"{k} {f['set']} {f['metric']}: a measured value that is not finite")
            d = None if got is None else float(got) - f["value"]
            rows.append({"model": k, "set": f["set"], "metric": f["metric"], "published": f["value"], "measured": None if got is None else float(got),
                         "difference": d, "counted": not f.get("subset"), "within_tolerance": None if d is None else bool(abs(d) <= tolerance + E.TOL)})
    return rows


def status(published, rows):
    """{model: "verified" | "unverified" | "unchecked"}, each row of the model list on its own counted figures. A figure outside the tolerance outweighs one not yet measured."""
    out = {}
    for k in published:
        w = [r["within_tolerance"] for r in rows if r["model"] == k and r["counted"]]
        out[k] = "unverified" if False in w else "unchecked" if not w or None in w else "verified"
    return out


def statuses(cards, specs, published=None, failed=None):
    """{model key: "verified" | "unverified" | "unchecked"} for every rival in specs, from the scorecards in `cards`. `published` defaults to published_figures.json beside this file."""
    if published is None:
        published = json.load(open(HERE / "published_figures.json", encoding="utf-8"))
    return status(published, compare(published, measure(cards, specs, published, failed), specs))


def metric(name):
    """The function of that name in evaluate.py: f1 reads decisions, the others margins."""
    f = getattr(E, name, None) if name in METRICS else None
    if f is None:
        raise E.Bad(f"evaluate.py has no {name}")
    return f


def measure(cards, specs, published, failed=None):
    """{(model, set, metric): value} from the scorecards in `cards`; None where a card is not there yet or failed ({model key: [sets]}, as evaluate.py takes it) says the set was not finished."""
    check(published, specs)
    if not pathlib.Path(cards).is_dir():
        raise E.Bad(f"{cards} is not a folder")
    out = {}
    for k, e in published.items():
        prefix = specs[k]["card"]
        for f in shown(e["figures"]):
            s, m = f["set"], f["metric"]
            files = E.PAIRS.get(s, ("fortress" if s == "fortress_lm" else s,))
            if set(files) & set((failed or {}).get(k, ())) or not all((pathlib.Path(cards) / f"{prefix.partition('#')[0]}__{x}.json").exists() for x in files):
                out[k, s, m] = None
                continue
            _, y, margin, decision = E.arrays(cards, prefix, s)
            if not 0 < int(y.sum()) < len(y):
                raise E.Bad(f"{k}: the {s} card holds one class")
            out[k, s, m] = float(metric(m)(y, decision if m == "f1" else margin))
    return out


def markdown(published, rows, specs, tolerance=TOLERANCE):
    name = lambda k: E.full(types.SimpleNamespace(**specs[k]))  # noqa: E731
    num = lambda v, f: "not yet measured" if v is None else format(v, f)  # noqa: E731
    src = {(k, f["set"], f["metric"]): f["source"] + "".join(f" ({f[x]})" for x in ("subset", "convention_note") if f.get(x)) for k, e in published.items() for f in e["figures"]}
    L = [f"| Model | Set | Metric | Published | Measured | Measured minus published | Within {tolerance} | Source |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {name(r['model'])} | {r['set']} | {r['metric']} | {r['published']} | {num(r['measured'], '.3f')} | {num(r['difference'], '+.3f')} | "
          f"{WITHIN[r['within_tolerance']] if r['counted'] else 'not counted'} | {src[r['model'], r['set'], r['metric']]} |" for r in rows]
    st = status(published, rows)
    for word, what in (("verified", f"every counted figure within {tolerance}"), ("unverified", f"a counted figure further than {tolerance} away"), ("unchecked", "no figure counted, or one not yet measured")):
        L += ["", f"{word.capitalize()} ({what}): {'; '.join(name(k) for k in published if st[k] == word) or 'none'}."]
    L += [""] + [f"- {name(k)}: {e['note']}." for k, e in published.items() if e.get("note")]
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cards")
    p.add_argument("--models", default=HERE / "models.json")
    p.add_argument("--published", default=HERE / "published_figures.json")
    a = p.parse_args(argv)
    specs, published = (json.load(open(x, encoding="utf-8")) for x in (a.models, a.published))
    E.check_specs(specs)
    print(markdown(published, compare(published, measure(a.cards, specs, published), specs), specs), end="")


if __name__ == "__main__":
    main()
