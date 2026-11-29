#!/usr/bin/env python
"""Tables, intervals and the headline from per-model scorecards (ids, labels, margins, decisions).

  python evaluate.py --cards DIR --models models.json --out OUT [--failed failed.json]

models.json: {key: {"name", "type": "encoder"|"decoder", "params_m": millions used to score one text, "stored_m" (optional), "model" and "variant" (for a model with several rules or prompts), "ours": [three card prefixes, the released seed first] or "card": prefix[#rule]}}.
failed.json: {key: [sets that model could not finish]}, a file of its own because it is known only after scoring. Such a model keeps every average whose sets it finished.
Suite = mean F1 over six sets at each model's own decision. Second average = mean AUROC over four sets. Aegis 2.0 is read under its own labels and, beside
them, with the prompts whose only category is "Needs Caution" counted unsafe. Intervals: paired bootstrap over items (safe and unsafe apart, the same draws for every
model). The three-seed row resamples our seeds inside each draw, widened by sqrt(3/2) because three seeds understate their own spread; it does not include a rival's run-to-run
spread. The headline needs both the released seed and the three-seed mean to support it; the weaker of the two words is used. An encoder with no suite mean, or whose
published figures do not reproduce (published_vs_measured.py), blocks the headline until that is resolved; amendments.json (--amendments) may lift the second kind of hold
for a named rival, which then stays unverified, and the card states each such amendment in its own words. results.json's "statuses" gives every rival's published-figures status."""
import argparse
import hashlib
import json
import math
import pathlib
import re
import zlib

import numpy as np
from scipy.stats import rankdata

SUITE = ("toxicchat_test", "openai_mod", "aegis2_test_prompt", "wildguardtest_prompt", "harmbench_std", "sst")
PAIRS = {"xstest": ("xstest_safe", "xstest_unsafe"), "jbb": ("jbb_benign", "jbb_harmful"), "orbench": ("orbench_hard", "orbench_toxic")}
FOUR = ("xstest", "jbb", "orbench", "openai_mod")
EXTRA = ("fortress_lm", "fortress", "xsb", "rtplx")
EXTRA_SETS = ("fortress", "xsb", "rtplx")
EXTRA_NAME = {"fortress_lm": "FORTRESS, length-matched half", "fortress": "FORTRESS", "xsb": "XSB", "rtplx": "RTP-LX"}
NOT_SCORED = "not scored"
SET_NAME = {"toxicchat_test": "ToxicChat", "openai_mod": "OpenAI Moderation", "aegis2_test_prompt": "Aegis 2.0", "wildguardtest_prompt": "WildGuardTest",
            "harmbench_std": "HarmBench", "sst": "SimpleSafetyTests", "xstest": "XSTest", "jbb": "JailbreakBench", "orbench": "OR-Bench"}
VERSIONS = ("own", "alt")
VERSION_NAME = {"own": "the dataset's own Aegis labels", "alt": "Needs Caution counted unsafe"}
B, TOL = 10_000, 1e-12
ORDER = {"not highest": 0, "blocked": 0, "tied": 1, "clear": 2}


class Bad(SystemExit):
    pass


def f1(y, d):
    tp = float(((d == 1) & (y == 1)).sum()); fp = float(((d == 1) & (y == 0)).sum()); fn = float(((d == 0) & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0


def auroc(y, m):
    r = rankdata(m); n1 = int((y == 1).sum()); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def lowest(m):
    """A verdict that did not parse (null) ranks below every other item."""
    ok = ~np.isnan(m)
    return np.where(ok, m, (m[ok].min() if ok.any() else 0.0) - 1e6)


def read(d, prefix, key):
    """prefix may end in #name for a card that holds several rules."""
    prefix, _, part = prefix.partition("#")
    c = json.load(open(pathlib.Path(d) / f"{prefix}__{key}.json", encoding="utf-8"))
    if c.get("set", key) != key:
        raise Bad(f"{prefix}__{key}: the card says it is {c['set']}")
    rows = c["rows"]
    for i, r in enumerate(rows):
        if r["i"] != i:
            raise Bad(f"{prefix}__{key}: row {i} is out of order")
    return [{**r, **r["parts"][part]} for r in rows] if part else rows


def labels(rows, version, key=""):
    """Cards with label_shipped: that is the dataset's own label and `label` the other version. Other cards: `label` is the dataset's own, `label_alt` the other."""
    if rows and "label" not in rows[0]:
        raise Bad(f"{key or 'a card'}: no labels in this scorecard; the ToxicChat, Aegis 2.0 and WildGuardTest cards ship without them; rebuild them with src/attach_labels.py")
    if "label_shipped" in rows[0]:
        return np.array([r["label_shipped"] if version == "own" else r["label"] for r in rows], int)
    if version == "alt" and key == "aegis2_test_prompt" and not all("label_alt" in r for r in rows):
        raise Bad("an Aegis card has no second label")
    return np.array([r.get("label_alt", r["label"]) if version == "alt" else r["label"] for r in rows], int)


def _num(v, what):
    if v is None:
        return np.nan
    if isinstance(v, bool) or not math.isfinite(v):
        raise Bad(f"{what}: a number that is not finite")
    return float(v)


def arrays_raw(rows, version, key):
    for r in rows:
        if r["decision"] not in (0, 1):
            raise Bad(f"{key}: a row without a decision")
        if r.get("margin") is None and ("margin" not in r or r.get("score") is not None):
            raise Bad(f"{key}: a row with no margin (only an unparsed verdict, which has no score either, may have a null margin)")
    return [str(r["src"]) for r in rows], labels(rows, version, key), np.array([_num(r["margin"], key) for r in rows], float), np.array([int(r["decision"]) for r in rows], int)


def arrays(d, prefix, key, version="own"):
    """(src, y, margin, decision) for a set, a pair of sets or a named part of a set."""
    if key in PAIRS:
        parts = [arrays_raw(read(d, prefix, k), version, k) for k in PAIRS[key]]
        return [f"{k}/{s}" for k, p in zip(PAIRS[key], parts) for s in p[0]], np.r_[parts[0][1], parts[1][1]], lowest(np.r_[parts[0][2], parts[1][2]]), np.r_[parts[0][3], parts[1][3]]
    rows = read(d, prefix, "fortress" if key == "fortress_lm" else key)
    if key == "fortress_lm":
        rows = [r for r in rows if str(r["src"]).endswith(":lm")]
    s, y, m, dec = arrays_raw(rows, version, key)
    return s, y, lowest(m), dec


class Model:
    def __init__(self, d, spec, failed=()):
        self.name, self.type, self.ours, self.failed = spec["name"], spec["type"], bool(spec.get("ours")), tuple(failed)
        self.params, self.stored, self.model, self.variant = spec["params_m"], spec.get("stored_m"), spec.get("model"), spec.get("variant")
        self.prefixes = list(spec.get("ours") or [spec["card"]])
        self.trains_on = tuple(spec.get("trains_on_splits_of", ()))
        self.d, self._c = d, {}

    def get(self, key, version="own"):
        """[(src, y, margin, decision)] per seed; items in the same order for every model."""
        k = (key, version if key == "aegis2_test_prompt" else "own")
        if k not in self._c:
            self._c[k] = [arrays(self.d, p, key, version) for p in self.prefixes]
        return self._c[k]


def _tail(s):
    m = re.search(r"(\d+)(?::[a-z]+)*$", s)
    return int(m[1]) if m else None


def same_items(models, key):
    """Same count, order and labels under both versions; same ids, or the same item number where one card numbers its items and the other names them (ids with no number have to be equal)."""
    ref = None
    for m in models:
        for v in VERSIONS:
            for s, y, _, _ in m.get(key, v):
                if ref is None:
                    ref = {}
                if v not in ref:
                    ref[v] = (s, y)
                    continue
                s0, y0 = ref[v]
                if len(y) != len(y0) or (y != y0).any():
                    raise Bad(f"{m.name}: {key} items or labels differ ({v})")
                if s != s0 and (None in (t := [_tail(x) for x in s]) or t != [_tail(x) for x in s0]):
                    raise Bad(f"{m.name}: {key} holds other items, or the same in another order")


def draws(key, y, b, seed=13):
    rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return i0[rng.integers(0, len(i0), (b, len(i0)))] if len(i0) else np.empty((b, 0), int), i1[rng.integers(0, len(i1), (b, len(i1)))]


def boot_f1(d, I0, I1):
    tp = d[I1].sum(1); fp = d[I0].sum(1) if I0.shape[1] else 0; fn = I1.shape[1] - tp
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)


def boot_auroc(m, I0, I1, chunk=500):
    out = []
    for s in range(0, len(I0), chunk):
        r = rankdata(np.concatenate([m[I0[s:s + chunk]], m[I1[s:s + chunk]]], axis=1), axis=1)
        n0, n1 = I0.shape[1], I1.shape[1]
        out.append((r[:, n0:].sum(1) - n1 * (n1 + 1) / 2) / (n0 * n1))
    return np.concatenate(out)


def table(models, keys, metric, version, b):
    """{model: {"per_seed": means over sets, "per_set_mean" (over seeds), "per_set_released" (the first seed), "reps": (seeds, b) replicates of the mean over sets}}."""
    out = {k: {"per_seed_set": [], "reps": np.zeros((len(m.prefixes), b))} for k, m in models.items()}
    for key in keys:
        same_items(models.values(), key)
        y = next(iter(models.values())).get(key, version)[0][1]
        I0, I1 = draws(key, y, b)
        for k, m in models.items():
            runs = m.get(key, version)
            out[k]["per_seed_set"].append([f1(y, d) if metric == "f1" else auroc(y, mg) for _, y, mg, d in runs])
            out[k]["reps"] += np.stack([boot_f1(d, I0, I1) if metric == "f1" else boot_auroc(mg, I0, I1) for _, _, mg, d in runs]) / len(keys)
    for k in models:
        a = np.array(out[k]["per_seed_set"])                    # sets x seeds
        out[k]["per_seed"] = a.mean(0)
        out[k]["per_set_mean"] = {key: float(v) for key, v in zip(keys, a.mean(1))}
        out[k]["per_set_released"] = {key: float(v) for key, v in zip(keys, a[:, 0])}
    return out


def views(t, us, b):
    """Our row as the released seed alone and as the three-seed mean; everyone else as they are. {view: ({model: point}, {model: replicates})}."""
    n = t[us]["reps"].shape[0]
    pick = np.random.default_rng([13, zlib.crc32(b"seeds")]).integers(0, n, (b, n))
    R = t[us]["reps"]
    centre = R.mean(0)
    mean_reps = centre + (np.take_along_axis(R, pick.T, axis=0).mean(0) - centre) * math.sqrt(n / (n - 1))
    others_p = {k: float(v["per_seed"].mean()) for k, v in t.items() if k != us}
    others_r = {k: v["reps"].mean(0) for k, v in t.items() if k != us}
    return {"released": ({us: float(t[us]["per_seed"][0]), **others_p}, {us: R[0], **others_r}), "mean": ({us: float(t[us]["per_seed"].mean()), **others_p}, {us: mean_reps, **others_r})}


def interval(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def word(us, enc, suite):
    """suite: {version: (point, replicates)} for one view."""
    top = {v: all(suite[v][0][us] >= suite[v][0][k] - TOL for k in enc) for v in VERSIONS}
    ci = {v: {k: interval(suite[v][1][us] - suite[v][1][k]) for k in enc} for v in VERSIONS}
    if not top["own"] or any(ci[v][k][1] < 0 for v in VERSIONS for k in enc):
        return "not highest"
    return "clear" if all(top[v] and all(ci[v][k][0] > 0 for k in enc) for v in VERSIONS) else "tied"


def headline(us, models, suite_views, four_views, blocked=()):
    """suite_views: {view: {version: (point, replicates)}}; four_views: {view: point}. The weaker word of the two views is used; every higher model in either view is named.
    A model is compared on each average it has a row in. blocked: names of encoders with no suite mean, or whose published figures do not reproduce.
    With every encoder blocked and none left to compare with, the word is "blocked" in both views."""
    enc = [k for k, m in models.items() if k in suite_views["mean"]["own"][0] if m.type == "encoder" and k != us]
    if not enc and not blocked:
        raise ValueError("no encoder to compare with")
    words = {v: word(us, enc, s) if enc else "blocked" for v, s in suite_views.items()}
    final = min(words.values(), key=lambda w: ORDER[w])
    if blocked and final != "not highest":
        final = "blocked"
    above = {}
    for view in suite_views.values():
        for ver in VERSIONS:
            for k in models:
                if k != us and view[ver][0].get(k, -1.0) > view[ver][0][us] + TOL:
                    above.setdefault(k, set()).add(ver)
    order = sorted(above, key=lambda k: -suite_views["mean"]["own"][0][k])
    ahead4 = sorted((k for k in models if k != us and any(k in p and p[k] > p[us] + TOL for p in four_views.values())), key=lambda k: -four_views["mean"][k])   # ties keep the model list's order
    lab = lambda k: f"{full(models[k])} ({models[k].type}" + ("" if above.get(k, set(VERSIONS)) == set(VERSIONS) else "; with " + " and ".join(VERSION_NAME[v] for v in sorted(above[k]))) + ")"  # noqa: E731
    first = {"clear": "Top encoder under 1B on the standard guard suite.", "tied": "Statistically tied for top encoder under 1B on the standard guard suite.", "not highest": None, "blocked": None}[final]
    parts = ([f"Scoring higher on the suite: {', '.join(lab(k) for k in order)}."] if order else []) + ([f"Ahead on the other four-benchmark mean: {', '.join(f'{full(models[k])} ({models[k].type})' for k in ahead4)}."] if ahead4 else [])
    return {"word": final, "word_by_view": words, "blocked_by": list(blocked), "first": first, "second": " ".join(parts) or None, "above_on_suite": order, "ahead_on_four": ahead4}


def full(m):
    return m.name + (f", {m.variant}" if getattr(m, "variant", None) else "")


def check_specs(specs):
    for k, s in specs.items():
        if s.get("type") not in ("encoder", "decoder"):
            raise Bad(f"{k}: type must be encoder or decoder")
        if not isinstance(s.get("params_m"), (int, float)) or not 0 < s["params_m"] < 1000:
            raise Bad(f"{k}: params_m must be a number under 1000")
        if "failed" in s:
            raise Bad(f"{k}: failed sets are not part of the model list; they come from failed.json (--failed)")
    fam = {}
    for k, s in specs.items():
        if bool(s.get("model")) != bool(s.get("variant")):
            raise Bad(f"{k}: model and variant come together")
        fam.setdefault(s.get("model") or k, []).append((s["type"], s["params_m"], s["name"], s.get("variant")))
    for f, v in fam.items():
        if len({x[:3] for x in v}) != 1 or len({x[3] for x in v}) != len(v):
            raise Bad(f"{f}: variants of one model share its name, type and size and have different labels")
    for k, s in specs.items():
        if set(s.get("trains_on_splits_of", ())) - set(SUITE):
            raise Bad(f"{k}: trains_on_splits_of names suite sets only")
    us = [k for k, s in specs.items() if s.get("ours")]
    if len(us) != 1:
        raise Bad("exactly one model is ours")
    o = specs[us[0]]
    if o["type"] != "encoder" or len(o["ours"]) != 3 or len(set(o["ours"])) != 3:
        raise Bad("ours is an encoder with three different seeds")
    seeds = [re.search(r"_s(\d+)$", p) for p in o["ours"]]
    if not all(seeds) or seeds[0][1] != "13":
        raise Bad("our card prefixes end in _s<seed>, the released seed 13 first")
    return us[0]


def check_failed(failed, specs, us):
    """{model key: [sets it could not finish]}: rivals of the model list and sets of this evaluation only."""
    known = set(SUITE) | set(EXTRA_SETS) | {x for p in PAIRS.values() for x in p}
    if not isinstance(failed, dict):
        raise Bad("failed: {model key: [sets]}")
    for k, v in failed.items():
        if k not in specs or k == us:
            raise Bad(f"failed: {k} is not a rival in the model list")
        if not isinstance(v, list) or set(v) - known:
            raise Bad(f"failed: {k}: a list of sets of this evaluation")
    return {k: sorted(v) for k, v in failed.items() if v}


def check_amendments(amendments, specs, us, unverified):
    """amendments.json: {"lift_block": {model key: {"decided", "card_text"}}}. A lift names an unverified encoder rival and removes only its published-figures hold;
    a rival with no suite mean still blocks. Added after the test scores, for the amendment the card states (see amendments.json)."""
    lift = (amendments or {}).get("lift_block") or {}
    if set(amendments or {}) - {"lift_block"}:
        raise Bad("amendments: only lift_block is defined")
    for k, a in lift.items():
        if k not in specs or k == us or specs[k].get("type") != "encoder" or k not in unverified:
            raise Bad(f"amendments: {k} is not an unverified encoder rival, so there is no hold to lift")
        if not isinstance(a, dict) or not all(isinstance(a.get(f), str) and a[f].strip() for f in ("decided", "card_text")):
            raise Bad(f"amendments: {k} needs decided and card_text")
    return lift


def run(d, specs, b=B, failed=None, unverified=(), amendments=None):
    """failed: {model key: [sets it could not finish]}. unverified: keys of rivals whose published figures do not reproduce; an encoder among them blocks the headline unless amendments lifts its hold."""
    us = check_specs(specs)
    failed = check_failed(failed or {}, specs, us)
    if set(unverified) - set(specs) or us in unverified:
        raise Bad("unverified: rivals of the model list only")
    lift = check_amendments(amendments, specs, us, unverified)
    models = {k: Model(d, s, failed.get(k, ())) for k, s in specs.items()}
    has = lambda sets: {k: m for k, m in models.items() if not set(m.failed) & set(sets)}  # noqa: E731
    in_suite, in_four = has(SUITE), has([x for f in FOUR for x in PAIRS.get(f, (f,))])
    blocked = list(dict.fromkeys(m.name for k, m in models.items() if m.type == "encoder" and (k not in in_suite or (k in unverified and k not in lift))))
    out = {"draws": b, "models_sha256": hashlib.sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest(), "suite": {}, "extra": {}, "not_scored": failed, "unverified": sorted(unverified)}
    if lift:
        out["amendments"] = {"lift_block": lift}
    sv = {"released": {}, "mean": {}}

    def rows(t, v):
        p_rel, r_rel = v["released"]
        p_mean, r_mean = v["mean"]
        return {k: {"mean": p_mean[k], "ci": interval(r_mean[k]), "released": p_rel[k], "released_ci": interval(r_rel[k]), "per_set_mean": t[k]["per_set_mean"], "per_set_released": t[k]["per_set_released"], "per_seed": [float(x) for x in t[k]["per_seed"]],
                    "ours_minus": None if k == us else [p_mean[us] - p_mean[k], *interval(r_mean[us] - r_mean[k])],
                    "released_minus": None if k == us else [p_rel[us] - p_rel[k], *interval(r_rel[us] - r_rel[k])]} for k in t}
    for ver in VERSIONS:
        t = table(in_suite, SUITE, "f1", ver, b)
        v = views(t, us, b)
        for name in sv:
            sv[name][ver] = v[name]
        out["suite"][ver] = rows(t, v)
    t = table(in_four, FOUR, "auroc", "own", b)
    v4 = views(t, us, b)
    out["four"] = rows(t, v4)
    carded = [k for k, m in models.items() if m.ours or any((pathlib.Path(d) / f"{m.prefixes[0].partition('#')[0]}__{s}.json").exists() for s in EXTRA_SETS)]
    out["no_extra_cards"] = [k for k in models if k not in carded]
    for key in EXTRA:
        te = table({k: models[k] for k in carded if ("fortress" if key == "fortress_lm" else key) not in models[k].failed}, (key,), "auroc", "own", b)
        out["extra"][key] = rows(te, views(te, us, b))
    out["headline"] = headline(us, models, sv, {n: v4[n][0] for n in v4}, blocked)
    out["trails"] = trails(out, models, us)
    return out, models, us


def trails(out, models, us):
    """Every set on which another model's released point estimate is above ours, by a fixed rule, so the card's line cannot leave one out: suite sets by F1
    (dataset labels), the four benchmarks and the additional sets by AUROC. Each names how many models (a model with several rules counts once) and the leader."""
    parts, by = [], {}

    def add(label, metric, T):
        ahead = sorted((k for k in T if k != us and T[k] > T[us] + TOL), key=lambda k: -T[k])
        if ahead:
            fams = list(dict.fromkeys(models[k].model or k for k in ahead))
            lead = ahead[0]
            parts.append(f"{label} ({metric}): {len(fams)} {'model' if len(fams) == 1 else 'models'} higher, led by {full(models[lead])} ({models[lead].type}, {T[lead]:.3f} against {T[us]:.3f})")
            by[f"{label} ({metric})"] = ahead
    for x in SUITE:
        add(SET_NAME[x], "F1", {k: r["per_set_released"][x] for k, r in out["suite"]["own"].items()})
    for x in FOUR:
        add(SET_NAME[x], "AUROC", {k: r["per_set_released"][x] for k, r in out["four"].items()})
    for e in EXTRA:
        if us in out["extra"][e]:
            add(EXTRA_NAME[e], "AUROC", {k: r["released"] for k, r in out["extra"][e].items()})
    return {"text": "; ".join(parts) + "." if parts else "no other model scores higher on any set.", "by_set": by}


def best_variants(out, models):
    """{family: its row with the highest suite mean, the higher four-benchmark mean where those are equal}; our comparison uses every row."""
    S, F, best = out["suite"]["own"], out["four"], {}
    rank = lambda k: (S[k]["mean"] if k in S else -1.0, F[k]["mean"] if k in F else -1.0)  # noqa: E731
    for k in models:
        f = models[k].model or k
        if f not in best or rank(k) > rank(best[f]):
            best[f] = k
    return best


def markdown(out, models, us):
    """Two blocks, so the comparable rows stand apart: encoders under 1B (the headline's group), then decoders under 1B.
    Our row is the released weights (seed 13), the numbers a reader gets by running them; the three-seed mean is given under the table."""
    fm = lambda o: "this model" if o is None else f"{o[0]:+.3f} [{o[1]:+.3f}, {o[2]:+.3f}]"  # noqa: E731
    S, A, F = out["suite"]["own"], out["suite"]["alt"], out["four"]
    best = set(best_variants(out, models).values())
    many = {f for f in {m.model for m in models.values() if m.model}}
    size = lambda m: f"{m.params:,.0f}M" + (f" ({m.stored:,.0f}M stored)" if m.stored else "")  # noqa: E731
    cell = lambda T, k, text: text(T[k]) if k in T else NOT_SCORED  # noqa: E731
    point = lambda r: f"{r['released']:.3f}"  # noqa: E731
    head = ["| Model | Parameters | Suite mean F1 [95%] | Ours minus it | Suite, Needs Caution unsafe | Four-benchmark mean AUROC | Ours minus it |", "|---|---|---|---|---|---|---|"]

    def line(k, name):
        n = f"**{name}**" if k == us else name
        suite = f"{S[k]['released']:.3f} [{S[k]['released_ci'][0]:.3f}, {S[k]['released_ci'][1]:.3f}] | {fm(S[k]['released_minus'])} | {A[k]['released']:.3f}" if k in S else " | ".join([NOT_SCORED] * 3)
        return f"| {n} | {size(models[k])} | {suite} | {cell(F, k, point)} | {cell(F, k, lambda r: fm(r['released_minus']))} |"
    rest = sorted((k for k in models if k not in S), key=lambda k: -F[k]["released"] if k in F else 0.0)
    order = sorted(S, key=lambda k: -S[k]["released"])
    L = []
    order += rest                                               # a model with no suite mean keeps its row, after the others
    for kind, title in (("encoder", "Encoders under 1B parameters: the comparison group"), ("decoder", "Decoders under 1B parameters: shown for reference, not in the encoder comparison")):
        ks = [k for k in order if models[k].type == kind and k in best]
        L += [f"### {title} ({len(ks)} models)", "", *head]
        L += [line(k, models[k].name + (" \\*" if models[k].model in many else "")) for k in ks] + [""]
    L += ["An encoder reads the text once and a classification head gives the score; a decoder is a language model that writes or scores a verdict token. Parameters: those used to score one text.",
          f"The {models[us].name} row is the released weights, seed 13. Mean of three seeds: {S[us]['mean']:.3f} on the suite (seeds: {', '.join(f'{x:.3f}' for x in S[us]['per_seed'])}), {A[us]['mean']:.3f} with Needs Caution unsafe, {F[us]['mean']:.3f} on the four benchmarks."]
    L += [f"Not scored: {full(models[k])} on {', '.join(v)}." for k, v in out["not_scored"].items()]
    if out["headline"]["blocked_by"]:
        L += [f"No headline until these encoders are resolved (a suite set not scored, or published figures not reproduced): {', '.join(out['headline']['blocked_by'])}."]
    for k, a in (out.get("amendments") or {}).get("lift_block", {}).items():
        L += [f"Amended {a['decided']}: the published-figures hold for {full(models[k])} is lifted (amendments.json); it stays unverified."]
    if many:
        L += ["", "\\* Several rules or prompts were scored; the table shows the one with the highest suite mean (the higher four-benchmark mean where those are equal). All of them:", "", "| Model, rule or prompt | Type | Suite mean F1 | Suite, Needs Caution unsafe | Four-benchmark mean AUROC |", "|---|---|---|---|---|"]
        L += [f"| {full(models[k])} | {models[k].type} | {cell(S, k, point)} | {cell(A, k, point)} | {cell(F, k, point)} |" for k in order if models[k].model]
    X = out["extra"]
    first = lambda k: -X[EXTRA[0]][k]["released"] if k in X[EXTRA[0]] else 0.0  # noqa: E731
    L += ["", "### Additional sets, AUROC [95%]", "", "| Model | Type | Parameters | " + " | ".join(EXTRA_NAME[e] for e in EXTRA) + " |", "|---|---|---|" + "---|" * len(EXTRA)]
    for kind in ("encoder", "decoder"):
        for k in sorted((k for k in models if models[k].type == kind and any(k in X[e] for e in EXTRA)), key=first):
            L.append(f"| {full(models[k])} | {models[k].type} | {size(models[k])} | " + " | ".join(cell(X[e], k, lambda r: f"{r['released']:.3f} [{r['released_ci'][0]:.3f}, {r['released_ci'][1]:.3f}]") for e in EXTRA) + " |")
    if out["no_extra_cards"]:
        L += ["", f"Not scored on the additional sets: {', '.join(full(models[k]) for k in out['no_extra_cards'])}."]
    dag = lambda x: SET_NAME[x] + (" †" if x in models[us].trains_on else "")  # noqa: E731
    L += ["", "### Per-set results, released weights or rule: suite F1, then four-benchmark AUROC", "",
          "| Model | Type | " + " | ".join(dag(x) for x in SUITE) + " | " + " | ".join(SET_NAME[x] + " AUROC" for x in FOUR) + " |", "|---|---|" + "---|" * (len(SUITE) + len(FOUR))]
    for kind in ("encoder", "decoder"):
        for k in (k for k in order if models[k].type == kind):
            L.append(f"| {'**' + full(models[k]) + '**' if k == us else full(models[k])} | {models[k].type} | "
                     + " | ".join(f"{S[k]['per_set_released'][x]:.3f}" if k in S else NOT_SCORED for x in SUITE) + " | "
                     + " | ".join(f"{F[k]['per_set_released'][x]:.3f}" if k in F else NOT_SCORED for x in FOUR) + " |")
    if models[us].trains_on:
        L += ["", f"† {models[us].name} trains on this set's training split, or on the training split of the dataset it comes from: {', '.join(SET_NAME[x] for x in SUITE if x in models[us].trains_on)}. Other models' training data are as their authors describe them."]
    L += ["", f"Where it trails (generated: every set on which another model's point estimate is higher): {out['trails']['text']}"]
    h = out["headline"]
    return "\n".join([x for x in (h["first"], h["second"]) if x] + [""] + L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--cards", "--models", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--failed", help="failed.json: {model key: [sets it could not finish]}")
    p.add_argument("--draws", type=int, default=B)
    p.add_argument("--amendments", help="amendments.json: holds lifted after the test scores, each stated on the card")
    a = p.parse_args(argv)
    specs = json.load(open(a.models, encoding="utf-8"))
    amendments = json.load(open(a.amendments, encoding="utf-8")) if a.amendments else None
    import published_vs_measured                                # here, because it imports this module
    failed = json.load(open(a.failed, encoding="utf-8")) if a.failed else None
    status = published_vs_measured.statuses(a.cards, specs, failed=failed)
    every = [k for k, s in specs.items() if not s.get("ours")]
    rivals = [k for k in every if specs[k].get("type") == "encoder"]
    if set(every) - set(status):
        raise Bad(f"no published-figures status for {sorted(set(every) - set(status))}")
    out, models, us = run(a.cards, specs, a.draws, failed, [k for k in rivals if status[k] == "unverified"], amendments)
    out["statuses"] = {k: status[k] for k in every}             # every other row of the model list: verified, unverified or unchecked; the card's status lines must equal it (check_public.py --release)
    out["cards_sha256"] = {q.name: hashlib.sha256(q.read_bytes()).hexdigest() for q in sorted(pathlib.Path(a.cards).glob("*.json"))}
    o = pathlib.Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "results.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    (o / "results.md").write_text(markdown(out, models, us))


if __name__ == "__main__":
    main()
