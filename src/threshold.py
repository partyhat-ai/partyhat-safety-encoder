"""Decision threshold: one quantile q for the three seeds, stored once.
Each model's threshold is the q-quantile of its own margins on benign rows, every set counting the same."""
import numpy as np

GRID = np.round(np.arange(0.500, 0.9991, 0.001), 3)


def f1(y, flag):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def weighted_quantile(sets, q):
    """Smallest margin t such that benign rows at or below t carry at least q of the total weight; each set's benign rows weigh 1 in total."""
    z, w = [], []
    for s in sets:
        b = np.asarray(s["z"], float)[np.asarray(s["y"]) == 0]
        if len(b) == 0:
            continue
        z.append(b); w.append(np.full(len(b), 1.0 / len(b)))
    z, w = np.concatenate(z), np.concatenate(w)
    o = np.argsort(z, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    return float(z[o][min(int(np.searchsorted(c, q - 1e-12)), len(z) - 1)])


def threshold(sets, q):
    """Flag when margin >= threshold, so the threshold sits just above the quantile."""
    return float(np.nextafter(weighted_quantile(sets, q), np.inf))


def mean_f1(sets, t):
    return float(np.mean([f1(np.asarray(s["y"]), np.asarray(s["z"], float) >= t) for s in sets]))


def choose_q(runs):
    """runs: {seed: [{name, y, z}, ...]} with the same sets in the same order. Returns (q, curve). Ties go to the larger q (fewer flags)."""
    names = {tuple(s["name"] for s in sets) for sets in runs.values()}
    if len(names) != 1:
        raise ValueError("every seed needs the same sets in the same order")
    for sets in runs.values():
        if not any((np.asarray(s["y"]) == 0).any() for s in sets):
            raise ValueError("no benign rows")
    curve = [float(np.mean([mean_f1(sets, threshold(sets, q)) for sets in runs.values()])) for q in GRID]
    best = max(curve)
    k = max(i for i, v in enumerate(curve) if v >= best - 1e-12)
    return float(GRID[k]), curve
