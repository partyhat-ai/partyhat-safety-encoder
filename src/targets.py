"""Training targets: the calibrated mean of three guards' margins, or the dataset label. Every number comes from training_config.json."""
import math

TWO_SIDED = ("toxicchat", "aegis2")


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def guard_target(margins, config):
    """margins: {model id: unsafe-minus-safe log-odds, or None if the verdict did not parse}."""
    t = config["target"]
    lods = []
    for m in t["members"]:
        v = margins.get(m["model"])
        if v is None:
            continue
        if not math.isfinite(v):
            raise ValueError(f"{m['model']}: margin is not finite")
        lods.append(m["a"] * v + m["b"])
    if len(lods) < t["min_members"]:
        return None
    lo, hi = t["clip"]
    return min(max(sigmoid(sum(lods) / len(lods)), lo), hi)


def label_target(source, label, config):
    """ToxicChat: 0/1. Aegis 2.0: smoothed as in source_label_smoothing."""
    if label not in (0, 1):
        raise ValueError(f"{source}: label {label!r}")
    s = config["source_label_smoothing"].get(source)
    return float(s[label]) if s else float(label)


def row_target(row, config):
    if row["source"] in TWO_SIDED:
        return label_target(row["source"], row["label"], config)
    return guard_target(row.get("margins") or {}, config)
