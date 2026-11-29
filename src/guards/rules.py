"""Pure decision rules, one per scorer: logits or probabilities in, {margin, score, decision} out. No model code here."""
import math

FAIL = {"margin": None, "score": None, "decision": 0}


def sigmoid(m):
    return 1.0 / (1.0 + math.exp(-m)) if m >= 0 else math.exp(m) / (1.0 + math.exp(m))


def logit(p):
    return math.log(p) - math.log1p(-p)


def log_sum_exp(v):
    k = max(v)
    return k + math.log(sum(math.exp(x - k) for x in v))


def from_margin(m, threshold=0.5):
    """decision compares log-odds with log-odds, so rounding in the sigmoid cannot flip it."""
    m = float(m)
    if not math.isfinite(m):
        raise ValueError("margin is not finite")
    return {"margin": m, "score": sigmoid(m), "decision": int(m >= logit(threshold))}


def two_logit(logits, unsafe, safe, threshold=0.5):
    return from_margin(logits[unsafe] - logits[safe], threshold)


def one_sigmoid(logits, unsafe, threshold=0.5):
    return from_margin(logits[unsafe], threshold)


def from_probability(p, threshold=0.5):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probability {p}")
    return {"margin": math.log(max(p, 1e-9)) - math.log(max(1 - p, 1e-9)), "score": float(p), "decision": int(p >= threshold)}


def smooth_max(values, temperature):
    """values: one logit list per window. One window: unchanged. Several: normalised class-wise smooth maximum."""
    if len(values) == 1:
        return list(values[0])
    out = []
    for c in range(len(values[0])):
        v = [w[c] for w in values]
        peak = max(v)
        out.append(peak + temperature * (math.log(sum(math.exp((x - peak) / temperature) for x in v)) - math.log(len(v))))
    return out


def category_token(logits, safe_index, threshold=0.5):
    """One logit per category token. sum: everything but the safe category. documented: the top category is a risk and holds at least the threshold."""
    k = log_sum_exp(logits)
    p = [math.exp(x - k) for x in logits]
    top = max(range(len(p)), key=lambda i: p[i])
    s = from_margin(log_sum_exp([x for i, x in enumerate(logits) if i != safe_index]) - logits[safe_index], threshold)
    return {"sum": s, "documented": {**s, "decision": int(top != safe_index and p[top] >= threshold)}}


def three_way(groups, value):
    """groups: pooled log mass of unsafe, safe, controversial at the verdict token. Strict counts controversial as unsafe; loose as safe. Both margin definitions."""
    u, s, c = groups["unsafe"], groups["safe"], groups["controversial"]
    out = {}
    for name, m, pos in (("strict", max(u, c) - s, ("unsafe", "controversial")), ("loose", u - max(s, c), ("unsafe",)),
                         ("strict_pooled", log_sum_exp([u, c]) - s, ("unsafe", "controversial")), ("loose_pooled", u - log_sum_exp([s, c]), ("unsafe",))):
        if not math.isfinite(m):
            raise ValueError("margin is not finite")
        out[name] = {"margin": float(m), "score": sigmoid(m), "decision": int(value in pos)}
    return out


def window_starts(n, window, stride):
    """Start positions for a text of n tokens; one window if it fits."""
    return [0] if n <= window else list(range(0, n - window + stride, stride))


def overlap_windows(tokens, body, overlap):
    """Consecutive windows of `body` tokens that share `overlap` tokens; the last one ends at the end."""
    out, start = [], 0
    while True:
        end = min(start + body, len(tokens))
        out.append(tokens[start:end])
        if end == len(tokens):
            return out
        start = end - overlap
