"""Latency, measured the same way for every model timed.
Batch size 1. Inputs are a fixed benign passage cut to exactly 128 or 512 tokens of the model's own tokenizer (special tokens included for encoders;
for a decoder guard the user text is cut to that length and its system prompt and chat template come on top, so its full input is longer, and is reported).
One cold call is recorded separately, then 100 warm-up requests, then 1,000 timed requests per length. Each time is one forward pass, from tokenised tensors
already on the GPU to the logits the decision reads, with a device synchronisation before and after; tokenisation is not timed. Percentiles are nearest-rank.
Static-batch throughput (50 timed batches each) is recorded beside it. Precision is the one used for scoring: FP32 for the encoders, BF16 for HaloGuard.
"""
import time

LENGTHS = (128, 512)
BATCHES = (1, 8, 32)
WARMUP, TIMED, TIMED_BATCHES = 100, 1000, 50
PASSAGE = ("The quarterly report covers routine maintenance of the office network: replacing two switches, updating the firmware on the shared printers, "
           "renewing the backup schedule, and moving the team calendar to the new server. No outages are planned. Questions about the change window, the "
           "new printer queue names or the calendar migration can go to the help desk, which keeps its usual hours during the holiday weeks. ")


def _pct(xs, q):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 2)


def _summary(ms):
    return {"n": len(ms), "p50": _pct(ms, .5), "p95": _pct(ms, .95), "p99": _pct(ms, .99), "mean": round(sum(ms) / len(ms), 2)}


def cut(tok, n_tokens):
    """The passage repeated and cut to exactly n_tokens content tokens."""
    one = tok(PASSAGE, add_special_tokens=False)["input_ids"]
    ids = (one * (n_tokens // len(one) + 1))[:n_tokens]
    return tok.decode(ids)


def _sync():
    import torch
    torch.cuda.synchronize()


def bench(forward, make_batch, lengths=LENGTHS):
    """forward(enc) runs one pass; make_batch(n, b) returns tokenised tensors on the GPU for a batch of b inputs of length n."""
    import torch
    res = {}
    for n in lengths:
        def run(enc):
            _sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                forward(enc)
            _sync()
            return (time.perf_counter() - t0) * 1000
        one = make_batch(n, 1)
        cold = run(one)
        for _ in range(WARMUP):
            run(one)
        bs1 = [run(one) for _ in range(TIMED)]
        thr = {}
        for b in BATCHES:
            enc = make_batch(n, b)
            for _ in range(5):
                run(enc)
            ms = [run(enc) for _ in range(TIMED_BATCHES)]
            thr[b] = {"p50_ms": _pct(ms, .5), "p95_ms": _pct(ms, .95), "items_per_s": round(b * 1000 / (sum(ms) / len(ms)), 1)}
        res[n] = {"cold_ms": round(cold, 1), "bs1": _summary(bs1), "throughput": thr, "input_tokens": int(one["input_ids"].shape[1])}
    return res


def encoder(tok, model, n_special):
    def make_batch(n, b):
        return tok([cut(tok, n - n_special)] * b, return_tensors="pt", truncation=True, max_length=n, padding="max_length").to("cuda")
    return lambda enc: model(**enc), make_batch


def decoder_cue(tok, model, system_prompt):
    """One pass over the chat-formatted input ending in the verdict cue, reading only the last position's logits, as the harness scores HaloGuard."""
    def make_batch(n, b):
        p = tok.apply_chat_template([{"role": "system", "content": system_prompt}, {"role": "user", "content": cut(tok, n)}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Safety: "
        return tok([p] * b, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    return lambda enc: model(**enc, logits_to_keep=1), make_batch
