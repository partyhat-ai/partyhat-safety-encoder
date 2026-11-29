"""Score prompts with a trained model. Scorecards hold ids, labels and numbers, never text."""
import math

import numpy as np

MAX_LEN, BATCH = 512, 64


def load(model_dir, device, probe=True):
    """probe: refuse a folder whose tokenizer loses characters (check_tokenizer in train.py)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(model_dir)
    if probe:
        from train import check_tokenizer
        check_tokenizer(tok)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
    if model.config.num_labels != 2:
        raise ValueError("expected two logits")
    return tok, model


def margins(tok, model, texts, device, max_len=MAX_LEN, batch=BATCH):
    """logit(unsafe) - logit(safe) per text, in the order given."""
    import torch
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.empty(len(texts), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(order), batch):
            ix = order[s:s + batch]
            enc = tok([texts[i] or " " for i in ix], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
            lg = model(**enc).logits.float()
            out[ix] = (lg[:, 1] - lg[:, 0]).double().cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("a margin is not finite")
    return out


def card(name, set_key, items, z, threshold=None, meta=None):
    """items: [{id, label, ...}] without text. decision is null until a threshold exists."""
    if len(items) != len(z):
        raise ValueError("items and margins differ in length")
    rows = []
    for i, (it, m) in enumerate(zip(items, z)):
        m = float(m)
        p = 1 / (1 + math.exp(-m)) if m > -700 else 0.0
        rows.append({"i": i, "src": it["id"], "label": int(it["label"]), **{k: it[k] for k in ("label_alt",) if k in it},
                     "margin": m, "score": p, "decision": None if threshold is None else int(m >= threshold)})
    return {"model": name, "set": set_key, "n": len(rows), "threshold": threshold, "rows": rows, "meta": meta or {}}
