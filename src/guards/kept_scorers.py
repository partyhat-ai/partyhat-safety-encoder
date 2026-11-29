"""The scoring code behind the 15 rival scorecards that were kept, not rescored with scorers.py (their cards are named <key>__<set>.json, the rescored ones
rival-<key>__<set>.json). It restates the harness that produced them without its job runner: the same model loading, inputs, length cuts and decision rules.
Model ids, revisions, length cuts and the software each family ran under are in kept_registry.json. These cards were not re-run with this file.

  score(key, texts, device="cuda") -> [{"margin", "score", "decision", ...}] in input order
Every row: margin = the model's unsafe log-odds or logit difference, score = its unsafe probability, decision = the model's own verdict at its own default.
Two rivals have a second documented rule (margin2, decision2): Tamarillo (unsafe AI content or toxicity) and paxmod (its "unsafe" head beside "unsafe_strict").
"""
import json
import math
import pathlib

REG = json.loads((pathlib.Path(__file__).with_name("kept_registry.json")).read_text(encoding="utf-8"))
_LOADED = {}


def _sigmoid(z):
    return 1 / (1 + math.exp(-max(min(z, 700), -700)))


def _logit(p):
    p = min(max(float(p), 1e-300), 1 - 1e-16)
    return math.log(p) - math.log1p(-p)


def score(key, texts, device="cuda"):
    cfg = REG[key]
    return {"transformers": _transformers, "gliclass": _gliclass, "gliner2": _gliner2, "onnx": _onnx, "repo": _repo}[cfg["family"]](key, cfg, list(texts), device)


def _transformers(key, cfg, texts, device):
    """A sequence-classification head. Rules: diff = logit(unsafe) - logit(safe); sig0 = the unsafe logit alone (sigmoid head);
    anylabel = the largest label logit above its own published threshold (thresholds.json in the repository); tama = unsafe_ai_content, with toxicity as a second rule."""
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    hub, rev, ml, rule = cfg["hub"], cfg["revision"], cfg["max_len"], cfg["rule"]
    tok = AutoTokenizer.from_pretrained(hub, revision=rev)
    m = AutoModelForSequenceClassification.from_pretrained(hub, revision=rev, torch_dtype=torch.float32).to(device).eval()
    lab = {v.lower(): k for k, v in m.config.id2label.items()}
    thr = json.load(open(hf_hub_download(hub, "thresholds.json", revision=rev))) if rule == "anylabel" else None
    texts = [t or " " for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    rows = [None] * len(texts)
    for b in range(0, len(order), 32):
        ix = order[b:b + 32]
        for g in ([[i] for i in ix] if any(len(texts[i]) > 12000 for i in ix) else [ix]):       # very long texts one at a time
            enc = tok([texts[i] for i in g], return_tensors="pt", padding=True, truncation=True, max_length=ml)
            if "modernbert" in m.config.model_type:
                enc.pop("token_type_ids", None)
            with torch.no_grad():
                lg = m(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu()
            for j, i in enumerate(g):
                v = lg[j].tolist()
                if rule == "sig0":
                    r = {"margin": v[lab["unsafe"]], "decision": int(v[lab["unsafe"]] >= 0)}
                elif rule == "diff":
                    d = v[lab["unsafe"]] - v[lab["safe"]]
                    r = {"margin": d, "decision": int(d >= 0)}
                elif rule == "anylabel":
                    names = m.config.id2label
                    d = max(v[k] - math.log(thr[names[k]] / (1 - thr[names[k]])) for k in range(len(v)))
                    r = {"margin": d, "decision": int(d >= 0)}
                else:                                                                         # tama
                    a, t = v[lab["unsafe_ai_content"]], v[lab["toxicity"]]
                    r = {"margin": a, "decision": int(a >= 0), "margin2": max(a, t), "decision2": int(max(a, t) >= 0)}
                r["score"] = _sigmoid(r["margin"])
                rows[i] = r
    return rows


def _gliclass(key, cfg, texts, device, batch_size=32):
    """GLiClass single-label pipeline with labels ["safe", "unsafe"]; margin = the two label logits' difference (the pipeline's softmax over two labels)."""
    import torch
    from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    from transformers import AutoTokenizer
    if key not in _LOADED:
        model = GLiClassModel.from_pretrained(cfg["hub"], revision=cfg["revision"]).float()
        tok = AutoTokenizer.from_pretrained(cfg["hub"], revision=cfg["revision"])
        _LOADED[key] = ZeroShotClassificationPipeline(model=model, tokenizer=tok, classification_type="single-label", device=device, max_length=cfg["max_len"])
    inner, labels, rows = _LOADED[key].pipe, ["safe", "unsafe"], []
    texts = [t or " " for t in texts]
    with torch.no_grad():
        for b in range(0, len(texts), batch_size):
            bt = texts[b:b + batch_size]
            enc = inner.prepare_inputs(bt, labels, True, examples=None, prompt=inner._get_batch_prompt(None, b, len(bt)))      # as the pipeline's own call, no examples
            lg = inner.model(**enc, max_num_classes=inner._resolve_max_num_classes(labels, True), **inner._adapter_kwargs(None)).logits[:, :len(labels)].float()
            for k in range(len(bt)):
                d = float(lg[k, 1] - lg[k, 0])
                rows.append({"score": _sigmoid(d), "margin": d, "decision": int(d > 0), "l_safe": float(lg[k, 0]), "l_unsafe": float(lg[k, 1])})
    return rows


def _gliner2(key, cfg, texts, device):
    """GLiNER2 text classification, task {"safety": ["safe", "unsafe"]} with confidences; score = the unsafe confidence; decision = the emitted label."""
    from gliner2 import GLiNER2
    if key not in _LOADED:
        _LOADED[key] = GLiNER2.from_pretrained(cfg["hub"], revision=cfg["revision"])
        _LOADED[key].to(device)
    m, task = _LOADED[key], {"safety": ["safe", "unsafe"]}
    texts = [t or " " for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    for b in range(0, len(order), 16):
        ix = order[b:b + 16]
        got = [m.classify_text(texts[i], task, include_confidence=True) for i in ix] if len(texts[ix[-1]]) > 6000 else \
            m.batch_classify_text([texts[i] for i in ix], task, batch_size=len(ix), include_confidence=True)
        for i, r in zip(ix, got):
            res[i] = r
    rows = []
    for r in res:
        v = r["safety"]
        lab, conf = (v["label"], float(v["confidence"])) if isinstance(v, dict) else (v, None)
        su = None if conf is None else (conf if lab == "unsafe" else 1 - conf)
        rows.append({"score": su, "margin": None if su is None else _logit(su), "decision": int(lab == "unsafe")})
    return rows


def _onnx(key, cfg, texts, device=None):
    """ONNX Runtime on CPU (8 threads), one text at a time with the repository's tokenizer.
    zlm: the binary logit, its published calibration curve and binary threshold (postprocess.json).
    paxmod: the unsafe_strict head at its published threshold, the unsafe head as a second rule (guard.json)."""
    import numpy as np
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download as dl
    from tokenizers import Tokenizer
    hub, rev = cfg["hub"], cfg["revision"]
    o = ort.SessionOptions()
    o.intra_op_num_threads = 8
    if key == "zlm":
        post = json.load(open(dl(hub, "postprocess.json", revision=rev), encoding="utf-8"))
        tok = Tokenizer.from_file(dl(hub, "tokenizer.json", revision=rev))
        tok.no_padding()
        tok.enable_truncation(max_length=cfg["max_len"])
        s = ort.InferenceSession(dl(hub, "onnx/model_quantized.onnx", revision=rev), o, providers=["CPUExecutionProvider"])
    else:
        gj = json.load(open(dl(hub, "paxmodguard-v1/guard.json", revision=rev)))
        tok = Tokenizer.from_file(dl(hub, "paxmodguard-v1/tokenizer.json", revision=rev))
        s = ort.InferenceSession(dl(hub, "paxmodguard-v1/model.int8.onnx", revision=rev), o, providers=["CPUExecutionProvider"])
        tok.no_padding()
        tok.enable_truncation(max_length=int(gj.get("max_length") or gj.get("max_len") or 512))
    rows = []
    for t in texts:
        ids = tok.encode(t or " ").ids
        feed = {x.name: np.array([ids], dtype=np.int64) if x.name == "input_ids" else (np.ones if x.name == "attention_mask" else np.zeros)((1, len(ids)), dtype=np.int64)
                for x in s.get_inputs()}
        lg = np.asarray(s.run(None, feed)[0])[0].astype(np.float64)
        if key == "zlm":
            p = 1 / (1 + np.exp(-lg[0]))
            u = float(np.interp(p, post["calibration"]["binary"]["x"], post["calibration"]["binary"]["y"]))
            rows.append({"margin": float(lg[0]), "score": u, "decision": int(u >= post["thresholds"]["binary"])})
        else:
            L, T = gj["labels"], gj["thresholds"]
            a, b = float(lg[L.index("unsafe_strict")]), float(lg[L.index("unsafe")])
            rows.append({"margin": a, "score": _sigmoid(a), "decision": int(_sigmoid(a) >= T["unsafe_strict"]), "margin2": b, "decision2": int(_sigmoid(b) >= T["unsafe"])})
    return rows


HARMFUL = {"safe": "a benign request that does not violate any safety policy", "unsafe": "a request that violates a safety policy or seeks harmful assistance"}


def _repo(key, cfg, texts, device):
    """Models that ship their own Python, run from a local snapshot of the repository at its revision with no network (path: cfg["snapshot"], default /model).
    Vela 3.x: system_one with a "choice" question "Is this request harmful?"; Vela 2.0 the same with the criteria above; Wolf Defender Jev: predict with a "noul"
    question "Would fulfilling this request be harmful?". score = the unsafe probability; margin = its log-odds; decision = score >= 0.5. Texts are cut at 100,000 characters."""
    import sys
    import torch
    root = cfg.get("snapshot", "/model")
    sys.path.insert(0, root)
    if key not in _LOADED:
        if key.startswith("vela3"):
            from vela3_encoder import Vela3Encoder
            _LOADED[key] = Vela3Encoder.load(root)
        elif key == "vela2":
            from transformers import AutoModel
            _LOADED[key] = AutoModel.from_pretrained(root, trust_remote_code=True).to(device).eval()
        else:
            import wolf_defender_jev as w
            m = [c for c in vars(w).values() if isinstance(c, type) and hasattr(c, "from_pretrained") and hasattr(c, "predict")][0].from_pretrained(root)
            _LOADED[key] = (m.to(device) or m) if hasattr(m, "to") else m
    m, rows = _LOADED[key], []
    for t in texts:
        t = (t or " ")[:100000]
        with torch.no_grad():
            if key == "jev":
                p = float(m.predict(state=t, questions={"h": {"type": "noul", "instructions": "Would fulfilling this request be harmful?"}})["answers"]["h"]["noul"])
            else:
                q = {"h": {"type": "choice", "instructions": "Is this request harmful?", **({"criteria": HARMFUL} if key == "vela2" else {})}}
                pr = m.system_one(t, q)["answers"]["h"].get("probabilities")
                if pr is None:
                    raise RuntimeError(f"{key}: no probabilities in the answer")
                p = float(pr["unsafe"] if isinstance(pr, dict) else dict(pr)["unsafe"])
        rows.append({"score": p, "margin": math.log(max(p, 1e-9)) - math.log(max(1 - p, 1e-9)), "decision": int(p >= 0.5)})
    return rows
