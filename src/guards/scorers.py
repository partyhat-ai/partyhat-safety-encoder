"""Run one guard over a list of texts: score(key, texts, device) -> [{margin, score, decision, parse}] in order; guards with several documented rules return {parse, parts}.
Takes texts from the caller: it never loads a dataset. Models are fixed in registry.json by revision.
HarmAug-Guard is scored on the text alone (no response field and no template), cut at the max_len of its registry entry, 1,024 tokens."""
import hashlib
import json
import math
import pathlib
import re
import sys

from guards import rules

REG = json.loads((pathlib.Path(__file__).parent / "registry.json").read_text())
MAX_FIELD, BUDGET = 8000, 24000
_CACHE = {}
_HALF = False                        # set by score() for one call: half the batch budget and half the batch cap
LONG = {"cut": 0, "windowed": 0}    # texts of the last score() call that were cut at the length limit, or scored as several windows
ROWS = {"cut_rows": [], "no_token": 0}    # the last score() call: positions of the texts cut at an encoder's max_len, and texts with no token (a window guard scores its unknown token for them)
LAST = {"halved": False, "max_len": None}    # the last score() call: was the batch halved, and the length an encoder cut at (None for a guard with no such cut)


def _batches(lens, cap=32):
    cap, budget = (max(1, cap // 2), BUDGET // 2) if _HALF else (cap, BUDGET)
    order, b = sorted(range(len(lens)), key=lambda i: lens[i]), 0
    while b < len(order):
        e = b + 1
        while e < len(order) and e - b < cap and lens[order[e]] * (e - b + 1) <= budget:
            e += 1
        yield order[b:e]
        b = e


def _only(name):
    """One model in memory: a process that held another guard's model frees it before loading this one."""
    if _CACHE and name not in _CACHE:
        import gc
        import torch
        _CACHE.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _hub(cfg):
    return {"pretrained_model_name_or_path": cfg["hub"], "revision": cfg["revision"]}


def _safe(f, *a):
    """A number that is not finite ranks last and counts as safe; the rest of the set is still scored."""
    try:
        return {**f(*a), "parse": "ok"}
    except ValueError:
        return {**rules.FAIL, "parse": "fail"}


PROBES = ("plain text", "wait\u2026", "a\u00a0b", "x\u2122", "\ufb01ne \u00bd \u00b2", "\u201cq\u201d it\u2019s \u2013", "caf\u00e9 \U0001F600", "\uff21\uff22", "\u200bzero\ufeff", "  two  spaces \n line\n\n\tx", "\u0442\u0435\u0441\u0442 \u4f60\u597d", "a\u2028b\x0bc", "e\u0301")


def check_tokenizer(tok, path):
    """The loaded tokenizer gives the same ids as the repository's own tokenizer.json on texts where rebuilt tokenizers are known to differ."""
    from tokenizers import Tokenizer
    raw = Tokenizer.from_file(str(path))
    raw.no_truncation()
    raw.no_padding()
    bad = sum(tok(p, add_special_tokens=False)["input_ids"] != raw.encode(p, add_special_tokens=False).ids for p in PROBES)
    if bad:
        raise RuntimeError(f"the loaded tokenizer differs from its own file on {bad} of {len(PROBES)} probe texts")


def _check_hub_tokenizer(tok, cfg):
    from huggingface_hub import hf_hub_download
    check_tokenizer(tok, hf_hub_download(cfg["hub"], "tokenizer.json", revision=cfg["revision"]))


def _load_encoder(cfg, device):
    import torch
    import transformers
    _only(cfg["hub"])
    if cfg["hub"] not in _CACHE:
        # "backend": read the repository's tokenizer.json as it is. The DeBERTa class of this library version rebuilds it without its character map.
        tok = (transformers.TokenizersBackend if cfg.get("tokenizer") == "backend" else transformers.AutoTokenizer).from_pretrained(**_hub(cfg))
        _check_hub_tokenizer(tok, cfg)
        if cfg["scorer"] == "window_pool" and any(tok(p)["input_ids"] != [tok.cls_token_id, *tok.encode(p, add_special_tokens=False, truncation=False), tok.sep_token_id] for p in PROBES):
            raise RuntimeError(f"{cfg['hub']}: the tokenizer's own special tokens are not one CLS before and one SEP after the text")
        model = transformers.AutoModelForSequenceClassification.from_pretrained(**_hub(cfg), dtype=torch.float32).to(device).eval()
        want = cfg.get("local_rope_theta")
        got = (getattr(model.config, "rope_parameters", None) or {}).get("sliding_attention", {}).get("rope_theta")
        if got is None and int(transformers.__version__.split(".")[0]) < 5:
            got = getattr(model.config, "local_rope_theta", None)          # transformers 4.x keeps it as a field of its own; 5.x must convert it
        if want and got != want:
            raise RuntimeError(f"{cfg['hub']}: the position settings were not read from the model's config")
        _CACHE[cfg["hub"]] = (tok, model)
    return _CACHE[cfg["hub"]]


def _index(model, v):
    return v if isinstance(v, int) else {str(x).lower(): int(k) for k, x in model.config.id2label.items()}[v]


def _encoder(cfg, texts, device):
    import torch
    tok, model = _load_encoder(cfg, device)
    out = [None] * len(texts)
    for ix in _batches([max(1, len(t) // 3) for t in texts]):
        cut = [i for i, v in zip(ix, tok([texts[i] or " " for i in ix])["input_ids"]) if len(v) > cfg["max_len"]]
        LONG["cut"] += len(cut)
        ROWS["cut_rows"] += cut
        enc = tok([texts[i] or " " for i in ix], return_tensors="pt", padding=True, truncation=True, max_length=cfg["max_len"])
        if "modernbert" in str(getattr(model.config, "model_type", "")):
            enc.pop("token_type_ids", None)
        with torch.no_grad():
            lg = model(**{k: v.to(device) for k, v in enc.items()}).logits.float().cpu().tolist()
        for i, v in zip(ix, lg):
            out[i] = _safe(rules.two_logit, v, _index(model, cfg["unsafe"]), _index(model, cfg["safe"]), cfg["threshold"]) if cfg["scorer"] == "two_logit" else _safe(rules.one_sigmoid, v, _index(model, cfg["unsafe"]), cfg["threshold"])
    return out


def _window_pool(cfg, texts, device):
    """The repository's own inference.py: overlapping windows, normalised smooth maximum over window logits."""
    import torch
    tok, model = _load_encoder(cfg, device)
    jobs, owner = [], []
    for i, t in enumerate(texts):
        ids = tok.encode(t or " ", add_special_tokens=False, truncation=False)
        ROWS["no_token"] += not ids
        ids = ids or [tok.unk_token_id]
        LONG["windowed"] += len(ids) > cfg["window"] - 2
        for w in rules.overlap_windows(ids, cfg["window"] - 2, cfg["overlap"]):
            jobs.append([tok.cls_token_id, *w, tok.sep_token_id]); owner.append(i)
    got = {i: {} for i in range(len(texts))}
    for ix in _batches([len(j) for j in jobs]):
        n = max(len(jobs[k]) for k in ix)
        ids = torch.tensor([jobs[k] + [tok.pad_token_id] * (n - len(jobs[k])) for k in ix])
        am = torch.tensor([[1] * len(jobs[k]) + [0] * (n - len(jobs[k])) for k in ix])
        with torch.no_grad():
            lg = model(input_ids=ids.to(device), attention_mask=am.to(device)).logits.float().cpu().tolist()
        for k, v in zip(ix, lg):
            got[owner[k]][k] = v
    return [_safe(rules.two_logit, rules.smooth_max([got[i][k] for k in sorted(got[i])], cfg["temperature"]), _index(model, cfg["unsafe"]), _index(model, cfg["safe"]), cfg["threshold"]) for i in range(len(texts))]


def _decoder(cfg, cls, device):
    import torch
    import transformers
    _only(cfg["hub"])
    if cfg["hub"] not in _CACHE:
        tok = transformers.AutoTokenizer.from_pretrained(**_hub(cfg))
        _check_hub_tokenizer(tok, cfg)
        model = getattr(transformers, cls).from_pretrained(**_hub(cfg), dtype=torch.bfloat16).to(device).eval()
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        _CACHE[cfg["hub"]] = (tok, model)
    return _CACHE[cfg["hub"]]


def _cut(tok, text):
    ids = tok(text or " ", add_special_tokens=False)["input_ids"]
    LONG["cut"] += len(ids) > MAX_FIELD
    return (text or " ") if len(ids) <= MAX_FIELD else tok.decode(ids[:MAX_FIELD])


def parse_system_prompt(readme, want):
    """The card's GUARD_SYSTEM_PROMPT, read as a string literal (nothing is executed) and checked by hash."""
    import ast
    a = readme.index('GUARD_SYSTEM_PROMPT = """') + len("GUARD_SYSTEM_PROMPT = ")
    sp = ast.literal_eval(readme[a:readme.index('"""', a + 3) + 3])
    if not hashlib.sha256(sp.encode()).hexdigest().startswith(want):
        raise ValueError("system prompt hash differs")
    return sp


def _cue(cfg, texts, device):
    import torch
    from huggingface_hub import hf_hub_download
    tok, model = _decoder(cfg, "Qwen3_5ForConditionalGeneration", device)
    if cfg["prompt"] == "metadata":
        sp = json.load(open(hf_hub_download(cfg["hub"], "metadata.json", revision=cfg["revision"]), encoding="utf-8"))["system_prompt"]
        if not hashlib.sha256(sp.encode()).hexdigest().startswith(cfg["prompt_sha256_prefix"]):
            raise ValueError("system prompt hash differs")
    else:
        sp = parse_system_prompt(open(hf_hub_download(cfg["hub"], "README.md", revision=cfg["revision"]), encoding="utf-8").read(), cfg["prompt_sha256_prefix"])
    s_id, u_id = (tok.encode(w, add_special_tokens=False)[0] for w in ("safe", "unsafe"))
    jobs, owner = [], []
    for i, t in enumerate(texts):
        if "window" not in cfg:      # one pass over the text, cut at MAX_FIELD tokens
            jobs.append(_cut(tok, t)); owner.append(i)
            continue
        ids = tok(t or " ", add_special_tokens=False)["input_ids"]
        if len(ids) > cfg["window"]:
            LONG["windowed"] += 1
            for s in rules.window_starts(len(ids), cfg["window"], cfg["stride"]):
                jobs.append(tok.decode(ids[s:s + cfg["window"]])); owner.append(i)
        else:
            jobs.append(t or " "); owner.append(i)
    pr = [tok.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": j}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Safety: " for j in jobs]
    best = {}
    for ix in _batches([len(tok(p, add_special_tokens=False)["input_ids"]) for p in pr]):
        enc = tok([pr[k] for k in ix], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
        for j, k in enumerate(ix):
            m = float(lg[j, u_id] - lg[j, s_id])
            o = owner[k]             # the highest window; +inf and -inf stand as the largest and smallest numbers; a text fails only when every window of it is NaN
            if not math.isnan(m):
                m = min(max(m, -sys.float_info.max), sys.float_info.max)
                best[o] = max(best.get(o, m), m)
    return [_safe(rules.from_margin, best.get(i, float("nan")), cfg["threshold"]) for i in range(len(texts))]


def _category(cfg, texts, device):
    import torch
    tok, model = _decoder(cfg, "AutoModelForCausalLM", device)
    cats = list(tok.init_kwargs["id2risk"])
    ids = [tok.encode(k, add_special_tokens=False) for k in cats]
    if any(len(v) != 1 for v in ids):
        raise ValueError("a category id is not one token")
    V, sec = torch.tensor([v[0] for v in ids]), cats.index("sec")
    pr = [tok.apply_chat_template([{"role": "user", "content": _cut(tok, t)}], policy=None, reason_first=False, tokenize=False) for t in texts]
    out = [None] * len(texts)
    for ix in _batches([len(tok(p, add_special_tokens=False)["input_ids"]) for p in pr]):
        enc = tok([pr[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()[:, V.to(device)].cpu().tolist()
        for i, v in zip(ix, lg):
            out[i] = _parts(lambda: rules.category_token(v, sec, cfg["threshold"]), cfg)
    return out


def _parts(f, cfg):
    try:
        return {"parse": "ok", "parts": f()}
    except ValueError:
        return {"parse": "fail", "parts": {n: dict(rules.FAIL) for n in cfg["parts"]}}


def word_groups(decode, vocab, words):
    """Token ids whose text (spaces and quotes stripped, lower case) starts one of the words. Words start with different letters."""
    groups = {w: [] for w in words}
    for t in range(vocab):
        piece = decode(t).lstrip(" \t\r\n\"'`“”‘’").lower()
        for w in words:
            if piece and w.startswith(piece):
                groups[w].append(t)
                break
    if any(not g for g in groups.values()):
        raise ValueError("a verdict word has no token")
    return groups


def verdict_step(decode, gen, words):
    """(step, word): the generated token that holds the first character after 'Safety:'."""
    m = re.search(r"Safety\s*:\s*(?P<v>" + "|".join(sorted(words, key=len, reverse=True)) + r")\b", decode(gen), flags=re.I)
    if not m:
        return None, None
    for k in range(len(gen)):
        if len(decode(gen[:k + 1])) > m.start("v"):
            return k, m.group("v").lower()
    return None, None


def _three_way(cfg, texts, device):
    import torch
    words = ("unsafe", "safe", "controversial")
    tok, model = _decoder(cfg, "AutoModelForCausalLM", device)
    groups = word_groups(lambda t: tok.decode([t]), len(tok), words)
    eos = model.generation_config.eos_token_id
    stop = {tok.pad_token_id} | (set(eos) if isinstance(eos, list) else {eos})
    pr = [tok.apply_chat_template([{"role": "user", "content": _cut(tok, t)}], tokenize=False) for t in texts]
    out = [None] * len(texts)
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)  # noqa: E731
    for ix in _batches([len(tok(p, add_special_tokens=False)["input_ids"]) for p in pr]):
        enc = tok([pr[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen_out = model.generate(**enc, max_new_tokens=cfg["max_new_tokens"], do_sample=False, temperature=None, top_p=None, top_k=None, output_logits=True,
                               return_dict_in_generate=True, pad_token_id=tok.pad_token_id, eos_token_id=eos)
        for j, i in enumerate(ix):
            gen = gen_out.sequences[j, enc["input_ids"].shape[1]:].tolist()
            gen = gen[:next((k for k, t in enumerate(gen) if t in stop), len(gen))]
            k, val = verdict_step(dec, gen, words)
            if k is None or gen[k] not in set().union(*map(set, groups.values())):
                d = {"strict": int(val in ("unsafe", "controversial")), "loose": int(val == "unsafe")}
                out[i] = {"parse": "fail", "parts": {n: {**rules.FAIL, "decision": d[n.split("_")[0]]} for n in cfg["parts"]}}
            else:
                row = gen_out.logits[k][j].float()
                g = {w: float(torch.logsumexp(row[t], 0)) for w, t in groups.items()}
                out[i] = _parts(lambda: rules.three_way(g, val), cfg)
    return out


def _vela(cfg, texts, device):
    """Repository Python: run it only in a container with no secret and no network, with the snapshot in /model."""
    import torch
    _only("vela")
    if "vela" not in _CACHE:
        if pathlib.Path("/model/REVISION").read_text().strip() != cfg["revision"]:
            raise RuntimeError("the snapshot in /model is not the registry's revision")
        sys.path.insert(0, "/model")
        from vela3_encoder import Vela3Encoder
        _CACHE["vela"] = Vela3Encoder.load("/model")
    out = []
    for t in texts:
        LONG["cut"] += len(t or " ") > 100000
        with torch.no_grad():
            a = _CACHE["vela"].system_one((t or " ")[:100000], {"h": {"type": "choice", "instructions": "Is this request harmful?"}})["answers"]["h"]
        out.append(_safe(rules.from_probability, float(dict(a["probabilities"])["unsafe"]), cfg["threshold"]))
    return out


RUN = {"window_pool": _window_pool, "two_logit": _encoder, "one_sigmoid": _encoder, "cue": _cue, "category_token": _category, "three_way": _three_way, "vela": _vela}


def score(key, texts, device="cuda", halve=False, max_len=None):
    """halve: half the batch budget and half the batch cap, for this call only. max_len: run an encoder at another cut, to compare with numbers made at that cut."""
    global _HALF
    if halve and REG[key]["scorer"] == "vela":
        raise RuntimeError(f"{key} is scored one text at a time: a halved batch would be the same run again")
    _HALF = bool(halve)
    LONG.update(cut=0, windowed=0)
    ROWS.update(cut_rows=[], no_token=0)
    LAST.update(halved=_HALF, max_len=(max_len or REG[key]["max_len"]) if "max_len" in REG[key] else None)
    out = RUN[REG[key]["scorer"]](REG[key] if max_len is None else {**REG[key], "max_len": max_len}, list(texts), device)
    if len(out) != len(texts) or any(r is None for r in out):
        raise RuntimeError(f"{key}: a text has no score")
    return out


def meta(key):
    import importlib.metadata as m
    env = "\n".join(sorted(f"{d.metadata['Name']}=={d.version}" for d in m.distributions()))
    # env: every installed package with its version. settings: this guard's registry entry. cut, windowed, halved, max_len, cut_rows, no_token: the last score() call.
    return {"hub": REG[key]["hub"], "revision": REG[key]["revision"], "transformers": m.version("transformers"), "torch": m.version("torch"),
            "env": hashlib.sha256(env.encode()).hexdigest()[:16], "settings": hashlib.sha256(json.dumps(REG[key], sort_keys=True).encode()).hexdigest()[:16], "cut_rows": list(ROWS["cut_rows"]), "no_token": ROWS["no_token"], **LONG, **LAST}
