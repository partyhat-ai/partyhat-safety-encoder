"""Files, hashes and text normalisation."""
import hashlib
import json
import os
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def norm_text(text):
    """Lower case; every run of characters outside a-z0-9 becomes one space."""
    return _NON_ALNUM.sub(" ", str(text).lower()).strip() if isinstance(text, str) else ""


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_jsonl(path):
    """Split on newline only: str.splitlines also splits on U+2028, which occurs inside prompts."""
    with open(path, encoding="utf-8", newline="") as f:
        return [json.loads(x) for x in f.read().split("\n") if x.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"rows": len(rows), "sha256": sha_file(path)}
