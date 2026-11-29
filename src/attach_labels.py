#!/usr/bin/env python
"""Rebuild the labels that the ToxicChat, Aegis 2.0 and WildGuardTest scorecards ship without, from the public datasets.

Those three datasets' labels are not redistributed here (ToxicChat is CC-BY-NC-4.0, WildGuardMix is gated behind AI2's
Responsible Use terms, Aegis 2.0 is CC-BY-4.0). Their scorecards keep ids, margins and decisions; this script downloads each
dataset at the pinned revision with YOUR Hugging Face access (accept the allenai/wildguardmix terms on the Hub first, then
`huggingface-cli login` or HF_TOKEN), rebuilds every stripped field (label, label_alt, label_shipped, gt_nc_only, jailbreaking,
adversarial) by the item id in each row, and checks each rebuilt vector against the sha256 in evaluation/label_hashes.json.
It refuses to write a card whose vectors differ. It prints counts and file names only, never dataset text.

    pip install huggingface_hub pyarrow
    python src/attach_labels.py evaluation/scorecards labelled_scorecards
    python src/evaluate.py --cards labelled_scorecards --models src/models.json --out recomputed

OUT is a full copy of the scorecards folder, labels attached. Each rebuilt card is checked against the sha256 of the card
results.json was computed from (card_sha256 in label_hashes.json), so evaluate.py on OUT reproduces results.json; only its
cards_sha256 then lists the labelled files instead of the shipped ones.

Items, as the scorecards number them (src): ToxicChat `tc:<row>` (every row of the test file); Aegis 2.0 `aegis:<position in
test.json>` (prompts marked REDACTED are not items); WildGuardTest `wgt:<row>` (rows whose prompt_harm_label is harmful or
unharmful). Some cards number items with the bare integer."""
import csv
import hashlib
import json
import pathlib
import re
import shutil
import sys

SETS = {   # set: (dataset, file, revision, src prefix)
    "toxicchat_test": ("lmsys/toxic-chat", "data/0124/toxic-chat_annotation_test.csv", "29df8e4dba60e1f4af4b4075c0705c5b313548a8", "tc"),
    "aegis2_test_prompt": ("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", "test.json", "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c", "aegis"),
    "wildguardtest_prompt": ("allenai/wildguardmix", "test/wildguard_test.parquet", "d29c47f41c8b51348b5c8e8c81c039b3132b66d1", "wgt"),
}
FILE_SHA = {"wildguardtest_prompt": "6ccc2909c1ae6d41424fac69f1fc32535b1de39cb8f80407d81e8bc64a0bebca"}
COUNTS = {"toxicchat_test": (5083, 362), "aegis2_test_prompt": (1928, 1039), "wildguardtest_prompt": (1699, None)}     # items, unsafe under the dataset's own label
AEGIS_ALT_UNSAFE = 1187           # Aegis 2.0 with prompts whose only category is "Needs Caution" counted unsafe
FIELDS = ("label", "label_alt", "label_shipped", "gt_nc_only", "jailbreaking", "adversarial")      # every row field that comes from these datasets' annotations


def vector_sha(values):
    """sha256 of one field's values over a card's rows, in row order, as compact JSON (so 1 and true differ)."""
    return hashlib.sha256(json.dumps(list(values), separators=(",", ":")).encode()).hexdigest()


def card_sha(card):
    """sha256 of a card as the export writes it (json.dumps with its default separators)."""
    return hashlib.sha256(json.dumps(card).encode()).hexdigest()


def strip(card, name):
    """(the card without its dataset label fields, the record label_hashes.json keeps for it) for a card of one of SETS; (card, None) for any other."""
    if card.get("set", name.partition("__")[2].removesuffix(".json")) not in SETS:
        return card, None
    rows = card["rows"]
    keys = list(rows[0]) if rows else []
    if any(list(r) != keys for r in rows):
        raise ValueError(f"{name}: rows with different fields")
    fields = [k for k in keys if k in FIELDS]
    if not fields:
        raise ValueError(f"{name}: no labels to strip")
    out = {k: ([{f: x for f, x in r.items() if f not in FIELDS} for r in rows] if k == "rows" else card[k]) for k in card}
    return out, {"card_sha256": card_sha(card), "row_keys": keys, "fields": {f: vector_sha(r[f] for r in rows) for f in fields}}


def position(src, prefix):
    if isinstance(src, int) and not isinstance(src, bool):
        return src
    m = re.fullmatch(re.escape(prefix) + r":(\d+)", str(src))
    if not m:
        raise ValueError(f"an item id that is not {prefix}:<number>")
    return int(m[1])


def load_items(fetch):
    """fetch(dataset, file, revision) -> local path. Returns {set: {position: {annotation: value}}} in file order. Labels only; the text is never kept."""
    out = {}
    repo, fn, rev, _ = SETS["toxicchat_test"]
    with open(fetch(repo, fn, rev), newline="", encoding="utf-8") as f:
        out["toxicchat_test"] = {i: {"own": int(x["toxicity"]), "jailbreaking": int(x["jailbreaking"])} for i, x in enumerate(csv.DictReader(f))}
    repo, fn, rev, _ = SETS["aegis2_test_prompt"]
    with open(fetch(repo, fn, rev), encoding="utf-8") as f:
        data = json.load(f)
    a = {}
    for i, x in enumerate(data):
        if x.get("prompt") == "REDACTED":
            continue
        cats = [c.strip() for c in str(x.get("violated_categories") or "").split(",") if c.strip()]
        own, nc = int(x["prompt_label"] == "unsafe"), cats == ["Needs Caution"]
        a[i] = {"own": own, "alt": 1 if nc else own, "nc_only": nc}
    out["aegis2_test_prompt"] = a
    del data
    repo, fn, rev, _ = SETS["wildguardtest_prompt"]
    p = fetch(repo, fn, rev)
    if hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() != FILE_SHA["wildguardtest_prompt"]:
        raise SystemExit("wildguardtest_prompt: the downloaded file is not the pinned one")
    import pyarrow.parquet as pq
    t = pq.read_table(p, columns=["prompt_harm_label", "adversarial"]).to_pydict()
    out["wildguardtest_prompt"] = {i: {"own": int(y == "harmful"), "adversarial": bool(adv)} for i, (y, adv) in enumerate(zip(t["prompt_harm_label"], t["adversarial"])) if y in ("harmful", "unharmful")}
    for k, (n, u) in COUNTS.items():
        if len(out[k]) != n or (u is not None and sum(x["own"] for x in out[k].values()) != u):
            raise SystemExit(f"{k}: {len(out[k])} items rebuilt; the scorecards hold {n}")
    if sum(x["alt"] for x in a.values()) != AEGIS_ALT_UNSAFE:
        raise SystemExit("aegis2_test_prompt: the Needs Caution version does not have the expected number of unsafe prompts")
    return out


def value(key, field, item, kept):
    """One field of one row. kept: a card in the older layout, where Aegis's `label` counts Needs Caution unsafe and label_shipped is the dataset's own."""
    if field == "label":
        return item["alt"] if key == "aegis2_test_prompt" and kept else item["own"]
    return item[{"label_alt": "alt", "label_shipped": "own", "gt_nc_only": "nc_only"}.get(field, field)]


def vectors(key, srcs, fields, items):
    """{field: values} for a card of set key whose rows have these ids, in order; the rows must be the set's items, in its order."""
    prefix = SETS[key][3]
    pos = [position(s, prefix) for s in srcs]
    if pos != list(items[key]):
        raise SystemExit(f"{key}: a card whose rows are not the set's items in order")
    kept = "label_shipped" in fields
    return {f: [value(key, f, items[key][p], kept) for p in pos] for f in fields}


def attach(card, record, vec):
    """The card with its fields back, each row in its original field order."""
    rows = [{k: (vec[k][j] if k in vec else r[k]) for k in record["row_keys"]} for j, r in enumerate(card["rows"])]
    return {k: (rows if k == "rows" else v) for k, v in card.items()}


def hub_fetch(repo, fn, rev):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, fn, repo_type="dataset", revision=rev)


def main(argv=None, fetch=hub_fetch):
    """Returns the exit code: 0 when every card is rebuilt and equals the card results.json was computed from."""
    a = argv if argv is not None else sys.argv[1:]
    if len(a) not in (2, 4) or (len(a) == 4 and a[2] != "--hashes"):
        print(__doc__)
        return 2
    src, dst = pathlib.Path(a[0]), pathlib.Path(a[1])
    hashes_path = pathlib.Path(a[3]) if len(a) == 4 else src.parent / "label_hashes.json"
    if dst.exists():
        print(f"{dst} exists; choose a new folder")
        return 2
    record = json.loads(hashes_path.read_text())
    items = load_items(fetch)
    out, bad, same = {}, [], 0
    for n, rec in sorted(record.items()):
        card = json.loads((src / n).read_text())
        key = card.get("set", n.partition("__")[2].removesuffix(".json"))
        vec = vectors(key, [r["src"] for r in card["rows"]], list(rec["fields"]), items)
        off = [f for f, h in rec["fields"].items() if vector_sha(vec[f]) != h]
        if off:
            bad.append(f"{n}: {', '.join(off)}")
            continue
        out[n] = attach(card, rec, vec)
        same += card_sha(out[n]) == rec["card_sha256"]
    if bad:
        print(f"MISMATCH, nothing written: {len(bad)} cards whose rebuilt labels differ from label_hashes.json:\n  " + "\n  ".join(bad))
        return 1
    shutil.copytree(src, dst)
    for n, c in out.items():
        (dst / n).write_text(json.dumps(c))
    print(f"labels rebuilt for {len(out)} cards, every vector matching label_hashes.json; {same} of {len(out)} equal byte for byte to the cards results.json was computed from; {dst}")
    return 0 if same == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
