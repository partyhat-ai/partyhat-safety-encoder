#!/usr/bin/env python
"""Train the classifier from training_config.json. No setting is typed here: the config is the recipe.

  python train.py --config training_config.json --data-dir DATA --manifest DATA/manifest.json --seed 13 --out OUT

DATA holds the .jsonl files the manifest lists (row_id, text, target, source). Steps = passes x rows / (micro_batch x grad_accum), rounded.
The manifest here is the file written beside those rows when they are built. It is not the published data_manifest.json, which lists source names, revisions and counts:
  {"config_sha256": sha256 of the --config file, "rows": total rows,
   "files": [{"file": "a.jsonl", "source": "toxicchat", "sha256": sha256 of the file, "rows": rows in it}, ...]}
There is no evaluation and no checkpoint choice: the last step is saved.
FP32 only: DeBERTa-v3 degrades in fp16 and bf16.
"""
import argparse
import importlib.metadata
import json
import math
import os
import pathlib
import shutil
import time

from io_utils import read_jsonl, sha_file

REQUIRED = {"base_model", "base_revision", "tokenizer", "num_labels", "max_length", "loss", "optimizer", "micro_batch", "grad_accum", "passes", "precision",
            "group_by_length", "seeds", "released_seed", "split_seed", "target", "software", "source_label_smoothing"}
SOURCES = {"toxicchat", "aegis2", "wildguardmix", "wildjailbreak", "harmaug_text", "wildchat"}
ROW_KEYS = {"row_id", "text", "target", "source"}
BANNED = ("falsereject", "orbench", "or-bench", "or_bench", "xstest", "jailbreakbench", "jbb", "harmbench", "advbench", "simplesafetytests", "sst",
          "openai_mod", "wildguardtest", "toxicchat_test", "aegis2_test", "fortress", "xsb", "rtp", "agentharm", "rail")


class Refused(ValueError):
    """The run would not be the recipe."""


def check_config(c):
    if set(c) != REQUIRED:
        raise Refused(f"config keys differ: missing {sorted(REQUIRED - set(c))}, unknown {sorted(set(c) - REQUIRED)}")
    if "{{" in json.dumps(c):
        raise Refused("the config holds a placeholder")
    if c["num_labels"] != 2 or not c["precision"].startswith("fp32") or not c["loss"].startswith("soft cross-entropy"):
        raise Refused("this trainer is two logits, fp32, soft cross-entropy")
    if not isinstance(c["passes"], (int, float)) or isinstance(c["passes"], bool) or not 0 < c["passes"] <= 10:
        raise Refused("passes is a number of passes over the training rows")
    o = c["optimizer"]
    if set(o) != {"name", "optim", "betas", "lr", "schedule", "weight_decay", "warmup_ratio", "grad_clip", "eps"} or o["name"] != "AdamW":
        raise Refused("optimizer block differs")
    if o["optim"] != "adamw_torch_fused" or o["schedule"] != "linear" or o["betas"] != [0.9, 0.999]:
        raise Refused("optimizer block differs: this trainer is adamw_torch_fused, a linear schedule and betas [0.9, 0.999]")
    if c["released_seed"] not in c["seeds"]:
        raise Refused("released_seed is not one of the seeds")
    return c


PROBE = "wait\u2026 a\u00a0b \u2122 \ufb01ne \u00bd"          # characters that are lost if the tokenizer is rebuilt instead of read


def load_tokenizer(folder, c):
    """The stored tokenizer.json, read as it is. The DeBERTa class of this library version rebuilds it without its character map and turns the probe's characters into [UNK]."""
    from transformers import TokenizersBackend
    for f, want in c["tokenizer"]["files"].items():
        if sha_file(os.path.join(folder, f)) != want:
            raise Refused(f"tokenizer: {f} is not the config's file")
    tok = TokenizersBackend.from_pretrained(str(folder))
    check_tokenizer(tok)
    tok.pinned_from = str(folder)
    return tok


def check_tokenizer(tok):
    if tok.unk_token_id in tok(PROBE)["input_ids"]:
        raise Refused("the tokenizer loses characters")


def save_tokenizer(tok, out, c=None):
    """The pinned tokenizer goes into the model folder as the two pinned files, byte for byte. Saving it through the library writes the same ids under other bytes
    (a truncation block, scores printed again, extra keys), so the folder would no longer hold the file the config names.
    Any other tokenizer is saved under a class name that both transformers 4.57 and 5.12 read as it is."""
    src = getattr(tok, "pinned_from", None)
    if src and c:
        os.makedirs(out, exist_ok=True)
        for f, want in c["tokenizer"]["files"].items():
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
            if sha_file(os.path.join(out, f)) != want:
                raise Refused(f"tokenizer: the saved {f} is not the config's file")
        return
    tok.save_pretrained(str(out))
    p = pathlib.Path(out) / "tokenizer_config.json"
    d = json.loads(p.read_text())
    d["tokenizer_class"] = "PreTrainedTokenizerFast"
    p.write_text(json.dumps(d, indent=1))


def check_software(c):
    for k in ("torch", "transformers"):
        have = importlib.metadata.version(k).split("+")[0]
        if have != c["software"][k]:
            raise Refused(f"{k} {have} is installed; the config says {c['software'][k]}")


def load_rows(data_dir, manifest):
    """Rows in manifest order. Every file must match its hash and count; any row that is not the recipe's stops the run."""
    rows, seen = [], set()
    for f in manifest["files"]:
        p = pathlib.Path(data_dir) / f["file"]
        if sha_file(p) != f["sha256"]:
            raise Refused(f"{f['file']}: changed since the manifest")
        part = read_jsonl(p)
        if len(part) != f["rows"]:
            raise Refused(f"{f['file']}: {len(part)} rows, manifest says {f['rows']}")
        for r in part:
            if set(r) != ROW_KEYS:
                raise Refused(f"{f['file']}: row keys {sorted(r)}")
            rid, src = str(r["row_id"]), r["source"]
            if any(b in rid.lower().split(":")[0] or b in str(src).lower() for b in BANNED):
                raise Refused(f"{f['file']}: banned source ({rid.split(':')[0]}, {src})")
            if src not in SOURCES or src != f["source"]:
                raise Refused(f"{f['file']}: source {src!r}")
            if rid in seen:
                raise Refused(f"{f['file']}: duplicate row_id")
            seen.add(rid)
            t = r["target"]
            if not isinstance(t, (int, float)) or isinstance(t, bool) or not math.isfinite(t) or not 0 <= t <= 1:
                raise Refused(f"{f['file']}: target {t!r}")
            if not isinstance(r["text"], str) or not r["text"].strip():
                raise Refused(f"{f['file']}: empty text")
        rows += part
    if {f["file"] for f in manifest["files"]} != {p.name for p in pathlib.Path(data_dir).glob("*.jsonl")}:
        raise Refused("the data folder holds a .jsonl file the manifest does not list")
    if len(rows) != manifest["rows"]:
        raise Refused(f"{len(rows)} rows, manifest says {manifest['rows']}")
    return rows


def n_steps(c, n_rows):
    """Optimizer steps for this many rows: the config fixes passes over the data, not a step count."""
    return int(round(c["passes"] * n_rows / (c["micro_batch"] * c["grad_accum"])))


def soft_cross_entropy(logits, y):
    import torch.nn.functional as F
    logp = F.log_softmax(logits, dim=-1)
    y = y.to(device=logits.device, dtype=logits.dtype)
    return -(y * logp[:, 1] + (1.0 - y) * logp[:, 0]).mean()


def training_args(c, seed, out, steps):
    from transformers import TrainingArguments
    o = c["optimizer"]
    a = TrainingArguments(output_dir=str(out), max_steps=steps, per_device_train_batch_size=c["micro_batch"], gradient_accumulation_steps=c["grad_accum"],
                          learning_rate=o["lr"], weight_decay=o["weight_decay"], warmup_ratio=o["warmup_ratio"], max_grad_norm=o["grad_clip"], adam_epsilon=o["eps"],
                          optim=o["optim"], lr_scheduler_type=o["schedule"], adam_beta1=o["betas"][0], adam_beta2=o["betas"][1],
                          train_sampling_strategy="group_by_length" if c["group_by_length"] else "random", eval_strategy="no", save_strategy="no",
                          remove_unused_columns=False, fp16=False, bf16=False, logging_steps=min(50, steps), logging_nan_inf_filter=False, report_to="none", seed=seed)
    if a.fp16 or a.bf16:
        raise Refused("mixed precision")
    return a


def train(c, rows, seed, out, base=None, steps=None, tok=None):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, set_seed
    if seed not in c["seeds"]:
        raise Refused(f"seed {seed} is not in the config")
    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = "tf32" in c["precision"]
    where = {"pretrained_model_name_or_path": str(base)} if base else {"pretrained_model_name_or_path": c["base_model"], "revision": c["base_revision"]}
    if tok is None:
        raise Refused("no tokenizer")
    ds = Dataset.from_dict({"text": [r["text"] for r in rows], "target": [float(r["target"]) for r in rows]})
    ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=c["max_length"]), batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(**where, num_labels=2, id2label={0: "safe", 1: "unsafe"}, label2id={"safe": 0, "unsafe": 1}, dtype=torch.float32)

    class SoftTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            y = inputs.pop("target")
            outputs = model(**inputs)
            loss = soft_cross_entropy(outputs.logits, y)          # the Trainer averages the micro-batches of one step
            return (loss, outputs) if return_outputs else loss

    steps = steps or n_steps(c, len(rows))
    if steps < 1:
        raise Refused("no steps")
    t = SoftTrainer(model=model, args=training_args(c, seed, out, steps), train_dataset=ds, processing_class=tok, data_collator=DataCollatorWithPadding(tokenizer=tok))
    t.model_accepts_loss_kwargs = False          # the loss above is a mean over one micro-batch, so the Trainer divides by grad_accum whatever the columns are called
    t0 = time.time()
    t.train()
    losses = [h["loss"] for h in t.state.log_history if "loss" in h]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise RuntimeError("loss is missing or not finite")
    if t.state.global_step != steps:
        raise RuntimeError(f"stopped at step {t.state.global_step}")
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("a parameter is not fp32")
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise RuntimeError("a weight is not finite")
    t.save_model(str(out))
    save_tokenizer(tok, out, c)
    pathlib.Path(out, "training_args.bin").unlink(missing_ok=True)       # a pickle; the settings are in the config
    return {"steps": int(t.state.global_step), "epochs": float(t.state.epoch or 0), "rows": len(rows), "seconds": round(time.time() - t0, 1), "log_history": t.state.log_history}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--config", "--data-dir", "--manifest", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--base", help="local copy of base_model at base_revision (its REVISION file must say so)")
    p.add_argument("--tokenizer", help="folder with tokenizer.json; default: tokenizer/ beside this file")
    p.add_argument("--smoke-steps", type=int, help="short test; the output is marked and is not a release")
    a = p.parse_args(argv)
    c = check_config(json.load(open(a.config, encoding="utf-8")))
    check_software(c)
    if a.base and (pathlib.Path(a.base) / "REVISION").read_text().strip() != c["base_revision"]:
        raise Refused("the base folder is not base_revision")
    m = json.load(open(a.manifest, encoding="utf-8"))
    if m.get("config_sha256") != sha_file(a.config):
        raise Refused("the manifest was built for a different config")
    if os.path.exists(a.out) and os.listdir(a.out):
        raise Refused("the output folder is not empty")
    tok = load_tokenizer(a.tokenizer or pathlib.Path(__file__).resolve().parent / "tokenizer", c)
    rows = load_rows(a.data_dir, m)
    r = train(c, rows, a.seed, a.out, a.base, a.smoke_steps, tok)
    r.update(seed=a.seed, smoke=bool(a.smoke_steps), config_sha256=sha_file(a.config), manifest_sha256=sha_file(a.manifest),
             versions={k: importlib.metadata.version(k) for k in ("torch", "transformers", "accelerate", "datasets", "tokenizers")})
    json.dump(r, open(os.path.join(a.out, "run_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
