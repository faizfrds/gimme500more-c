"""LLM data generation with Ollama: write ``data/aug/llm_{mode}_{n}.csv``.  OWNER: Person B.

Needs a running Ollama server (``ollama serve``, or the desktop app) and the model pulled
(``ollama pull qwen3:8b``). Nothing to pip install beyond requirements.txt.

Usage:
    python -m src.generate.generate --mode fewshot --per-class 500       # the real run
    python -m src.generate.generate --mode zeroshot --per-class 500
    python -m src.generate.generate --mode fewshot --sample              # 10 per class sample file
    python -m src.generate.generate --mode fewshot --per-class 5 --tag _try --no-finalize   # prompt check

* Model: ``generate.model`` in the config (``--model`` overrides). Recorded in the raw file.
* Few-shot shows 5 rotating real examples of the class from ``data/splits/train.csv``.
* Classes are interleaved (Business, Sci/Tech, Business, ...), so a crash leaves both balanced.
* **Crash-safe and resumable:** every snippet is appended to
  ``{raw_dir}/llm_{mode}_raw.csv`` (columns ``id,text,label,source,prompt_example_ids,model``)
  and flushed immediately. Failed requests are retried, then skipped, and the run keeps going.
  Rerunning the same command continues from what is already in the raw file.
* Final output (Contract 2): ``data/aug/llm_{mode}_{n}.csv`` with columns ``id,text,label,source``,
  ``source = "llm_zeroshot" | "llm_fewshot"``, ``id = "llm_{mode}_{label}_{k}"``, exactly ``n``
  rows per minority class (labels 2 and 3), for each n in ``data.extra_sizes`` that fits plus the
  full per-class count. Files are nested (first n per class), like the real top-up.
* ``--sample`` writes ``data/aug/_sample_llm_{mode}_10.csv`` instead (the leading underscore keeps it
  from being mistaken for, or globbed with, real ``llm_*`` data).
* Only minimal cleaning happens here (format check, length, exact duplicates). Filtering for quality
  is Person C's job (``src.quality.filters``).
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from src.generate.prompts import few_shot_prompt, rotating_examples, zero_shot_prompt
from src.utils import (AUG_COLUMNS, LABEL_NAMES, MINORITY_LABELS, aug_path, load_config,
                       read_split_csv, resolve, write_aug_csv)

RAW_COLUMNS = ["id", "text", "label", "source", "prompt_example_ids", "model"]
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_HEAD_RE = re.compile(r"^\W*HEADLINE\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_BODY_RE = re.compile(r"^\W*BODY\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE | re.DOTALL)


# --------------------------------------------------------------------------- Ollama

def check_ollama(model: str, cfg: dict) -> None:
    """Exit with a helpful message if the server is down or the model is not pulled."""
    host = cfg["ollama_host"]
    try:
        tags = requests.get(f"{host}/api/tags", timeout=10).json()
    except Exception as e:
        sys.exit(f"Cannot reach Ollama at {host} ({e}).\nStart it with `ollama serve` (or open the app).")
    names = {m["name"] for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        sys.exit(f"Model '{model}' is not pulled. Run: ollama pull {model}\nPulled models: {sorted(names)}")


def chat(model: str, messages: list[dict], cfg: dict, seed: int) -> str:
    """One Ollama chat completion; returns the raw message text. Raises on HTTP/connection errors."""
    body = {
        "model": model, "messages": messages, "stream": False,
        "think": bool(cfg.get("think", False)),
        "options": {"temperature": cfg["temperature"], "top_p": cfg["top_p"],
                    "num_predict": cfg["max_new_tokens"], "seed": seed},
    }
    r = requests.post(f"{cfg['ollama_host']}/api/chat", json=body, timeout=cfg["request_timeout_sec"])
    r.raise_for_status()
    return r.json()["message"]["content"]


# --------------------------------------------------------------------------- cleaning

def parse_snippet(raw: str, min_words: int = 12, max_words: int = 120) -> str | None:
    """Turn a model reply into one clean line ``"{headline} {body}"``, or None if it is unusable.

    Expects the ``HEADLINE: ... / BODY: ...`` format from ``src.generate.prompts``. Strips thinking
    blocks, quotes and markdown asterisks, joins to one line, and enforces a word-count range.
    """
    text = _THINK_RE.sub("", raw).replace("**", "").strip()
    head, body = _HEAD_RE.search(text), _BODY_RE.search(text)
    if not head or not body or body.start() < head.start():
        return None
    headline = head.group(1).strip(" \"'“”")
    body_text = " ".join(body.group(1).split()).strip(" \"'“”")
    out = f"{headline.rstrip()} {body_text}".strip()
    n_words = len(out.split())
    if not headline or not body_text or not (min_words <= n_words <= max_words):
        return None
    return out


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


# --------------------------------------------------------------------------- prompts

def build_prompt(mode: str, label: int, k: int, real_texts: list[str], cfg: dict) -> tuple[list[dict], list[int]]:
    """Prompt number ``k`` for one class.

    Args:
        mode: "zeroshot" or "fewshot".
        label: 2 (Business) or 3 (Sci/Tech).
        k: prompt index (rotates the topic hint and, for few-shot, the shown examples).
        real_texts: the real train.csv texts of this class (50).
        cfg: the ``generate`` config section.

    Returns:
        (chat messages, positions of the real examples shown in the prompt; empty for zero-shot).
    """
    name = LABEL_NAMES[label]
    if mode == "zeroshot":
        return zero_shot_prompt(name, variant=k), []
    n = cfg["n_fewshot_examples"]
    shown = rotating_examples(list(range(len(real_texts))), n, k)
    return few_shot_prompt(name, [real_texts[i] for i in shown], variant=k), shown


# --------------------------------------------------------------------------- raw file

def read_raw(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=RAW_COLUMNS)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _k_of(row_id: str) -> int:
    return int(row_id.rsplit("_", 1)[1])


# --------------------------------------------------------------------------- main loop

def generate_mode(mode: str, per_class: int, model: str, train: pd.DataFrame, cfg: dict,
                  raw_path: Path, seed: int = 0) -> pd.DataFrame:
    """Generate until each minority class has ``per_class`` rows in ``raw_path``; return the raw frame.

    Appends each accepted snippet to ``raw_path`` immediately. Resumes from existing rows. A prompt
    that fails ``max_retries`` times (errors or unusable output) is skipped and the loop moves on;
    a class gives up after ``attempts_factor * per_class`` prompts.
    """
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_raw(raw_path)
    reals = {lab: train[train["label"] == lab]["text"].tolist() for lab in MINORITY_LABELS}
    good = {lab: int((existing["label"] == str(lab)).sum()) for lab in MINORITY_LABELS}
    next_k = {lab: (max((_k_of(i) for i in existing[existing["label"] == str(lab)]["id"]), default=-1) + 1)
              for lab in MINORITY_LABELS}
    seen = {_norm(t) for t in existing["text"]}
    max_attempts = int(per_class * cfg["attempts_factor"])
    attempts = {lab: next_k[lab] for lab in MINORITY_LABELS}
    source = f"llm_{mode}"
    consecutive_fail, t0, n_new = 0, time.time(), 0

    new_file = not raw_path.exists() or raw_path.stat().st_size == 0
    with open(raw_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(RAW_COLUMNS)
            f.flush()
        while any(good[l] < per_class and attempts[l] < max_attempts for l in MINORITY_LABELS):
            for lab in MINORITY_LABELS:                          # interleave the classes
                if good[lab] >= per_class or attempts[lab] >= max_attempts:
                    continue
                k = next_k[lab]
                next_k[lab] += 1
                attempts[lab] += 1
                messages, shown = build_prompt(mode, lab, k, reals[lab], cfg)
                text = None
                for attempt in range(cfg["max_retries"]):
                    try:
                        text = parse_snippet(chat(model, messages, cfg, seed * 10_000_000 + lab * 1_000_000 + k
                                                  + attempt * 100_000_000),
                                             cfg["min_words"], cfg["max_words"])
                        if text is not None:
                            break
                        print(f"  [unusable output] class {lab} k={k} try {attempt + 1}", file=sys.stderr)
                    except Exception as e:                       # server hiccup: back off and retry
                        print(f"  [error] class {lab} k={k} try {attempt + 1}: {e}", file=sys.stderr)
                        time.sleep(2 ** (attempt + 1))
                if text is None or _norm(text) in seen:
                    consecutive_fail += 1
                    if text is not None:
                        print(f"  [duplicate] class {lab} k={k} skipped", file=sys.stderr)
                    if consecutive_fail >= 20:                   # probably the server is down: wait it out
                        print("  20 failures in a row; sleeping 60s", file=sys.stderr)
                        time.sleep(60)
                        consecutive_fail = 0
                    continue
                consecutive_fail = 0
                seen.add(_norm(text))
                w.writerow([f"{source}_{lab}_{k}", text, lab, source,
                            ";".join(train[train["label"] == lab].iloc[i]["id"] for i in shown), model])
                f.flush()
                good[lab] += 1
                n_new += 1
                if n_new % 10 == 0:
                    done = sum(good.values())
                    rate = n_new / (time.time() - t0)
                    left = (per_class * len(MINORITY_LABELS) - done) / rate if rate else 0
                    print(f"[{mode}] {done}/{per_class * len(MINORITY_LABELS)} rows "
                          f"({rate * 60:.1f}/min, ~{left / 60:.0f} min left)", flush=True)
    short = {LABEL_NAMES[l]: good[l] for l in MINORITY_LABELS if good[l] < per_class}
    if short:
        print(f"WARNING: stopped short of {per_class} per class: {short}", file=sys.stderr)
    return read_raw(raw_path)


def to_contract2(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw rows -> Contract 2 columns (id,text,label,source), ordered by (label, k)."""
    df = raw[AUG_COLUMNS].copy()
    df["label"] = df["label"].astype(int)
    df["_k"] = df["id"].map(_k_of)
    return df.sort_values(["label", "_k"]).drop(columns="_k").reset_index(drop=True)


def write_nested_sizes(df: pd.DataFrame, mode: str, sizes: list[int], aug_dir: str | Path) -> list[Path]:
    """Write ``llm_{mode}_{n}.csv`` for each n in ``sizes`` (first n rows per class of ``df``).

    Sizes larger than the smaller class's row count are skipped; the full per-class count is
    always written as well (e.g. 500). Returns the paths written.
    """
    avail = int(df["label"].value_counts().reindex(MINORITY_LABELS, fill_value=0).min())
    todo = sorted({s for s in sizes if s <= avail} | ({avail} if avail > 0 else set()))
    paths = []
    for n in todo:
        part = pd.concat([df[df["label"] == lab].head(n) for lab in MINORITY_LABELS], ignore_index=True)
        paths.append(write_aug_csv(part, aug_path(aug_dir, f"llm_{mode}", n)))
    skipped = [s for s in sizes if s > avail]
    if skipped:
        print(f"  (sizes {skipped} not written: only {avail} usable rows per class)")
    return paths


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", required=True, choices=["zeroshot", "fewshot"])
    p.add_argument("--per-class", type=int, default=500, help="snippets per minority class")
    p.add_argument("--sample", action="store_true", help="10 per class -> data/aug/_sample_llm_{mode}_10.csv")
    p.add_argument("--model", default=None, help="Ollama model name (default: config generate.model)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--config", default=None)
    p.add_argument("--tag", default="", help="suffix for the raw file name (keeps test runs separate)")
    p.add_argument("--no-finalize", action="store_true", help="only write the raw file")
    args = p.parse_args(argv)

    full_cfg = load_config(args.config)
    cfg = full_cfg["generate"]
    model = args.model or cfg["model"]
    per_class = 10 if args.sample else args.per_class
    tag = "_sample_" if args.sample else args.tag
    check_ollama(model, cfg)

    train = read_split_csv(resolve(full_cfg["paths"]["splits_dir"]) / "train.csv")
    raw_path = resolve(cfg["raw_dir"]) / f"{tag}llm_{args.mode}_raw.csv"
    print(f"Generating {per_class} per class ({args.mode}) with {model} -> {raw_path}")
    raw = generate_mode(args.mode, per_class, model, train, cfg, raw_path, args.seed)
    if args.no_finalize or raw.empty:
        print(raw[["id", "text"]].to_string(max_colwidth=160) if len(raw) <= 12 else f"{len(raw)} rows in raw file")
        return

    df = to_contract2(raw)
    aug_dir = resolve(full_cfg["paths"]["aug_dir"])
    if args.sample:
        df = pd.concat([df[df["label"] == lab].head(10) for lab in MINORITY_LABELS], ignore_index=True)
        paths = [write_aug_csv(df, aug_dir / f"_sample_llm_{args.mode}_10.csv")]
    else:
        paths = write_nested_sizes(df, args.mode, full_cfg["data"]["extra_sizes"], aug_dir)
    for path in paths:
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
