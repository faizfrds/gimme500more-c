"""Off-topic checker: ask an LLM which AG News topic each generated snippet belongs to.  OWNER: Person B.

This ONLY produces labels. It never modifies the aug CSVs; filtering happens later in experiments.

Usage:
    python -m src.generate.offtopic --input data/aug/llm_fewshot_500.csv [--model qwen3:8b] [--workers 4]

For each row, the Ollama model (temperature 0, a few tokens) classifies the snippet into exactly one of
World, Sports, Business, Sci/Tech. Answers are parsed leniently ("Science/Technology", "Technology",
"**Business**." ...); anything unparseable, or naming more than one category, becomes ``unknown``.

Output ``data/aug/offtopic/{input_stem}_labels.csv`` with columns
``id,intended_label,predicted_label,keep``: both label columns use the category NAMES, and
``keep`` is True when the prediction equals the intended label.

* Resumable: rows are appended and flushed as they finish; ids already in the output are skipped.
* Each call is retried 3 times. A row that still fails is NOT written (so a rerun retries it) and is
  counted in the final message.
* At the end prints per-class flagged percentage and an intended-vs-predicted confusion matrix
  over the whole output file.
* The default model is ``generate.model`` from the config (spec suggests qwen2.5:7b-instruct; pass
  ``--model qwen2.5:7b-instruct`` if it is pulled). A different model than the generator is a less
  biased judge, e.g. ``--model llama3``.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import pandas as pd

from src.generate.generate import check_ollama, chat
from src.utils import LABEL_NAMES, load_config, read_split_csv, resolve

CATEGORIES = LABEL_NAMES                      # ["World", "Sports", "Business", "Sci/Tech"]
OUT_COLUMNS = ["id", "intended_label", "predicted_label", "keep"]
UNKNOWN = "unknown"

SYSTEM = (
    "You are a news topic classifier. Classify the news snippet into exactly one of these four categories:\n"
    "World (politics, conflicts, international affairs), Sports, Business (companies, markets, economy), "
    "Sci/Tech (science and technology).\n"
    "Answer with only the category name and nothing else."
)

_KEYWORD_RE = re.compile(r"sci\s*[/\-]?\s*tech|science|technology|tech|world|sports?|business", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_category(answer: str) -> str:
    """Map a model reply to one of CATEGORIES, or ``"unknown"``.

    Accepts Science/Technology, Technology, Tech and Sci-Tech for Sci/Tech, and Sport for Sports.
    If the reply mentions more than one distinct category, or none, returns ``"unknown"``.
    """
    found = set()
    for m in _KEYWORD_RE.finditer(_THINK_RE.sub("", answer or "")):
        w = m.group(0).lower()
        if w.startswith("sport"):
            found.add("Sports")
        elif w == "world":
            found.add("World")
        elif w == "business":
            found.add("Business")
        else:                                  # sci/tech, sci-tech, science, technology, tech
            found.add("Sci/Tech")
    return found.pop() if len(found) == 1 else UNKNOWN


def classify(client: Callable[[list[dict]], str], text: str, retries: int = 3, backoff: float = 1.0) -> str:
    """Classify one snippet. ``client`` maps chat messages to the reply text (raises on failure).

    Retries up to ``retries`` times with exponential backoff, then re-raises the last error.
    """
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"News snippet:\n{text}\n\nCategory:"}]
    for attempt in range(retries):
        try:
            return parse_category(client(messages))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(backoff * 2 ** attempt)
    raise AssertionError("unreachable")


def run(df: pd.DataFrame, out_path: Path, client: Callable[[list[dict]], str], workers: int = 4,
        retries: int = 3, backoff: float = 1.0) -> tuple[int, int]:
    """Label every row of ``df`` (columns id,text,label) not already in ``out_path``.

    Returns (rows written this call, rows that failed after all retries).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out_path, dtype=str, keep_default_na=False)["id"]) if out_path.exists() else set()
    todo = df[~df["id"].isin(done)]
    new_file = not out_path.exists() or out_path.stat().st_size == 0
    n_ok = n_fail = 0
    t0 = time.time()
    with open(out_path, "a", newline="") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        w = csv.writer(f)
        if new_file:
            w.writerow(OUT_COLUMNS)
        futures = {pool.submit(classify, client, r.text, retries, backoff): r for r in todo.itertuples()}
        for fut in as_completed(futures):
            r = futures[fut]
            try:
                pred = fut.result()
            except Exception as e:
                n_fail += 1
                print(f"  [failed after {retries} tries] {r.id}: {e}", file=sys.stderr)
                continue
            intended = CATEGORIES[int(r.label)]
            w.writerow([r.id, intended, pred, pred == intended])
            f.flush()
            n_ok += 1
            if n_ok % 100 == 0:
                print(f"  {n_ok}/{len(todo)} labelled ({n_ok / (time.time() - t0) * 60:.0f}/min)", flush=True)
    return n_ok, n_fail


def summarize(labels: pd.DataFrame) -> str:
    """Per-class flagged percentage and the intended-vs-predicted confusion matrix, as text."""
    labels = labels.assign(keep=labels["keep"].astype(str) == "True")
    lines = ["Flagged (predicted != intended):"]
    for name, g in labels.groupby("intended_label"):
        lines.append(f"  {name:<9} {int((~g['keep']).sum()):>4} / {len(g):<4} = {100 * (~g['keep']).mean():5.1f}%")
    lines.append(f"  {'all':<9} {int((~labels['keep']).sum()):>4} / {len(labels):<4} = {100 * (~labels['keep']).mean():5.1f}%")
    cm = pd.crosstab(labels["intended_label"], labels["predicted_label"])
    cm = cm.reindex(columns=CATEGORIES + [UNKNOWN], fill_value=0).reindex(index=CATEGORIES, fill_value=0)
    cm = cm.loc[(cm.sum(axis=1) > 0)]
    lines += ["", "Confusion matrix (rows = intended, columns = predicted):", cm.to_string()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="Contract 2 CSV (id,text,label,source)")
    p.add_argument("--model", default=None, help="Ollama model (default: config generate.model)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)

    full_cfg = load_config(args.config)
    cfg = full_cfg["generate"]
    model = args.model or cfg["model"]
    check_ollama(model, cfg)
    judge_cfg = {**cfg, "temperature": 0.0, "top_p": 1.0, "max_new_tokens": 16}
    client = lambda messages: chat(model, messages, judge_cfg, seed=0)

    in_path = Path(args.input) if Path(args.input).is_absolute() else resolve(args.input)
    df = read_split_csv(in_path)
    out_path = resolve(full_cfg["paths"]["aug_dir"]) / "offtopic" / f"{in_path.stem}_labels.csv"
    print(f"Classifying {len(df)} rows from {in_path.name} with {model} -> {out_path}")
    n_ok, n_fail = run(df, out_path, client, workers=args.workers)
    print(f"Labelled {n_ok} new rows" + (f"; {n_fail} FAILED (rerun to retry them)" if n_fail else "") + "\n")
    print(summarize(pd.read_csv(out_path, dtype=str, keep_default_na=False)))


if __name__ == "__main__":
    main()
