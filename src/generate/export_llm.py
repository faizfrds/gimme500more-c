"""Export a raw generation file under its own method name (for generators other than qwen3:8b).  OWNER: Person B.

``src.generate.generate`` always finalizes to ``data/aug/llm_{mode}_{n}.csv``, which would overwrite the
committed qwen3:8b files. For another model, generate with ``--tag <name>_ --no-finalize`` and export here:

    python -m src.generate.generate --mode fewshot --per-class 500 --model llama3 --tag llama3_ --no-finalize
    python -m src.generate.export_llm --raw data/generated/llama3_llm_fewshot_raw.csv --method llm_fewshot_llama3

Writes nested Contract 2 files ``data/aug/{method}_{n}.csv`` (first n rows per class, n in --sizes that fit)
and ``data/aug/{method}_pool_meta.csv`` (``id,label,req_idx,prompt_example_ids``, same format as the qwen one).
Ids and ``source`` are renamed to the method so they cannot be confused with the qwen rows.
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.generate.generate import _k_of, read_raw
from src.utils import MINORITY_LABELS, aug_path, load_config, resolve, write_aug_csv


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", required=True, help="raw file from generate.py --no-finalize")
    p.add_argument("--method", required=True, help="e.g. llm_fewshot_llama3 (must not be llm_fewshot/llm_zeroshot)")
    p.add_argument("--sizes", type=int, nargs="+", default=[50, 150, 450, 500])
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    if args.method in ("llm_fewshot", "llm_zeroshot"):
        raise SystemExit("Refusing to overwrite the committed qwen3:8b files; pick a new method name.")

    cfg = load_config(args.config)
    raw = read_raw(resolve(args.raw))
    if raw.empty:
        raise SystemExit(f"No rows in {args.raw}")
    raw["label"] = raw["label"].astype(int)
    raw["req_idx"] = raw["id"].map(_k_of)
    raw = raw.sort_values(["label", "req_idx"]).reset_index(drop=True)
    raw["id"] = [f"{args.method}_{l}_{k}" for l, k in zip(raw["label"], raw["req_idx"])]
    raw["source"] = args.method
    print(f"{args.raw}: models {sorted(raw['model'].unique())}, "
          f"rows per class {raw['label'].value_counts().sort_index().to_dict()}")

    avail = int(raw["label"].value_counts().reindex(MINORITY_LABELS, fill_value=0).min())
    aug_dir = resolve(cfg["paths"]["aug_dir"])
    for n in sorted(s for s in args.sizes if s <= avail):
        part = pd.concat([raw[raw["label"] == l].head(n) for l in MINORITY_LABELS], ignore_index=True)
        print(f"  wrote {write_aug_csv(part, aug_path(aug_dir, args.method, n))}")
    skipped = [s for s in args.sizes if s > avail]
    if skipped:
        print(f"  (sizes {skipped} not written: only {avail} rows per class)")

    meta = pd.concat([raw[raw["label"] == l].head(avail) for l in MINORITY_LABELS], ignore_index=True)
    meta_path = aug_dir / f"{args.method}_pool_meta.csv"
    meta[["id", "label", "req_idx", "prompt_example_ids"]].to_csv(meta_path, index=False)
    print(f"  wrote {meta_path}")


if __name__ == "__main__":
    main()
