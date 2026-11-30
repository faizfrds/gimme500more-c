"""Contract 2 (real top-up): write ``data/aug/real_{n}.csv`` from ``pool.csv``.

Usage:
    python -m src.data.real_topup [--sizes 50 150 450 950 1950] [--splits-dir data/splits] [--out-dir data/aug]

Each file holds the first ``n`` Business rows and the first ``n`` Sci/Tech rows of
``pool.csv``, so real_50 is a subset of real_150, and so on. Combined with the 50 per
class already in train.csv this gives 100 / 200 / 500 / 1,000 / 2,000 real examples
per minority class. Columns: ``id,text,label,source`` with ``source = "real"``.
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv


def real_topup(pool: pd.DataFrame, n: int) -> pd.DataFrame:
    """First ``n`` pool rows of each minority class, in pool order, with ``source="real"``."""
    parts = []
    for label in MINORITY_LABELS:
        rows = pool[pool["label"] == label].head(n)
        if len(rows) < n:
            raise ValueError(f"pool has only {len(rows)} rows of class {label}, need {n}")
        parts.append(rows)
    return pd.concat(parts, ignore_index=True).assign(source="real")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None, help="n values (default: config data.extra_sizes)")
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    sizes = args.sizes or cfg["data"]["extra_sizes"]
    pool = read_split_csv(resolve(args.splits_dir or cfg["paths"]["splits_dir"]) / "pool.csv")
    out_dir = resolve(args.out_dir or cfg["paths"]["aug_dir"])

    base = cfg["data"]["minority_train_per_class"]
    for n in sizes:
        df = real_topup(pool, n)
        path = write_aug_csv(df, aug_path(out_dir, "real", n))
        counts = df["label"].value_counts().sort_index().to_dict()
        print(f"  {path.name:<16} {len(df):>5} rows  per class {counts}  -> real per class total {base + n}")


if __name__ == "__main__":
    main()
