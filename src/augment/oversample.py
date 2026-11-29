"""Contract 2 (oversampling baseline): write ``data/aug/oversample_{n}.csv``.

Usage:
    python -m src.augment.oversample [--sizes 50 150 450 950 1950] [--seed 0]

For each minority class, duplicates the 50 real training examples from ``train.csv``
until there are ``n`` extra rows: every example is copied ``n // 50`` times and a
random subset of ``n % 50`` gets one more copy, so copies are spread as evenly as possible.
Columns: ``id,text,label,source`` with ``source = "oversample"`` and
``id = "{original_id}_os{k}"`` (k-th copy of that example).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv


def oversample(train: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    """Return ``n`` duplicated rows per minority class (see module docstring)."""
    rng = np.random.default_rng([seed, n])
    parts = []
    for label in MINORITY_LABELS:
        base = train[train["label"] == label].reset_index(drop=True)
        reps, rem = divmod(n, len(base))
        counts = np.full(len(base), reps)
        counts[rng.choice(len(base), size=rem, replace=False)] += 1
        for i, c in enumerate(counts):
            row = base.iloc[i]
            parts.extend({"id": f"{row['id']}_os{k}", "text": row["text"], "label": label}
                         for k in range(c))
    return pd.DataFrame(parts).assign(source="oversample")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    train = read_split_csv(resolve(args.splits_dir or cfg["paths"]["splits_dir"]) / "train.csv")
    out_dir = resolve(args.out_dir or cfg["paths"]["aug_dir"])
    for n in args.sizes or cfg["data"]["extra_sizes"]:
        path = write_aug_csv(oversample(train, n, args.seed), aug_path(out_dir, "oversample", n))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
