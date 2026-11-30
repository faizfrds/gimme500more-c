"""Contract 1: build the fixed train / val / pool / test splits from AG News.

Usage:
    python -m src.data.make_splits [--seed 0] [--config configs/default.yaml] [--out-dir data/splits]

Outputs (all CSV, columns ``id,text,label``; ``id`` is the original dataset index
prefixed with ``train_`` or ``test_``):

* ``train.csv``: 2,000 World, 2,000 Sports, 50 Business, 50 Sci/Tech
* ``val.csv``:   200 per class
* ``pool.csv``:  1,950 more Business and 1,950 more Sci/Tech. Within each class the
  rows are in a fixed random order, so the first k rows of a class form nested
  subsets (the first 50 are inside the first 150, and so on).
* ``test.csv``:  the full official test set (1,900 per class)

train, val and pool are drawn without overlap from the official train split.
Each class is shuffled with its own RNG seeded by ``(seed, label)``, so the output
is the same on every machine for a given seed.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset

from src.utils import LABEL_NAMES, MINORITY_LABELS, SPLIT_COLUMNS, load_config, resolve


def _class_order(labels: np.ndarray, label: int, seed: int) -> np.ndarray:
    """Dataset indices of one class in a fixed random order."""
    idx = np.flatnonzero(labels == label)
    return np.random.default_rng([seed, label]).permutation(idx)


def build_splits(train_df: pd.DataFrame, test_df: pd.DataFrame, seed: int, data_cfg: dict) -> dict[str, pd.DataFrame]:
    """Build the four splits from the official train and test DataFrames.

    Args:
        train_df, test_df: frames with ``text`` and ``label`` columns in original dataset order.
        seed: split seed.
        data_cfg: the ``data`` section of the config.

    Returns:
        Dict mapping split name ("train", "val", "pool", "test") to a DataFrame with SPLIT_COLUMNS.
    """
    minority = set(data_cfg.get("minority_labels", MINORITY_LABELS))
    n_major = data_cfg["majority_train_per_class"]
    n_minor = data_cfg["minority_train_per_class"]
    n_val = data_cfg["val_per_class"]
    n_pool = data_cfg["pool_per_class"]

    train_df = train_df.assign(id="train_" + train_df.index.astype(str))
    test_df = test_df.assign(id="test_" + test_df.index.astype(str))
    labels = train_df["label"].to_numpy()

    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "pool": []}
    for label in range(len(LABEL_NAMES)):
        order = _class_order(labels, label, seed)
        n_tr = n_minor if label in minority else n_major
        need = n_tr + n_val + (n_pool if label in minority else 0)
        if len(order) < need:
            raise ValueError(f"class {label} has {len(order)} rows, need {need}")
        parts["train"].append(order[:n_tr])
        parts["val"].append(order[n_tr:n_tr + n_val])
        if label in minority:
            parts["pool"].append(order[n_tr + n_val:n_tr + n_val + n_pool])

    splits = {name: train_df.iloc[np.concatenate(idx)][SPLIT_COLUMNS].reset_index(drop=True)
              for name, idx in parts.items()}
    splits["test"] = test_df[SPLIT_COLUMNS].reset_index(drop=True)

    # No overlap between train, val and pool.
    ids = [set(splits[n]["id"]) for n in ("train", "val", "pool")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]), "split overlap"
    return splits


def class_counts(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Table of rows per class (rows) and split (columns)."""
    table = pd.DataFrame({
        name: df["label"].value_counts().reindex(range(len(LABEL_NAMES)), fill_value=0)
        for name, df in splits.items()
    })
    table.index = [f"{i} {n}" for i, n in enumerate(LABEL_NAMES)]
    table.loc["total"] = table.sum()
    return table


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> dict[str, pd.DataFrame]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--seed", type=int, default=None, help="split seed (default: config seed, 0)")
    p.add_argument("--out-dir", default=None, help="output dir (default: config paths.splits_dir)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    seed = cfg.get("seed", 0) if args.seed is None else args.seed
    out_dir = resolve(args.out_dir or cfg["paths"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(cfg["data"]["hf_dataset"])
    splits = build_splits(ds["train"].to_pandas(), ds["test"].to_pandas(), seed, cfg["data"])

    print(f"Writing splits (seed={seed}) to {out_dir}")
    for name, df in splits.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"  {path.name:<10} {len(df):>6} rows  md5 {_md5(path)}")

    print("\nClass counts:")
    print(class_counts(splits).to_string())
    return splits


if __name__ == "__main__":
    main()
