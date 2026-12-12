"""Contract 2 (EDA baseline): write ``data/aug/eda_{n}.csv``.  OWNER: Person C.

Usage:
    python -m src.augment.eda [--sizes 50 150 450 950 1950] [--seed 0]

Easy Data Augmentation (Wei & Zou, 2019), implemented directly with NLTK WordNet:
synonym replacement, random insertion, random swap, random deletion. As in the paper,
each variant applies ONE randomly chosen operation; rates come from ``augment.eda``.
Source texts are the 50 real training examples per minority class; the n outputs are
spread evenly over the sources. Requires ``python -m nltk.downloader wordnet omw-1.4``.
"""
from __future__ import annotations

import argparse
import random
import re

import numpy as np
import pandas as pd

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv

STOP = set("a an the of to in on for and or but is are was were be been by with at from as it its this that "
           "these those he she they we you i his her their our said says has have had will would".split())


def _synonyms(word: str) -> list[str]:
    from nltk.corpus import wordnet
    out = []
    for syn in wordnet.synsets(word):
        for lem in syn.lemmas():
            w = lem.name().replace("_", " ").replace("-", " ")
            if w.lower() != word.lower() and re.fullmatch(r"[A-Za-z ]+", w) and w not in out:
                out.append(w)
    return out


def _sr(words, n, rng):
    words = list(words)
    cands = [i for i, w in enumerate(words) if w.lower() not in STOP and w.isalpha()]
    rng.shuffle(cands)
    done = 0
    for i in cands:
        syns = _synonyms(words[i])
        if syns:
            words[i] = rng.choice(syns)
            done += 1
        if done >= n:
            break
    return words


def _ri(words, n, rng):
    words = list(words)
    for _ in range(n):
        for _ in range(10):
            w = rng.choice(words) if words else ""
            syns = _synonyms(w) if w.isalpha() else []
            if syns:
                words.insert(rng.randrange(len(words) + 1), rng.choice(syns))
                break
    return words


def _rs(words, n, rng):
    words = list(words)
    for _ in range(n):
        if len(words) > 1:
            i, j = rng.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
    return words


def _rd(words, p, rng):
    if len(words) <= 1:
        return list(words)
    kept = [w for w in words if rng.random() > p]
    return kept or [rng.choice(words)]


def eda_augment(text: str, n_aug: int, cfg: dict, seed: int) -> list[str]:
    """Return ``n_aug`` EDA variants of ``text`` (one random operation per variant)."""
    rng = random.Random(seed)
    words = text.split()
    L = len(words)
    out = []
    for k in range(n_aug):
        op = k % 4 if n_aug >= 4 else rng.randrange(4)
        if op == 0:
            new = _sr(words, max(1, int(cfg["alpha_sr"] * L)), rng)
        elif op == 1:
            new = _ri(words, max(1, int(cfg["alpha_ri"] * L)), rng)
        elif op == 2:
            new = _rs(words, max(1, int(cfg["alpha_rs"] * L)), rng)
        else:
            new = _rd(words, cfg["p_rd"], rng)
        out.append(" ".join(new))
    return out


def make_eda(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0) -> pd.DataFrame:
    """Build ``n`` EDA rows per minority class from the 50 real rows in ``train``."""
    rng = np.random.default_rng([seed, n])
    rows = []
    for label in MINORITY_LABELS:
        base = train[train["label"] == label].reset_index(drop=True)
        reps, rem = divmod(n, len(base))
        counts = np.full(len(base), reps)
        counts[rng.choice(len(base), size=rem, replace=False)] += 1
        for i, c in enumerate(counts):
            r = base.iloc[i]
            variants = eda_augment(r["text"], int(c), cfg, seed=hash((seed, r["id"])) % (2**31))
            rows.extend({"id": f"{r['id']}_eda{k}", "text": t, "label": label} for k, t in enumerate(variants))
    return pd.DataFrame(rows).assign(source="eda")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    train = read_split_csv(resolve(cfg["paths"]["splits_dir"]) / "train.csv")
    out_dir = resolve(cfg["paths"]["aug_dir"])
    for n in args.sizes or cfg["data"]["extra_sizes"]:
        path = write_aug_csv(make_eda(train, n, cfg["augment"]["eda"], args.seed), aug_path(out_dir, "eda", n))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
