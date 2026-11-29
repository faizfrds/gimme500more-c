"""Contract 2 (EDA baseline): write ``data/aug/eda_{n}.csv``.  OWNER: Person C.

Usage (once implemented):
    python -m src.augment.eda [--sizes 50 150 450 950 1950] [--seed 0]

Easy Data Augmentation (Wei & Zou, 2019) via ``nlpaug``: synonym replacement (WordNet),
random insertion, random swap, random deletion. Rates come from ``augment.eda`` in the
config. Source texts are the 50 real training examples per minority class in
``data/splits/train.csv``; spread the n outputs evenly over the 50 sources (as in
src/augment/oversample.py).

Output (Contract 2): columns ``id,text,label,source``; ``source = "eda"``;
``id = "{original_id}_eda{k}"``; exactly ``n`` rows per minority class (labels 2 and 3).
Write with ``src.utils.write_aug_csv`` so the format is validated.
Requires ``nltk`` WordNet data: ``python -m nltk.downloader wordnet omw-1.4``.
"""
from __future__ import annotations

import pandas as pd


def eda_augment(text: str, n_aug: int, cfg: dict, seed: int) -> list[str]:
    """Return ``n_aug`` EDA variants of ``text``.

    Args:
        text: one source text.
        n_aug: number of variants to produce.
        cfg: the ``augment.eda`` config section (alpha_sr, alpha_ri, alpha_rs, p_rd).
        seed: RNG seed.

    Returns:
        List of ``n_aug`` augmented strings (may repeat if the text is very short).
    """
    # TODO(Person C): build nlpaug SynonymAug / RandomWordAug (insert, swap, delete) and
    # apply one operation per variant, as in the EDA paper.
    raise NotImplementedError


def make_eda(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0) -> pd.DataFrame:
    """Build ``n`` EDA rows per minority class from the 50 real rows in ``train``.

    Returns:
        DataFrame with columns id,text,label,source (source="eda").
    """
    # TODO(Person C): split n over the 50 sources per class and call eda_augment.
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    """CLI: read train.csv, write data/aug/eda_{n}.csv for each n in --sizes (default config data.extra_sizes)."""
    # TODO(Person C): argparse like src/augment/oversample.py.
    raise NotImplementedError


if __name__ == "__main__":
    main()
