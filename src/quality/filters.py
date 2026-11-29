"""Filters applied to generated data before it is written as a Contract 2 file.  OWNER: Person C.

Every filter takes and returns a DataFrame with at least ``id,text,label`` (Contract 2
columns) and returns the kept rows in their original order, so nested prefixes stay
nested. Person B calls these from ``src.generate.generate`` between raw generation and
writing ``data/aug/llm_{mode}_{n}.csv``. Thresholds live in the ``quality`` config section.
"""
from __future__ import annotations

import pandas as pd


def drop_prompt_copies(df: pd.DataFrame, references: list[str] | dict[str, list[str]],
                       threshold: float = 0.8) -> pd.DataFrame:
    """Drop rows that copy a real example shown in the prompt.

    Args:
        df: generated rows. If it has a ``prompt_example_ids`` column, ``references`` may be
            a dict id -> text and each row is compared only to its own prompt examples.
        references: texts to compare against (list), or dict id -> text.
        threshold: drop a row if its ROUGE-L F-measure to any reference is >= threshold
            (``quality.prompt_copy_rouge_l``).

    Returns:
        Kept rows.
    """
    raise NotImplementedError


def drop_near_duplicates(df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Drop rows whose ROUGE-L F-measure to an EARLIER kept row of the same label is >= threshold.

    Greedy in row order (first occurrence wins). Default threshold 0.6
    (``quality.near_dup_rouge_l``). Also drops exact duplicates (after lowercasing/whitespace
    normalization).

    Returns:
        Kept rows.
    """
    raise NotImplementedError


def drop_off_topic(df: pd.DataFrame, classifier=None, min_prob: float = 0.5) -> pd.DataFrame:
    """Drop rows that do not look like their label.

    Args:
        df: generated rows.
        classifier: callable texts -> (n, 4) class probabilities, e.g. a model trained on
            train.csv + pool.csv (NOT on test data). If None, TODO(Person C): choose a default
            (e.g. TF-IDF + logistic regression trained on train.csv + pool.csv).
        min_prob: keep a row only if P(its label) >= min_prob.

    Returns:
        Kept rows.
    """
    raise NotImplementedError
