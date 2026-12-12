"""Filters applied to generated data before it is used for training.  OWNER: Person C.

Every filter takes and returns a DataFrame with at least ``id,text,label`` (Contract 2
columns) and returns the kept rows in their original order, so nested prefixes stay
nested. Thresholds live in the ``quality`` config section.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.quality.metrics import rouge_l


def drop_prompt_copies(df: pd.DataFrame, references: list[str] | dict[str, list[str]],
                       threshold: float = 0.8) -> pd.DataFrame:
    """Drop rows whose ROUGE-L to any real example shown in their prompt is >= threshold.

    If ``references`` is a dict id -> text and ``df`` has ``prompt_example_ids``
    (semicolon- or comma-separated ids), each row is compared only to its own prompt examples.
    """
    keep = []
    for _, row in df.iterrows():
        if isinstance(references, dict):
            ids = [i for i in re.split(r"[;,|\s]+", str(row.get("prompt_example_ids", ""))) if i]
            refs = [references[i] for i in ids if i in references]
        else:
            refs = references
        keep.append(max((rouge_l(row["text"], r) for r in refs), default=0.0) < threshold)
    return df[np.array(keep, dtype=bool)]


def drop_near_duplicates(df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Greedy: drop rows whose ROUGE-L to an earlier kept row of the same label is >= threshold."""
    kept_texts: dict[int, list[str]] = {}
    seen: set[str] = set()
    keep = []
    for _, row in df.iterrows():
        norm = " ".join(str(row["text"]).lower().split())
        prev = kept_texts.setdefault(int(row["label"]), [])
        ok = norm not in seen and all(rouge_l(row["text"], p) < threshold for p in prev)
        if ok:
            prev.append(row["text"])
            seen.add(norm)
        keep.append(ok)
    return df[np.array(keep, dtype=bool)]


def tfidf_classifier(train_texts: list[str], train_labels: list[int]):
    """TF-IDF + logistic regression; returns a callable texts -> (n, 4) probabilities."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=4.0))
    clf.fit(train_texts, train_labels)
    return clf.predict_proba


def drop_off_topic(df: pd.DataFrame, classifier=None, min_prob: float = 0.5) -> pd.DataFrame:
    """Keep a row only if the classifier gives its label probability >= ``min_prob``.

    ``classifier`` maps texts -> (n, 4) probabilities; build one with ``tfidf_classifier``
    on train.csv + pool.csv (never on test data).
    """
    if classifier is None:
        raise ValueError("pass a classifier, e.g. tfidf_classifier(train+pool texts, labels)")
    probs = classifier(df["text"].tolist())
    p_own = probs[np.arange(len(df)), df["label"].astype(int).to_numpy()]
    return df[p_own >= min_prob]
