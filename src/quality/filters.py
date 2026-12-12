"""Filters applied to generated data before it is written as a Contract 2 file.  OWNER: Person C.

Every filter takes and returns a DataFrame with at least ``id,text,label`` (Contract 2
columns) and returns the kept rows in their original order, so nested prefixes stay
nested. Thresholds live in the ``quality`` config section.
"""
from __future__ import annotations

import pandas as pd

from src.quality.metrics import _lcs_f, _rouge_tokens


def _norm(t: str) -> str:
    return " ".join(str(t).lower().split())


def drop_prompt_copies(df: pd.DataFrame, references: list[str] | dict[str, list[str]] | dict[str, str],
                       threshold: float = 0.8) -> pd.DataFrame:
    """Drop rows that copy a real example shown in the prompt.

    Args:
        df: generated rows. If it has a ``prompt_example_ids`` column (ids separated by ``;``,
            ``,`` or spaces) and ``references`` is a dict id -> text, each row is compared only
            to its own prompt examples.
        references: texts to compare against (list), or dict id -> text.
        threshold: drop a row if its ROUGE-L F-measure to any reference is >= threshold
            (``quality.prompt_copy_rouge_l``).

    Returns:
        Kept rows.
    """
    texts = df["text"].tolist()
    ttoks = _rouge_tokens(texts)
    if isinstance(references, dict) and "prompt_example_ids" in df.columns:
        ref_tok = dict(zip(references.keys(), _rouge_tokens(list(references.values()))))
        keep = []
        for t, ids in zip(ttoks, df["prompt_example_ids"].astype(str)):
            refs = [ref_tok[i] for i in pd.Series(ids).str.split(r"[;, ]+").iloc[0] if i in ref_tok]
            keep.append(all(_lcs_f(t, r) < threshold for r in refs))
    else:
        refs = list(references.values()) if isinstance(references, dict) else list(references)
        rtoks = _rouge_tokens(refs)
        keep = [all(_lcs_f(t, r) < threshold for r in rtoks) for t in ttoks]
    return df[keep]


def drop_near_duplicates(df: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    """Drop rows whose ROUGE-L F-measure to an EARLIER kept row of the same label is >= threshold.

    Greedy in row order (first occurrence wins). Also drops exact duplicates (after
    lowercasing/whitespace normalization).
    """
    toks = _rouge_tokens(df["text"].tolist())
    kept_by_label: dict[int, list[list[str]]] = {}
    seen: set[tuple[int, str]] = set()
    keep = []
    for tok, text, label in zip(toks, df["text"], df["label"]):
        key = (int(label), _norm(text))
        if key in seen:
            keep.append(False)
            continue
        prev = kept_by_label.setdefault(int(label), [])
        ok = all(_lcs_f(tok, p) < threshold for p in prev)
        keep.append(ok)
        if ok:
            prev.append(tok)
            seen.add(key)
    return df[keep]


def default_topic_classifier(train_texts: list[str], train_labels: list[int]):
    """TF-IDF (1-2 grams) + logistic regression; returns a callable texts -> (n, 4) probabilities."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))
    clf.fit(train_texts, train_labels)
    return lambda texts: clf.predict_proba(list(texts))


def drop_off_topic(df: pd.DataFrame, classifier=None, min_prob: float = 0.5) -> pd.DataFrame:
    """Drop rows that do not look like their label.

    Args:
        df: generated rows.
        classifier: callable texts -> (n, 4) class probabilities. If None, a TF-IDF + logistic
            regression model is trained on ``train.csv + pool.csv`` (never on test data).
        min_prob: keep a row only if P(its label) >= min_prob.
    """
    if classifier is None:
        from src.utils import load_config, read_split_csv, resolve
        sd = resolve(load_config()["paths"]["splits_dir"])
        ref = pd.concat([read_split_csv(sd / "train.csv"), read_split_csv(sd / "pool.csv")])
        classifier = default_topic_classifier(ref["text"].tolist(), ref["label"].tolist())
    proba = classifier(df["text"].tolist())
    p_own = proba[range(len(df)), df["label"].astype(int).to_numpy()]
    return df[p_own >= min_prob]
