"""Data-quality metrics for extra training data.  OWNER: Person C.

All functions take plain lists of strings so they work on any Contract 2 file
(``read_split_csv(path)["text"].tolist()``).
"""
from __future__ import annotations


def tokenize(text: str) -> list[str]:
    """Lowercased whitespace/punctuation tokenization shared by the BM25 functions."""
    # TODO(Person C): e.g. re.findall(r"\w+", text.lower())
    raise NotImplementedError


def bm25_top_scores(queries: list[str], corpus: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Highest BM25 score of each query against ``corpus``.

    Uses ``rank_bm25.BM25Okapi(tokenized_corpus, k1=k1, b=b)`` on lowercased tokens.
    Typical use: queries = generated texts, corpus = real train (or test) texts, to
    measure how close generations are to real data (memorization / leakage).

    Returns:
        One float per query.
    """
    raise NotImplementedError


def rouge_l_to_refs(texts: list[str], refs: list[str]) -> list[float]:
    """Max ROUGE-L F-measure of each text against all ``refs``.

    Uses Google's ``rouge_score.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)``.

    Returns:
        One float in [0, 1] per text.
    """
    raise NotImplementedError


def self_rouge_l(texts: list[str], sample_size: int = 500, seed: int = 0) -> float:
    """Mean pairwise ROUGE-L F-measure within ``texts`` (diversity; lower = more diverse).

    Samples ``sample_size`` texts (without replacement, fixed seed) and averages ROUGE-L
    over all distinct pairs. Same scorer settings as ``rouge_l_to_refs``.
    """
    raise NotImplementedError


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Distinct-n: unique n-grams / total n-grams over all ``texts`` (lowercased tokens)."""
    raise NotImplementedError
