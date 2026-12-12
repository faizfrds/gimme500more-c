"""Data-quality metrics for extra training data.  OWNER: Person C.

All functions take plain lists of strings so they work on any Contract 2 file
(``read_split_csv(path)["text"].tolist()``).
"""
from __future__ import annotations

import itertools
import re

import numpy as np

_TOKEN_RE = re.compile(r"\w+")
_SCORER = None


def _scorer():
    global _SCORER
    if _SCORER is None:
        from rouge_score import rouge_scorer
        _SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _SCORER


def tokenize(text: str) -> list[str]:
    """Lowercased whitespace/punctuation tokenization shared by the BM25 functions."""
    return _TOKEN_RE.findall(text.lower())


def bm25_top_scores(queries: list[str], corpus: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Highest BM25 score of each query against ``corpus`` (``rank_bm25.BM25Okapi``)."""
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([tokenize(t) for t in corpus], k1=k1, b=b)
    return [float(np.max(bm25.get_scores(tokenize(q)))) for q in queries]


def rouge_l(a: str, b: str) -> float:
    """ROUGE-L F-measure between two texts."""
    return float(_scorer().score(b, a)["rougeL"].fmeasure)


def rouge_l_to_refs(texts: list[str], refs: list[str]) -> list[float]:
    """Max ROUGE-L F-measure of each text against all ``refs``."""
    return [max((rouge_l(t, r) for r in refs), default=0.0) for t in texts]


def self_rouge_l(texts: list[str], sample_size: int = 500, seed: int = 0) -> float:
    """Mean pairwise ROUGE-L F-measure within ``texts`` (diversity; lower = more diverse)."""
    rng = np.random.default_rng(seed)
    if len(texts) > sample_size:
        texts = [texts[i] for i in rng.choice(len(texts), size=sample_size, replace=False)]
    scores = [rouge_l(a, b) for a, b in itertools.combinations(texts, 2)]
    return float(np.mean(scores)) if scores else 0.0


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Distinct-n: unique n-grams / total n-grams over all ``texts`` (lowercased tokens)."""
    grams = [tuple(toks[i:i + n]) for t in texts for toks in [tokenize(t)] for i in range(len(toks) - n + 1)]
    return len(set(grams)) / len(grams) if grams else 0.0
