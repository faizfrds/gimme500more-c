"""Data-quality metrics for extra training data.  OWNER: Person C.

All functions take plain lists of strings so they work on any Contract 2 file
(``read_split_csv(path)["text"].tolist()``).
"""
from __future__ import annotations

import itertools
import re

import numpy as np

_TOKEN_RE = re.compile(r"\w+")
_scorer = None


def tokenize(text: str) -> list[str]:
    """Lowercased whitespace/punctuation tokenization shared by the BM25 functions."""
    return _TOKEN_RE.findall(text.lower())


def bm25_top_scores(queries: list[str], corpus: list[str], k1: float = 1.5, b: float = 0.75,
                    return_index: bool = False):
    """Highest BM25 score of each query against ``corpus``.

    Uses ``rank_bm25.BM25Okapi(tokenized_corpus, k1=k1, b=b)`` on lowercased tokens.
    Typical use: queries = generated texts, corpus = real train (or test) texts, to
    measure how close generations are to real data (memorization / leakage).

    Returns:
        One float per query (and, with ``return_index``, the index of the best corpus doc).
    """
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([tokenize(t) for t in corpus], k1=k1, b=b)
    best, idx = [], []
    for q in queries:
        s = bm25.get_scores(tokenize(q))
        j = int(np.argmax(s))
        best.append(float(s[j]))
        idx.append(j)
    return (best, idx) if return_index else best


def _get_scorer():
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer
        _scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _scorer


def _rouge_tokens(texts: list[str]) -> list[list[str]]:
    sc = _get_scorer()
    return [sc._tokenizer.tokenize(t) for t in texts]


def _lcs_f(a: list[str], b: list[str]) -> float:
    """ROUGE-L F-measure between two token lists (same as rouge_score's rougeL fmeasure)."""
    if not a or not b:
        return 0.0
    # LCS length, O(len(a) * len(b)) with a rolling row
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(b), lcs / len(a)
    return 2 * p * r / (p + r)


def rouge_l_to_refs(texts: list[str], refs: list[str]) -> list[float]:
    """Max ROUGE-L F-measure of each text against all ``refs``.

    Same tokenization as Google's ``rouge_score.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)``
    (tokens are computed once, then LCS is scored pairwise).

    Returns:
        One float in [0, 1] per text.
    """
    tt, rt = _rouge_tokens(texts), _rouge_tokens(refs)
    rsets = [set(r) for r in rt]
    out = []
    for t in tt:
        ts, best = set(t), 0.0
        for r, rs in zip(rt, rsets):
            # upper bound on F from token overlap; skip refs that cannot beat the current best
            ov = len(ts & rs)
            if ov == 0:
                continue
            ub = 2 * ov / (len(t) + len(r)) if (len(t) + len(r)) else 0
            if ub <= best:
                continue
            best = max(best, _lcs_f(t, r))
        out.append(best)
    return out


def self_rouge_l(texts: list[str], sample_size: int = 500, seed: int = 0) -> float:
    """Mean pairwise ROUGE-L F-measure within ``texts`` (diversity; lower = more diverse).

    Samples ``sample_size`` texts (without replacement, fixed seed) and averages ROUGE-L
    over all distinct pairs. Same scorer settings as ``rouge_l_to_refs``.
    """
    texts = list(texts)
    if len(texts) > sample_size:
        idx = np.random.default_rng(seed).choice(len(texts), size=sample_size, replace=False)
        texts = [texts[i] for i in sorted(idx)]
    toks = _rouge_tokens(texts)
    vals = [_lcs_f(a, b) for a, b in itertools.combinations(toks, 2)]
    return float(np.mean(vals)) if vals else float("nan")


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Distinct-n: unique n-grams / total n-grams over all ``texts`` (lowercased tokens)."""
    total, uniq = 0, set()
    for t in texts:
        tok = tokenize(t)
        grams = list(zip(*[tok[i:] for i in range(n)]))
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / total if total else float("nan")


def rouge_l(a: str, b: str) -> float:
    """ROUGE-L F-measure between two texts (same tokenization as ``rouge_l_to_refs``)."""
    ta, tb = _rouge_tokens([a, b])
    return _lcs_f(ta, tb)
