"""Contract 2 (EDA baseline): write ``data/aug/eda_{n}.csv``.  OWNER: Person C.

Usage:
    python -m src.augment.eda [--sizes 50 150 450 950 1950] [--seed 0]

Easy Data Augmentation (Wei & Zou, 2019): synonym replacement (WordNet), random
insertion (of a synonym), random swap, random deletion. Implemented directly on NLTK
WordNet, following the reference implementation (github.com/jasonwei20/eda_nlp), so the
output is deterministic for a given seed. Rates come from ``augment.eda`` in the config.
Each variant applies ONE operation; operations cycle SR, RI, RS, RD in a per-source
shuffled order, as in the paper.

Source texts are the 50 real training examples per minority class in
``data/splits/train.csv``; the n outputs are spread evenly over the 50 sources (as in
src/augment/oversample.py). Variants are generated once for the largest n and every
smaller file takes, for each source, the first variants, so files are nested.

Output (Contract 2): columns ``id,text,label,source``; ``source = "eda"``;
``id = "{original_id}_eda{k}"``; exactly ``n`` rows per minority class (labels 2 and 3).
Requires ``nltk`` WordNet data: ``python -m nltk.downloader wordnet omw-1.4``.
"""
from __future__ import annotations

import argparse
import random
import re

import numpy as np
import pandas as pd

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv

# Stop words from the EDA reference implementation (never replaced by synonyms).
STOP_WORDS = set("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself
she her hers herself it its itself they them their theirs themselves what which who whom this that these
those am is are was were be been being have has had having do does did doing a an the and but if or
because as until while of at by for with about against between into through during before after above
below to from up down in out on off over under again further then once here there when where why how all
any both each few more most other some such no nor not only own same so than too very s t can will just
don should now""".split())

_wordnet = None


def _wn():
    global _wordnet
    if _wordnet is None:
        from nltk.corpus import wordnet
        wordnet.ensure_loaded()
        _wordnet = wordnet
    return _wordnet


def synonyms(word: str) -> list[str]:
    """WordNet synonyms of ``word`` (lowercased, letters/spaces only, excluding the word itself)."""
    out = []
    for syn in _wn().synsets(word):
        for lem in syn.lemmas():
            s = re.sub(r"[^a-z ]", "", lem.name().replace("_", " ").replace("-", " ").lower()).strip()
            if s and s != word.lower() and s not in out:
                out.append(s)
    return out


def _sr(words, n, rng):
    new = words.copy()
    cands = list({w for w in words if w.lower() not in STOP_WORDS and w.isalpha()})
    rng.shuffle(cands)
    done = 0
    for w in cands:
        syns = synonyms(w)
        if syns:
            s = rng.choice(syns)
            new = [s if x == w else x for x in new]
            done += 1
        if done >= n:
            break
    return new


def _ri(words, n, rng):
    new = words.copy()
    for _ in range(n):
        for _try in range(10):
            w = rng.choice(words) if words else ""
            syns = synonyms(w) if w.isalpha() else []
            if syns:
                new.insert(rng.randint(0, len(new)), rng.choice(syns))
                break
    return new


def _rs(words, n, rng):
    new = words.copy()
    if len(new) < 2:
        return new
    for _ in range(n):
        i, j = rng.sample(range(len(new)), 2)
        new[i], new[j] = new[j], new[i]
    return new


def _rd(words, p, rng):
    if len(words) <= 1:
        return words
    new = [w for w in words if rng.random() > p]
    return new or [rng.choice(words)]


def eda_augment(text: str, n_aug: int, cfg: dict, seed: int) -> list[str]:
    """Return ``n_aug`` EDA variants of ``text`` (one operation each; may repeat for very short texts).

    Args:
        text: one source text.
        n_aug: number of variants to produce.
        cfg: the ``augment.eda`` config section (alpha_sr, alpha_ri, alpha_rs, p_rd).
        seed: RNG seed.
    """
    rng = random.Random(seed)
    words = text.split()
    nw = len(words)
    n_sr = max(1, int(cfg["alpha_sr"] * nw))
    n_ri = max(1, int(cfg["alpha_ri"] * nw))
    n_rs = max(1, int(cfg["alpha_rs"] * nw))
    ops = [lambda: _sr(words, n_sr, rng), lambda: _ri(words, n_ri, rng),
           lambda: _rs(words, n_rs, rng), lambda: _rd(words, cfg["p_rd"], rng)]
    order = list(range(4))
    rng.shuffle(order)
    out, seen = [], {text}
    attempts = 0
    while len(out) < n_aug:
        op = order[attempts % 4]
        cand = " ".join(ops[op]())
        attempts += 1
        if cand not in seen or attempts > 20 * n_aug:   # allow repeats only if the text is degenerate
            seen.add(cand)
            out.append(cand)
    return out


def _per_source_counts(n_sources: int, n: int, rng: np.random.Generator) -> np.ndarray:
    reps, rem = divmod(n, n_sources)
    counts = np.full(n_sources, reps)
    counts[rng.permutation(n_sources)[:rem]] += 1
    return counts


def make_eda(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0,
             variants: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Build ``n`` EDA rows per minority class from the 50 real rows in ``train``.

    ``variants`` (id -> list of variants, at least as many as needed) can be passed to reuse one
    generation for several n; otherwise variants are generated here.
    """
    rows = []
    for label in MINORITY_LABELS:
        base = train[train["label"] == label].reset_index(drop=True)
        # Variant k of a source is identical in every file; only which sources get the
        # n % 50 extra row is random (as in oversample.py).
        counts = _per_source_counts(len(base), n, np.random.default_rng([seed, label, n]))
        for i, c in enumerate(counts):
            r = base.iloc[i]
            vs = variants[r["id"]] if variants else eda_augment(r["text"], int(c), cfg, _src_seed(seed, r["id"]))
            rows.extend({"id": f"{r['id']}_eda{k}", "text": vs[k], "label": label} for k in range(c))
    return pd.DataFrame(rows).assign(source="eda")


def _src_seed(seed: int, src_id: str) -> int:
    return seed * 1_000_003 + int(re.sub(r"\D", "", src_id) or 0)


def main(argv: list[str] | None = None) -> None:
    """CLI: read train.csv, write data/aug/eda_{n}.csv for each n in --sizes (default config data.extra_sizes)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    ecfg = cfg["augment"]["eda"]
    train = read_split_csv(resolve(args.splits_dir or cfg["paths"]["splits_dir"]) / "train.csv")
    out_dir = resolve(args.out_dir or cfg["paths"]["aug_dir"])
    sizes = sorted(args.sizes or cfg["data"]["extra_sizes"])
    minority = train[train["label"].isin(MINORITY_LABELS)]
    per_src = -(-max(sizes) // minority["label"].value_counts().min())   # ceil
    variants = {r.id: eda_augment(r.text, per_src, ecfg, _src_seed(args.seed, r.id))
                for r in minority.itertuples()}
    for n in sizes:
        path = write_aug_csv(make_eda(train, n, ecfg, args.seed, variants), aug_path(out_dir, "eda", n))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
