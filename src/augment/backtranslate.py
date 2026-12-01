"""Contract 2 (back-translation baseline): write ``data/aug/backtranslate_{n}.csv``.  OWNER: Person C.

Usage:
    python -m src.augment.backtranslate [--sizes 50 150 450 950 1950] [--seed 0] [--threads 4]

Translate English -> pivot -> English with MarianMT models
(``Helsinki-NLP/opus-mt-en-{pivot}`` and ``opus-mt-{pivot}-en``; pivots from
``augment.backtranslate.pivot_languages``). Source texts are the 50 real training
examples per minority class in ``data/splits/train.csv``.

To get up to 39 distinct variants per source (1,950 / 50):
* variant 0 / 1: beam search (``num_beams``) through each pivot, the "classic" back-translation;
* the rest: nucleus sampling (top-p 0.9) in BOTH directions, alternating pivots.
Variants identical to their source or to an earlier variant are dropped. The ranked list
per source is fixed, and each file takes the first variants of every source, so a
smaller file's rows of a source are a prefix of a larger file's.
Raw candidates are cached in ``data/generated/backtranslate_raw.csv`` (rerun = no retranslation).

Output (Contract 2): columns ``id,text,label,source``; ``source = "backtranslate"``;
``id = "{original_id}_bt{k}"``; exactly ``n`` rows per minority class (labels 2 and 3).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv

TOP_P = 0.9


def _load(name: str, device: str):
    from transformers import MarianMTModel, MarianTokenizer
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).to(device).eval()
    return tok, model


@torch.no_grad()
def _translate(texts, tok, model, device, batch_size, n_ret=1, sample=False, num_beams=4):
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True,
                  max_length=256).to(device)
        kw = (dict(do_sample=True, num_beams=1, top_p=TOP_P, top_k=0, num_return_sequences=n_ret) if sample
              else dict(num_beams=num_beams, num_return_sequences=n_ret))
        gen = model.generate(**enc, max_new_tokens=256, **kw)
        out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    # group n_ret outputs per input
    return [out[j * n_ret:(j + 1) * n_ret] for j in range(len(texts))]


def back_translate(texts: list[str], pivot: str, cfg: dict, n_variants: int = 1, seed: int = 0,
                   device: str | None = None, sample: bool | None = None) -> list[list[str]]:
    """Back-translate each text through ``pivot``.

    With ``n_variants == 1`` (and ``sample`` not set) uses beam search; otherwise samples
    ``n_variants`` pivot translations and samples one back-translation of each.

    Returns:
        One list of ``n_variants`` strings per input text.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sample = (n_variants > 1) if sample is None else sample
    torch.manual_seed(seed)
    tmpl, bs, beams = cfg["model_template"], int(cfg["batch_size"]), int(cfg["num_beams"])
    tok_f, m_f = _load(tmpl.format(src="en", tgt=pivot), device)
    tok_b, m_b = _load(tmpl.format(src=pivot, tgt="en"), device)
    mid = _translate(texts, tok_f, m_f, device, bs, n_variants, sample, beams)
    flat = [m for ms in mid for m in ms]
    back = _translate(flat, tok_b, m_b, device, bs, 1, sample, beams)
    flat_back = [b[0] for b in back]
    return [flat_back[j * n_variants:(j + 1) * n_variants] for j in range(len(texts))]


def _norm(t: str) -> str:
    return " ".join(t.lower().split())


def generate_candidates(sources: pd.DataFrame, per_source: int, cfg: dict, seed: int,
                        cache: Path) -> pd.DataFrame:
    """Raw back-translations for every source: columns src_id, pivot, mode, round, text (cached)."""
    if cache.exists():
        raw = pd.read_csv(cache, dtype={"src_id": str, "text": str}, keep_default_na=False)
    else:
        raw = pd.DataFrame(columns=["src_id", "pivot", "mode", "round", "text"])
    pivots = cfg["pivot_languages"]
    texts, ids = sources["text"].tolist(), sources["id"].tolist()

    def save(new):
        nonlocal raw
        raw = pd.concat([raw, pd.DataFrame(new)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(cache, index=False)

    for pv in pivots:
        if not ((raw["pivot"] == pv) & (raw["mode"] == "beam")).any():
            outs = back_translate(texts, pv, cfg, 1, seed, sample=False)
            save([{"src_id": i, "pivot": pv, "mode": "beam", "round": 0, "text": o[0]} for i, o in zip(ids, outs)])
            print(f"  beam {pv}: done", flush=True)
    # sampled rounds: each round = n_per_round samples per source per pivot
    n_per_round = 8
    rnd = int(raw.loc[raw["mode"] == "sample", "round"].max()) + 1 if (raw["mode"] == "sample").any() else 0
    while True:
        uniq = _unique_variants(raw, sources)
        short = min(len(v) for v in uniq.values())
        if short >= per_source or rnd >= 12:
            break
        for pv in pivots:
            outs = back_translate(texts, pv, cfg, n_per_round, seed * 1000 + rnd * 10 + pivots.index(pv),
                                  sample=True)
            save([{"src_id": i, "pivot": pv, "mode": "sample", "round": rnd, "text": t}
                  for i, o in zip(ids, outs) for t in o])
        print(f"  sample round {rnd}: min unique variants per source = "
              f"{min(len(v) for v in _unique_variants(raw, sources).values())}", flush=True)
        rnd += 1
    return raw


def _unique_variants(raw: pd.DataFrame, sources: pd.DataFrame) -> dict[str, list[str]]:
    """Ranked unique variants per source: beam outputs first (pivot order), then samples by round,
    interleaving pivots. Drops texts equal to the source or to an earlier variant (case/space-insensitive)."""
    src_text = dict(zip(sources["id"], sources["text"]))
    out = {}
    order = raw.assign(_m=(raw["mode"] != "beam").astype(int), _i=np.arange(len(raw)))
    for sid, g in order.sort_values(["_m", "round", "_i"], kind="stable").groupby("src_id", sort=False):
        seen, vs = {_norm(src_text.get(sid, ""))}, []
        # interleave pivots inside each (mode, round) block
        for _, blk in g.groupby(["_m", "round"], sort=True):
            per_pv = [list(b["text"]) for _, b in blk.groupby("pivot", sort=False)]
            for k in range(max(map(len, per_pv))):
                for lst in per_pv:
                    if k < len(lst):
                        t = lst[k].strip()
                        if t and _norm(t) not in seen:
                            seen.add(_norm(t))
                            vs.append(t)
        out[sid] = vs
    for sid in sources["id"]:
        out.setdefault(sid, [])
    return out


def make_backtranslate(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0,
                       variants: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """Build ``n`` back-translated rows per minority class (columns id,text,label,source)."""
    if variants is None:
        minority = train[train["label"].isin(MINORITY_LABELS)]
        per_src = -(-n // minority["label"].value_counts().min())
        raw = generate_candidates(minority, per_src, cfg, seed,
                                  resolve("data/generated/backtranslate_raw.csv"))
        variants = _unique_variants(raw, minority)
    rows = []
    for label in MINORITY_LABELS:
        base = train[train["label"] == label].reset_index(drop=True)
        reps, rem = divmod(n, len(base))
        counts = np.full(len(base), reps)
        counts[np.random.default_rng([seed, label, n]).permutation(len(base))[:rem]] += 1
        # if a source has too few unique variants, give its shortfall to sources with spare ones
        avail = np.array([len(variants[i]) for i in base["id"]])
        short = np.maximum(counts - avail, 0).sum()
        counts = np.minimum(counts, avail)
        while short > 0:
            spare = np.flatnonzero(avail > counts)
            if len(spare) == 0:
                raise ValueError(f"not enough unique back-translations for class {label} (n={n})")
            for j in spare[:short]:
                counts[j] += 1
                short -= 1
        for i, c in enumerate(counts):
            r = base.iloc[i]
            rows.extend({"id": f"{r['id']}_bt{k}", "text": variants[r["id"]][k], "label": label}
                        for k in range(c))
    return pd.DataFrame(rows).assign(source="backtranslate")


def main(argv: list[str] | None = None) -> None:
    """CLI: write data/aug/backtranslate_{n}.csv for each n in --sizes."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    p.add_argument("--splits-dir", default=None)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config(args.config)
    bcfg = cfg["augment"]["backtranslate"]
    train = read_split_csv(resolve(args.splits_dir or cfg["paths"]["splits_dir"]) / "train.csv")
    out_dir = resolve(args.out_dir or cfg["paths"]["aug_dir"])
    sizes = sorted(args.sizes or cfg["data"]["extra_sizes"])
    minority = train[train["label"].isin(MINORITY_LABELS)].reset_index(drop=True)
    per_src = -(-max(sizes) // minority["label"].value_counts().min())
    cache = resolve(cfg["generate"].get("raw_dir", "data/generated")) / "backtranslate_raw.csv"
    raw = generate_candidates(minority, per_src + 2, bcfg, args.seed, cache)
    variants = _unique_variants(raw, minority)
    for n in sizes:
        path = write_aug_csv(make_backtranslate(train, n, bcfg, args.seed, variants),
                             aug_path(out_dir, "backtranslate", n))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
