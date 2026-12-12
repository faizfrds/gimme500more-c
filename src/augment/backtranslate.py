"""Contract 2 (back-translation baseline): write ``data/aug/backtranslate_{n}.csv``.  OWNER: Person C.

Usage:
    python -m src.augment.backtranslate [--sizes 50 150 450] [--seed 0]

English -> pivot -> English with MarianMT (``Helsinki-NLP/opus-mt-en-{pivot}`` and
``opus-mt-{pivot}-en``), pivots from ``augment.backtranslate.pivot_languages``. Variant 0
on the return leg come from one beam search (``num_beams = 2 * n_variants``) returning
the ``n_variants`` best distinct hypotheses (sampling was too slow on CPU). Outputs identical to their source or duplicating another output are dropped.
The largest n is generated once; smaller n are nested prefixes.
"""
from __future__ import annotations

import argparse

import pandas as pd
import torch

from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve, write_aug_csv


def _translate(texts, tok, model, batch_size, num_beams=4, n_return=1):
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=160)
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=max(num_beams, n_return), num_return_sequences=n_return,
                                 max_new_tokens=160)
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        out.extend(dec[j:j + n_return] for j in range(0, len(dec), n_return))
    return out


def back_translate(texts: list[str], pivot: str, cfg: dict, n_variants: int = 1, seed: int = 0,
                   device: str | None = None) -> list[list[str]]:
    """Back-translate each text through ``pivot``; returns ``n_variants`` strings per text."""
    from transformers import MarianMTModel, MarianTokenizer
    torch.manual_seed(seed)
    fwd_name = cfg["model_template"].format(src="en", tgt=pivot)
    bwd_name = cfg["model_template"].format(src=pivot, tgt="en")
    ft, fm = MarianTokenizer.from_pretrained(fwd_name), MarianMTModel.from_pretrained(fwd_name).eval()
    bt, bm = MarianTokenizer.from_pretrained(bwd_name), MarianMTModel.from_pretrained(bwd_name).eval()
    bs, nb = int(cfg["batch_size"]), int(cfg["num_beams"])
    mid = [m[0] for m in _translate(texts, ft, fm, bs, num_beams=nb)]
    return _translate(mid, bt, bm, bs, num_beams=2 * n_variants, n_return=n_variants)


def make_backtranslate(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0) -> pd.DataFrame:
    """Build ``n`` back-translated rows per minority class (variants interleaved so prefixes are balanced)."""
    pivots = cfg["pivot_languages"]
    rows = []
    for label in MINORITY_LABELS:
        base = train[train["label"] == label].reset_index(drop=True)
        per_pivot = -(-n // (len(base) * len(pivots))) + 2          # extra variants to cover dropped duplicates
        cands = {i: [] for i in range(len(base))}
        for p in pivots:
            outs = back_translate(base["text"].tolist(), p, cfg, n_variants=per_pivot, seed=seed)
            for i, vs in enumerate(outs):
                cands[i].extend(vs)
        seen = set(t.strip().lower() for t in base["text"])
        picked = []
        for k in range(max(len(v) for v in cands.values())):
            for i in range(len(base)):
                if k < len(cands[i]):
                    t = cands[i][k].strip()
                    if t.lower() not in seen:
                        seen.add(t.lower())
                        picked.append({"id": f"{base.loc[i, 'id']}_bt{k}", "text": t, "label": label})
        rows.extend(picked[:n])
    return pd.DataFrame(rows).assign(source="backtranslate")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--sizes", type=int, nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    train = read_split_csv(resolve(cfg["paths"]["splits_dir"]) / "train.csv")
    out_dir = resolve(cfg["paths"]["aug_dir"])
    sizes = sorted(args.sizes or cfg["data"]["extra_sizes"])
    full = make_backtranslate(train, sizes[-1], cfg["augment"]["backtranslate"], args.seed)
    for n in sizes:
        sub = full.groupby("label", group_keys=False).head(n)
        path = write_aug_csv(sub, aug_path(out_dir, "backtranslate", n))
        print(f"  wrote {path}  {sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
