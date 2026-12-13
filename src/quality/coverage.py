"""Data-quality statistics for every extra-data source (RQ2).

Usage: python -m src.quality.coverage  ->  results_quality/quality.csv (complements src.quality.report)

Per method at n=450 per class (LLM also at 500), per minority class:
* copy_rougeL   mean max ROUGE-L of a few-shot generation to its own 5 prompt examples
                (for EDA/BT/oversample: to its own source example; for real: to the 50 seed examples)
* self_rougeL   mean pairwise ROUGE-L over (up to) 200 sampled texts  (repetition; lower = more diverse)
* distinct2     unique / total bigrams
* bm25_real     mean top BM25 score of each text against all real train+pool text, excluding itself
* coverage      mean top BM25 of each val snippet of the class against (50 real + the extra set),
                minus the same against the 50 real alone (how much new val-like content it adds)
* avg_words     mean length
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.quality.metrics import bm25_top_scores, distinct_n, rouge_l, self_rouge_l, tokenize
from src.utils import MINORITY_LABELS, REPO_ROOT, load_config, read_split_csv, resolve


def _src_id(i: str) -> str:
    return re.sub(r"_(eda|bt|os)\d+$", "", i)


def main():
    cfg = load_config()
    sd = resolve(cfg["paths"]["splits_dir"])
    aug = resolve(cfg["paths"]["aug_dir"])
    train, pool, val = (read_split_csv(sd / f"{s}.csv") for s in ("train", "pool", "val"))
    ref = dict(zip(train["id"], train["text"]))
    real_all = pd.concat([train, pool])
    from rank_bm25 import BM25Okapi
    bm_real = BM25Okapi([tokenize(t) for t in real_all["text"]], k1=1.5, b=0.75)
    real_set = set(real_all["text"])
    rows = []
    methods = ["real_450", "oversample_450", "eda_450", "backtranslate_450",
               "llm_zeroshot_450", "llm_fewshot_450", "llm_zeroshot_500", "llm_fewshot_500",
               "llm_zeroshot_llama3_450", "llm_fewshot_llama3_450", "llm_zeroshot_llama3_500", "llm_fewshot_llama3_500"]
    metas = {m: pd.read_csv(aug / f"llm_{m}_pool_meta.csv", dtype=str, keep_default_na=False)
             .set_index("id")["prompt_example_ids"].to_dict() for m in ("fewshot", "zeroshot", "fewshot_llama3", "zeroshot_llama3")}
    for name in methods:
        path = aug / f"{name}.csv"
        if not path.exists():
            print("  missing", path)
            continue
        df = read_split_csv(path)
        for lab in MINORITY_LABELS:
            d = df[df["label"] == lab]
            texts = d["text"].tolist()
            seeds = train[train["label"] == lab]["text"].tolist()
            if name.startswith("llm_fewshot"):
                meta = metas["fewshot_llama3" if "llama3" in name else "fewshot"]
                cp = [max(rouge_l(t, ref[j]) for j in meta[i].split(";")) for i, t in zip(d["id"], texts)]
            elif name.startswith(("eda", "backtranslate", "oversample")):
                cp = [rouge_l(t, ref[_src_id(i)]) for i, t in zip(d["id"], texts)]
            else:   # real and zero-shot: nearest of the 50 seed examples
                cp = [max(rouge_l(t, s) for s in seeds) for t in texts]
            bm = []
            for t in texts:
                sc = bm_real.get_scores(tokenize(t))
                if t in real_set:      # exclude the text itself
                    sc = np.sort(sc)[::-1][1:]
                bm.append(float(np.max(sc)))
            vq = val[val["label"] == lab]["text"].tolist()
            cov_aug = np.mean(bm25_top_scores(vq, seeds + texts))
            cov_base = np.mean(bm25_top_scores(vq, seeds))
            rows.append({"method": name, "label": lab, "n": len(texts),
                         "copy_rougeL": float(np.mean(cp)), "copy_rougeL_max": float(np.max(cp)),
                         "frac_copy_ge_0.5": float(np.mean(np.array(cp) >= 0.5)),
                         "self_rougeL": self_rouge_l(texts, sample_size=200, seed=0),
                         "distinct2": distinct_n(texts, 2), "bm25_real": float(np.mean(bm)),
                         "coverage_gain": float(cov_aug - cov_base), "coverage": float(cov_aug),
                         "avg_words": float(np.mean([len(t.split()) for t in texts]))})
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    out = REPO_ROOT / "results_quality"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "quality.csv", index=False)


if __name__ == "__main__":
    main()
