"""Build filtered LLM sets for the filter ablation (RQ3) and size-matched random controls.

Usage: python -m src.quality.run_filters

For each mode in (fewshot, zeroshot), starting from data/aug/llm_{mode}_500.csv:
* ``copy``    drop prompt copies (ROUGE-L >= quality.prompt_copy_rouge_l to its own prompt examples; few-shot only)
* ``dedup``   drop near-duplicates (ROUGE-L >= quality.near_dup_rouge_l to an earlier kept row of the class)
* ``ontopic`` drop off-topic rows (TF-IDF+LR on train+pool gives P(label) < 0.5)
* ``all``     all three in sequence
Each filtered set also gets a ``{filter}ctl`` control: a random subset of the unfiltered 500
with the same per-class counts, so "filtered" vs "control" isolates *which* rows are kept.
Writes data/aug/filtered/llm_{mode}_{filter}_500.csv and results_quality/filter_counts.csv.
"""
from __future__ import annotations

import pandas as pd

from src.quality.filters import default_topic_classifier, drop_near_duplicates, drop_off_topic, drop_prompt_copies
from src.utils import REPO_ROOT, load_config, read_split_csv, resolve, write_aug_csv


def main():
    cfg = load_config()
    q = cfg["quality"]
    sd = resolve(cfg["paths"]["splits_dir"])
    aug = resolve(cfg["paths"]["aug_dir"])
    train, pool = read_split_csv(sd / "train.csv"), read_split_csv(sd / "pool.csv")
    ref = dict(zip(train["id"], train["text"]))
    both = pd.concat([train, pool])
    clf = default_topic_classifier(both["text"].tolist(), both["label"].tolist())
    out_dir = aug / "filtered"
    out_dir.mkdir(exist_ok=True)
    counts = []
    for mode in ("fewshot", "zeroshot"):
        df = read_split_csv(aug / f"llm_{mode}_500.csv")
        meta = pd.read_csv(aug / f"llm_{mode}_pool_meta.csv", dtype=str, keep_default_na=False)
        df = df.merge(meta[["id", "prompt_example_ids"]], on="id", how="left")
        sets = {}
        if mode == "fewshot":
            sets["copy"] = drop_prompt_copies(df, ref, q["prompt_copy_rouge_l"])
        sets["dedup"] = drop_near_duplicates(df, q["near_dup_rouge_l"])
        sets["ontopic"] = drop_off_topic(df, clf, 0.5)
        a = drop_prompt_copies(df, ref, q["prompt_copy_rouge_l"]) if mode == "fewshot" else df
        a = drop_near_duplicates(a, q["near_dup_rouge_l"])
        sets["all"] = drop_off_topic(a, clf, 0.5)
        for name, kept in sets.items():
            per = kept["label"].value_counts().to_dict()
            counts.append({"mode": mode, "filter": name, "kept_business": per.get(2, 0),
                           "kept_scitech": per.get(3, 0)})
            write_aug_csv(kept[["id", "text", "label", "source"]], out_dir / f"llm_{mode}_{name}_500.csv")
            ctl = pd.concat([df[df["label"] == lab].sample(n=c, random_state=0) for lab, c in per.items()])
            ctl = ctl.sort_index()
            write_aug_csv(ctl[["id", "text", "label", "source"]], out_dir / f"llm_{mode}_{name}ctl_500.csv")
            print(f"  {mode:8s} {name:8s} kept {per}")
    out = REPO_ROOT / "results_quality"
    out.mkdir(exist_ok=True)
    pd.DataFrame(counts).to_csv(out / "filter_counts.csv", index=False)


if __name__ == "__main__":
    main()
