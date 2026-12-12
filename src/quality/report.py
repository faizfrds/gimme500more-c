"""Data-quality panel: BM25 closeness to real data, diversity, and label agreement.  OWNER: Person C.

Usage:
    python -m src.quality.report [--n 450] [--methods real llm_fewshot llm_zeroshot eda backtranslate oversample]

For every method's ``data/aug/{method}_{n}.csv`` (both minority classes together):

* **BM25 to train**: the top BM25 score of each extra example against all of ``train.csv``
  (4,100 texts). High = the example is close to something the model already sees
  (copies / paraphrases of the 50 seeds); fresh real data (``real``) is the reference.
* **BM25 to test**: same against ``test.csv``, to check for test leakage; also the share of
  examples whose ROUGE-L to their nearest test text is >= 0.8.
* **Max ROUGE-L to the seeds**: ROUGE-L F of each example to the closest of the 50 real
  training examples of its class (what EDA / back-translation / few-shot prompts start from).
* **Diversity**: self-ROUGE-L (mean pairwise, sample of ``quality.self_rouge_sample_size``;
  lower = more diverse) and distinct-1 / distinct-2.
* **Label agreement**: share of examples a TF-IDF + logistic-regression topic classifier assigns
  to their intended label. The judge is trained on AG News train rows that are in none of our
  splits (10,000 per class; never pool or test), so it is independent of every method.

Writes ``results/quality/quality_summary_{n}.csv`` (one row per method), ``results/quality/quality_rows_{n}.csv``
(per-example scores), and ``figures/quality_bm25.png|pdf`` and ``figures/quality_diversity.png|pdf``.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analysis.plot import BASELINE_COLOR, GRID, LABELS, TEXT, _style  # noqa: E402
from src.quality.filters import default_topic_classifier  # noqa: E402
from src.quality.metrics import bm25_top_scores, distinct_n, rouge_l_to_refs, self_rouge_l  # noqa: E402
from src.utils import MINORITY_LABELS, aug_path, load_config, read_split_csv, resolve  # noqa: E402

DEFAULT_METHODS = ["real", "llm_fewshot", "llm_zeroshot", "eda", "backtranslate", "oversample"]
LABELS_Q = {**LABELS, "real": "Real (held-out pool)"}


def judge_training_rows(cfg, used: pd.DataFrame, per_class: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Official AG News train rows not used by any split, ``per_class`` per label."""
    from datasets import load_dataset
    full = load_dataset(cfg["data"]["hf_dataset"])["train"].to_pandas()
    full["id"] = "train_" + full.index.astype(str)
    full = full[~full["id"].isin(set(used["id"]))]
    return full.sample(frac=1.0, random_state=seed).groupby("label").head(per_class)


def score_method(df, train, test, seeds_by_label, clf, qcfg, seed=0) -> tuple[dict, pd.DataFrame]:
    texts = df["text"].tolist()
    bm_tr = bm25_top_scores(texts, train["text"].tolist(), qcfg["bm25_k1"], qcfg["bm25_b"])
    bm_te, te_idx = bm25_top_scores(texts, test["text"].tolist(), qcfg["bm25_k1"], qcfg["bm25_b"],
                                    return_index=True)
    test_texts = test["text"].tolist()
    # ROUGE-L to the BM25-nearest test text (cheap leakage check)
    rl_test = [rouge_l_to_refs([t], [test_texts[j]])[0] for t, j in zip(texts, te_idx)]
    rl_seed = np.empty(len(df))
    for lab in MINORITY_LABELS:
        m = (df["label"] == lab).to_numpy()
        rl_seed[m] = rouge_l_to_refs(list(np.asarray(texts, dtype=object)[m]), seeds_by_label[lab])
    proba = clf(texts)
    agree = proba.argmax(1) == df["label"].to_numpy()
    rows = df[["id", "label"]].assign(bm25_train=bm_tr, bm25_test=bm_te, rougeL_nearest_test=rl_test,
                                       rougeL_to_seeds=rl_seed, label_agree=agree,
                                       n_words=[len(t.split()) for t in texts])
    summ = {
        "n_rows": len(df), "n_unique_texts": int(df["text"].nunique()),
        "mean_words": float(rows["n_words"].mean()),
        "bm25_train_median": float(np.median(bm_tr)), "bm25_train_mean": float(np.mean(bm_tr)),
        "bm25_test_median": float(np.median(bm_te)),
        "test_leak_rate_rougeL80": float(np.mean(np.asarray(rl_test) >= qcfg["prompt_copy_rouge_l"])),
        "rougeL_to_seeds_mean": float(rl_seed.mean()),
        "self_rougeL": self_rouge_l(texts, qcfg["self_rouge_sample_size"], seed),
        "distinct_1": distinct_n(texts, 1), "distinct_2": distinct_n(texts, 2),
        "label_agreement": float(agree.mean()),
    }
    for lab in MINORITY_LABELS:
        m = (df["label"] == lab).to_numpy()
        summ[f"label_agreement_{lab}"] = float(agree[m].mean())
        summ[f"self_rougeL_{lab}"] = self_rouge_l(list(np.asarray(texts, dtype=object)[m]),
                                                  qcfg["self_rouge_sample_size"] // 2, seed)
    return summ, rows


def _setup_axes(ax):
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_bm25(rows: pd.DataFrame, methods, out_dir: Path, n: int):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    panels = [("bm25_train", "Top BM25 score vs. train set", "higher = closer to data the model already has"),
              ("rougeL_to_seeds", "Max ROUGE-L to the 50 seed examples", "1.0 = exact copy of a seed")]
    for ax, (col, title, sub) in zip(axes, panels):
        vals = rows.loc[rows["method"] != "oversample", col]
        hi = np.percentile(vals, 99.5) if len(vals) else 1
        bins = np.linspace(0, hi * 1.02 if col == "bm25_train" else 1.0, 40)
        for m in methods:
            if m == "oversample":
                continue
            color, _ = _style(m, 0) if m != "real" else ("#1f1f1f", "o")
            v = rows.loc[rows["method"] == m, col].clip(upper=bins[-1])
            ax.hist(v, bins=bins, histtype="step", lw=2, color=color, density=True,
                    label=f"{LABELS_Q.get(m, m)} (median {np.median(v):.2f})")
            ax.axvline(np.median(v), color=color, lw=1, ls=":")
        ax.set_title(f"{title}\n({sub})", fontsize=10)
        ax.set_xlabel(title.split(" vs.")[0] if col == "bm25_train" else "ROUGE-L F")
        ax.set_ylabel("Density")
        _setup_axes(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"How close is the extra data to the 50 real examples? (n = {n} per class; "
                 f"oversampling omitted: every row is an exact copy)", fontsize=11)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"quality_bm25.{ext}", dpi=200)
    plt.close(fig)


def plot_diversity(summary: pd.DataFrame, out_dir: Path, n: int):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    panels = [("self_rougeL", "Self-ROUGE-L (lower = more diverse)"),
              ("distinct_2", "Distinct-2 (higher = more diverse)"),
              ("label_agreement", "Label agreement with a\nTF-IDF topic classifier")]
    ms = summary["method"].tolist()
    colors = [("#1f1f1f" if m == "real" else _style(m, 0)[0]) for m in ms]
    for ax, (col, title) in zip(axes, panels):
        v = summary[col].to_numpy()
        bars = ax.bar(range(len(ms)), v, color=colors, width=0.7)
        for b, x in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{x:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(ms)), [LABELS_Q.get(m, m).replace(" (held-out pool)", "") for m in ms],
                      rotation=30, ha="right", fontsize=9)
        ax.set_title(title, fontsize=10)
        if "real" in ms:
            ax.axhline(summary.loc[summary["method"] == "real", col].iloc[0], color=BASELINE_COLOR, ls="--", lw=1)
        _setup_axes(ax)
    fig.suptitle(f"Diversity and label fidelity of the extra data (n = {n} per class; dashed = real)", fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"quality_diversity.{ext}", dpi=200)
    plt.close(fig)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--n", type=int, default=450)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    qcfg = cfg["quality"]
    sd = resolve(cfg["paths"]["splits_dir"])
    aug_dir = resolve(cfg["paths"]["aug_dir"])
    train, val, test = (read_split_csv(sd / f"{s}.csv") for s in ("train", "val", "test"))
    seeds_by_label = {lab: train.loc[train["label"] == lab, "text"].tolist() for lab in MINORITY_LABELS}
    ref = judge_training_rows(cfg, pd.concat([train, val, read_split_csv(sd / "pool.csv")]))
    clf = default_topic_classifier(ref["text"].tolist(), ref["label"].tolist())

    summaries, all_rows, methods = [], [], []
    for m in args.methods:
        path = aug_path(aug_dir, m, args.n)
        if not path.exists():
            print(f"  missing {path}, skipped")
            continue
        df = read_split_csv(path)
        s, rows = score_method(df, train, test, seeds_by_label, clf, qcfg)
        summaries.append({"method": m, "n_per_class": args.n, **s})
        all_rows.append(rows.assign(method=m))
        methods.append(m)
        print(f"  {m:<15} bm25_train med {s['bm25_train_median']:6.1f}  rougeL_seeds {s['rougeL_to_seeds_mean']:.3f}  "
              f"selfRL {s['self_rougeL']:.3f}  dist2 {s['distinct_2']:.3f}  agree {s['label_agreement']:.3f}  "
              f"test leak {s['test_leak_rate_rougeL80']:.3f}", flush=True)
    summary = pd.DataFrame(summaries)
    rows = pd.concat(all_rows, ignore_index=True)
    out = resolve(cfg["paths"]["results_dir"]) / "quality"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / f"quality_summary_{args.n}.csv", index=False)
    rows.to_csv(out / f"quality_rows_{args.n}.csv", index=False)
    fig_dir = resolve(cfg["paths"]["figures_dir"])
    plot_bm25(rows, methods, fig_dir, args.n)
    plot_diversity(summary, fig_dir, args.n)
    print(f"Wrote {out}/quality_summary_{args.n}.csv and figures/quality_*.png")
    return summary


if __name__ == "__main__":
    main()
