"""Figures for the final report (report/figs/).

Usage: python -m src.analysis.report_figs

* fig_ruler.pdf   fine-tuned DistilBERT (3 seeds, mean +- sd): real ruler and LLM curves, macro-F1
* fig_rates.pdf   exchange rate vs n extra per class: fine-tuning (LLM) and the two probes (all methods)
"""
from __future__ import annotations

import collections
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import REPO_ROOT

FIG = REPO_ROOT / "report" / "figs"
COL = {"real": "k", "llm_fewshot": "tab:red", "llm_zeroshot": "tab:blue", "oversample": "tab:gray",
       "eda": "tab:brown", "backtranslate": "tab:purple", "llm_fewshot_llama3": "tab:orange",
       "llm_zeroshot_llama3": "tab:cyan"}
MRK = {"real": "o", "llm_fewshot": "P", "llm_zeroshot": "D", "oversample": "s", "eda": "v", "backtranslate": "^",
       "llm_fewshot_llama3": "P", "llm_zeroshot_llama3": "D"}
LAB = {"real": "real (ruler)", "llm_fewshot": "Qwen3 few-shot", "llm_zeroshot": "Qwen3 zero-shot",
       "oversample": "oversample", "eda": "EDA", "backtranslate": "back-transl.",
       "llm_fewshot_llama3": "Llama 3 few-shot", "llm_zeroshot_llama3": "Llama 3 zero-shot"}

plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "pdf.fonttype": 42})


def load(dirname):
    g = collections.defaultdict(list)
    for f in (REPO_ROOT / dirname).glob("*.json"):
        d = json.loads(f.read_text())
        g[d["run_name"]].append(d)
    return g


def fig_ruler():
    g = load("results_ft")
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for meth, names in [("real", ["none"] + [f"real_{n}" for n in (50, 150, 450, 950, 1950)]),
                        ("llm_zeroshot", ["none"] + [f"llm_zeroshot_{n}" for n in (50, 150, 450, 500, 950, 1000)]),
                        ("llm_fewshot", ["none"] + [f"llm_fewshot_{n}" for n in (50, 150, 450, 500, 950, 1000)]),
                        ("llm_zeroshot_llama3", ["none"] + [f"llm_zeroshot_llama3_{n}" for n in (50, 150, 450, 500, 950, 1000)]),
                        ("llm_fewshot_llama3", ["none"] + [f"llm_fewshot_llama3_{n}" for n in (50, 150, 450, 500, 950, 1000)])]:
        x = [50 + g[n][0]["n_extra_per_class"] for n in names]
        m = [np.mean([d["macro_f1"] for d in g[n]]) for n in names]
        s = [np.std([d["macro_f1"] for d in g[n]], ddof=1) for n in names]
        ax.errorbar(x, m, yerr=s, color=COL[meth], marker=MRK[meth], ms=3.5, lw=1, capsize=2,
                    ls="-" if meth == "real" else (":" if "llama3" in meth else "--"), label=LAB[meth])
    # illustrate the exchange-rate construction for few-shot n=450
    from src.analysis.exchange_rate import Ruler
    names = ["none"] + [f"real_{n}" for n in (50, 150, 450, 950, 1950)]
    R = Ruler(np.array([50, 100, 200, 500, 1000, 2000]), np.array([np.mean([d["macro_f1"] for d in g[n]]) for n in names]))
    f = np.mean([d["macro_f1"] for d in g["llm_fewshot_450"]])
    _, ns = R.invert(f)
    ax.annotate("", xy=(ns, f), xytext=(500, f), arrowprops=dict(arrowstyle="->", color="tab:red", lw=.8))
    ax.plot([ns, ns], [0.72, f], color="tab:red", lw=.6, ls=":")
    ax.text(ns * 1.05, 0.735, f"$n^*\\!\\approx${ns:.0f}", color="tab:red", fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("examples per rare class (50 real + extra)")
    ax.set_ylabel("test macro-F1 (fine-tuned)")
    ax.set_ylim(0.72, 0.925)
    ax.grid(alpha=.3, which="both", lw=.4)
    ax.legend(loc="lower right", frameon=False, fontsize=5.5)
    fig.tight_layout(pad=0.2)
    fig.savefig(FIG / "fig_ruler.pdf")


def fig_rates():
    fig, axs = plt.subplots(1, 3, figsize=(6.9, 2.15), sharey=False)
    panels = [("ft", "fine-tuned DistilBERT (3 seeds)"), ("distilbert", "frozen DistilBERT probe"),
              ("tfidf", "TF-IDF probe")]
    for ax, (tag, title) in zip(axs, panels):
        df = pd.read_csv(REPO_ROOT / "results_summary" / f"{tag}_exchange_macro_f1.csv")
        df = df[~df["run_name"].str.contains(r"_(copy|dedup|ontopic|all)(ctl)?_")]
        for meth in ("oversample", "eda", "backtranslate", "llm_zeroshot", "llm_fewshot",
                     "llm_zeroshot_llama3", "llm_fewshot_llama3"):
            d = df[df["method"] == meth].sort_values("n_extra_per_class")
            if d.empty:
                continue
            ax.plot(d["n_extra_per_class"], d["exchange_rate"], color=COL[meth], marker=MRK[meth], ms=3,
                    lw=1, ls="--" if "llama3" in meth else "-", label=LAB[meth])
        ax.set_xscale("log")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("extra examples per rare class $n$")
        ax.grid(alpha=.3, which="both", lw=.4)
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("exchange rate (real per extra)")
    h, l = axs[2].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, frameon=False, fontsize=6, handlelength=2.2)
    fig.tight_layout(pad=0.2, rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "fig_rates.pdf")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig_ruler()
    fig_rates()


if __name__ == "__main__":
    main()
