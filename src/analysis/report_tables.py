"""Tables and figures for the final report.

Usage: python -m src.analysis.report_tables --results-dir results_distilbert [--tag distilbert]

Writes report/figs/ruler_{tag}.pdf and results_summary/{tag}_*.csv:
* summary: every run's macro-F1, minority F1, Business/Sci-Tech F1 and 95% bootstrap CI (if stored)
* exchange: exchange rate per run, by ``src.analysis.exchange_rate`` (macro and minority F1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.exchange_rate import build_ruler, exchange_rates, load_results, summarize
from src.utils import REPO_ROOT

STYLE = {"real": ("k", "o", "real (ruler)"), "oversample": ("tab:gray", "s", "oversample"),
         "eda": ("tab:brown", "v", "EDA"), "backtranslate": ("tab:purple", "^", "back-translation"),
         "llm_zeroshot": ("tab:blue", "D", "LLM zero-shot"), "llm_fewshot": ("tab:red", "P", "LLM few-shot")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--tag", required=True)
    a = p.parse_args(argv)
    rd = REPO_ROOT / a.results_dir
    out = REPO_ROOT / "results_summary"
    out.mkdir(exist_ok=True)
    figd = REPO_ROOT / "report" / "figs"
    figd.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(rd.glob("*.json")):
        r = json.loads(f.read_text())
        b = r.get("boot_macro_f1")
        rows.append({"run_name": r["run_name"], "n_extra": r["n_extra_per_class"],
                     "macro_f1": r["macro_f1"], "minority_f1": r["minority_f1"],
                     "f1_business": r["per_class"]["Business"]["f1"], "f1_scitech": r["per_class"]["Sci/Tech"]["f1"],
                     "rec_business": r["per_class"]["Business"]["recall"], "rec_scitech": r["per_class"]["Sci/Tech"]["recall"],
                     "prec_business": r["per_class"]["Business"]["precision"], "prec_scitech": r["per_class"]["Sci/Tech"]["precision"],
                     "ci_lo": np.percentile(b, 2.5) if b else np.nan, "ci_hi": np.percentile(b, 97.5) if b else np.nan,
                     "biz_as_sci": r["confusion_matrix"][2][3], "sci_as_biz": r["confusion_matrix"][3][2],
                     "biz_as_world": r["confusion_matrix"][2][0], "sci_as_world": r["confusion_matrix"][3][0]})
    summ = pd.DataFrame(rows).sort_values(["run_name"])
    summ.to_csv(out / f"{a.tag}_summary.csv", index=False)
    print(summ.round(4).to_string(index=False))

    df = load_results(rd)
    for metric in ("macro_f1", "minority_f1"):
        s = summarize(df, metric)
        ruler, rr = build_ruler(s, 50)
        ex = exchange_rates(s, ruler, 50)
        ex.to_csv(out / f"{a.tag}_exchange_{metric}.csv", index=False)
        print(f"\n== {metric} ruler monotone={ruler.monotone}")
        print(rr[["run_name", "real_per_class", "metric_mean"]].round(4).to_string(index=False))
        print(ex[["run_name", "n_extra_per_class", "metric_mean", "status", "n_star", "exchange_rate"]]
              .round(3).to_string(index=False))

        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for meth, (c, m, lab) in STYLE.items():
            if meth == "real":
                d = s[s["run_name"].str.match(r"^(none|real_\d+)$")].copy()
            else:
                d = s[s["method"] == meth].copy()
            if d.empty:
                continue
            d["x"] = 50 + d["n_extra_per_class"]
            d = d.sort_values("x")
            ax.plot(d["x"], d["metric_mean"], color=c, marker=m, ms=4, lw=1.2 if meth == "real" else 1,
                    ls="-" if meth == "real" else "--", label=lab)
        ax.set_xscale("log")
        ax.set_xlabel("training examples per rare class (50 real + extra)")
        ax.set_ylabel("test " + ("macro-F1" if metric == "macro_f1" else "rare-class F1"))
        ax.grid(alpha=.3, which="both", lw=.4)
        ax.legend(fontsize=6, loc="lower right")
        fig.tight_layout()
        fig.savefig(figd / f"ruler_{a.tag}_{metric}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
