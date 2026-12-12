"""Write the report's generated LaTeX: report/tab_probe.tex, tab_quality.tex, tab_filter.tex, numbers.tex.

Usage: python -m src.analysis.report_tex   (after report_tables for ft, distilbert, distilbert_bal, tfidf)
Missing results are printed as "--", so the report compiles at any stage.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.exchange_rate import Ruler
from src.utils import REPO_ROOT

REP = REPO_ROOT / "report"


def load_dir(d):
    out = {}
    for f in (REPO_ROOT / d).glob("*.json"):
        r = json.loads(f.read_text())
        out[r["run_name"]] = r
    return out


def ruler_for(res):
    names = ["none"] + [f"real_{n}" for n in (50, 150, 450, 950, 1950)]
    if not all(n in res for n in names):
        return None
    return Ruler(np.array([50, 100, 200, 500, 1000, 2000]), np.array([res[n]["macro_f1"] for n in names]))


def rate(res, R, run):
    if R is None or run not in res:
        return None
    st, ns = R.invert(res[run]["macro_f1"])
    if ns is None:
        return st
    return (ns - 50) / res[run]["n_extra_per_class"]


def fmt_rate(v):
    if v is None:
        return "--"
    if isinstance(v, str):
        return "$<$0" if v == "below_ruler" else "$>$1950"
    return f"{v:.2f}"


def f1(res, run):
    return f"{res[run]['macro_f1']:.3f}" if run in res else "--"


def tab_probe():
    D, B, T = load_dir("results_distilbert"), load_dir("results_distilbert_bal"), load_dir("results_tfidf")
    RD, RB, RT = ruler_for(D), ruler_for(B), ruler_for(T)
    L = [r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{5pt}
\caption{\textbf{Probe classifiers}, all methods: test macro-F1 and exchange rate (rate) at $n$ extra examples per rare class. ``bal.'': the frozen DistilBERT probe with balanced class weights (its own ruler). Real rows give the ruler; $<$0: worse than no extra data.}
\label{tab:probe}
\begin{tabular}{@{}lr cc cc cc@{}}
\toprule
& & \multicolumn{2}{c}{DistilBERT probe} & \multicolumn{2}{c}{\quad bal.} & \multicolumn{2}{c}{TF-IDF probe} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8}
Extra data & $n$ & F1 & rate & F1 & rate & F1 & rate \\
\midrule"""]
    L.append(f"none & 0 & {f1(D,'none')} & -- & {f1(B,'none')} & -- & {f1(T,'none')} & -- \\\\")
    for n in (50, 150, 450, 1950):
        r = f"real_{n}"
        L.append(f"real & {n} & {f1(D,r)} & (1) & {f1(B,r)} & (1) & {f1(T,r)} & (1) \\\\")
    for meth, lab, sizes in [("oversample", "oversample", (50, 150, 450, 1950)), ("eda", "EDA", (50, 150, 450, 1950)),
                             ("backtranslate", "back-transl.", (50, 150, 450)),
                             ("llm_zeroshot", "LLM zero-shot", (50, 150, 450, 500)),
                             ("llm_fewshot", "LLM few-shot", (50, 150, 450, 500))]:
        L.append(r"\midrule")
        for n in sizes:
            r = f"{meth}_{n}"
            L.append(f"{lab} & {n} & {f1(D,r)} & {fmt_rate(rate(D,RD,r))} & {f1(B,r)} & {fmt_rate(rate(B,RB,r))} & "
                     f"{f1(T,r)} & {fmt_rate(rate(T,RT,r))} \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{table*}""")
    (REP / "tab_probe.tex").write_text("\n".join(L) + "\n")
    return D, B, T, RD, RB, RT


def tab_quality():
    q = pd.read_csv(REPO_ROOT / "results_quality" / "quality.csv")
    g = q.groupby("method").mean(numeric_only=True)
    order = [("real_450", "real"), ("oversample_450", "oversample"), ("eda_450", "EDA"),
             ("backtranslate_450", "back-transl."), ("llm_zeroshot_450", "LLM zero-shot"),
             ("llm_fewshot_450", "LLM few-shot")]
    L = [r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\caption{\textbf{Data quality} of 450 extra examples per rare class (mean of the two classes). Copy: mean ROUGE-L to the row's own prompt examples (few-shot), its own source (oversample/EDA/back-transl.) or the nearest of the 50 seeds (real, zero-shot). Self-R: mean pairwise ROUGE-L (lower = more diverse). Dist-2: distinct bigrams. BM25: best match among all other real train+pool text. Cov.: gain in validation-snippet coverage over the 50 seeds alone. Words: mean length.}
\label{tab:quality}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Extra data & Copy & Self-R$\downarrow$ & Dist-2$\uparrow$ & BM25 & Cov.$\uparrow$ & Words \\
\midrule"""]
    for m, lab in order:
        if m not in g.index:
            L.append(f"{lab} & -- & -- & -- & -- & -- & -- \\\\")
            continue
        r = g.loc[m]
        L.append(f"{lab} & {r.copy_rougeL:.2f} & {r.self_rougeL:.3f} & {r.distinct2:.2f} & {r.bm25_real:.0f} & "
                 f"{r.coverage_gain:.1f} & {r.avg_words:.0f} \\\\")
    L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    (REP / "tab_quality.tex").write_text("\n".join(L) + "\n")


def tab_filter(D, T, RD, RT):
    counts = pd.read_csv(REPO_ROOT / "results_quality" / "filter_counts.csv")

    def ci(res, run):
        if run not in res:
            return "--"
        b = res[run].get("boot_macro_f1")
        return f"{res[run]['macro_f1']:.3f}"

    L = [r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{2.5pt}
\caption{\textbf{Filter ablation} on the 500-per-class LLM sets: test macro-F1 of the filtered set (filt.) vs.\ a size-matched random subset of the unfiltered set (ctl.). Kept: examples per class (Business/Sci-Tech). The prompt-copy filter removed nothing. Typical 95\% bootstrap half-width: \cihw.}
\label{tab:filter}
\begin{tabular}{@{}llc cc cc@{}}
\toprule
& & & \multicolumn{2}{c}{DistilBERT probe} & \multicolumn{2}{c}{TF-IDF probe} \\
\cmidrule(lr){4-5}\cmidrule(l){6-7}
Mode & Filter & Kept & filt. & ctl. & filt. & ctl. \\
\midrule"""]
    for mode, lab in (("zeroshot", "zero-shot"), ("fewshot", "few-shot")):
        L.append(f"{lab} & none & 500/500 & {f1(D, f'llm_{mode}_500')} & & {f1(T, f'llm_{mode}_500')} & \\\\")
        for filt, flab in (("dedup", "near-dup"), ("ontopic", "off-topic"), ("all", "all")):
            c = counts[(counts["mode"] == mode) & (counts["filter"] == filt)].iloc[0]
            a, b = f"llm_{mode}_{filt}_500", f"llm_{mode}_{filt}ctl_500"
            L.append(f" & {flab} & {c.kept_business}/{c.kept_scitech} & {ci(D,a)} & {ci(D,b)} & {ci(T,a)} & {ci(T,b)} \\\\")
        if mode == "zeroshot":
            L.append(r"\midrule")
    L.append(r"""\bottomrule
\end{tabular}
\end{table}""")
    (REP / "tab_filter.tex").write_text("\n".join(L) + "\n")


def numbers(D, B, T, RD, RB, RT):
    def m(name, val):
        return f"\\newcommand{{\\{name}}}{{{val}}}\n"

    s = ""
    s += m("balnone", f1(B, "none"))
    llm = [B[r]["macro_f1"] - B["none"]["macro_f1"] for r in
           ("llm_fewshot_50", "llm_fewshot_150", "llm_fewshot_450", "llm_fewshot_500", "llm_zeroshot_50",
            "llm_zeroshot_150", "llm_zeroshot_450", "llm_zeroshot_500") if r in B and "none" in B]
    s += m("balllm", f"{100*min(llm):+.1f} to {100*max(llm):+.1f} points" if llm else "--")
    s += m("balreal", f"{100*(B['real_450']['macro_f1']-B['none']['macro_f1']):+.1f} points at $n{{=}}450$"
           if "real_450" in B and "none" in B else "--")
    s += m("tfidffs", fmt_rate(rate(T, RT, "llm_fewshot_450")))
    s += m("tfidfzs", fmt_rate(rate(T, RT, "llm_zeroshot_450")))
    s += m("tfidfeda", fmt_rate(rate(T, RT, "eda_450")))
    s += m("tfidfos", fmt_rate(rate(T, RT, "oversample_450")))
    s += m("tfidfbt", fmt_rate(rate(T, RT, "backtranslate_450")))
    hw = [(np.percentile(r["boot_macro_f1"], 97.5) - np.percentile(r["boot_macro_f1"], 2.5)) / 2
          for r in list(D.values()) + list(T.values()) if r.get("boot_macro_f1")]
    s += m("cihw", f"$\\pm${np.median(hw):.3f}" if hw else "--")
    (REP / "numbers.tex").write_text(s)
    print(s)


def main():
    D, B, T, RD, RB, RT = tab_probe()
    tab_quality()
    tab_filter(D, T, RD, RT)
    numbers(D, B, T, RD, RB, RT)


if __name__ == "__main__":
    main()
