"""Contract 4: the ruler plot.

Usage:
    python -m src.analysis.plot [--results-dir results] [--out-dir figures] [--name ruler]

Two panels: test macro-F1 and minority-class F1 (mean of Business and Sci/Tech F1)
against extra examples per minority class (log x). One line per method (real, oversample,
eda, backtranslate, llm_*), mean ± std over seeds (shaded band). The no-extra-data
baseline (run ``none``) is a dashed gray horizontal line with a gray std band.
Saves ``{out_dir}/{name}.png`` and ``{out_dir}/{name}.pdf``.
"""
from __future__ import annotations

import argparse

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.analysis.exchange_rate import load_results  # noqa: E402
from src.utils import load_config, resolve  # noqa: E402

# Fixed color + marker per method, so a method looks the same in every figure.
# Colors are slots 1-8 of the validated categorical palette, in order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_ORDER = ["real", "llm_fewshot", "llm_zeroshot", "oversample", "eda", "backtranslate",
                "llm_fewshot_llama3", "llm_zeroshot_llama3"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LABELS = {"real": "Real data (ruler)", "llm_fewshot": "Qwen3 few-shot", "llm_zeroshot": "Qwen3 zero-shot",
          "oversample": "Oversampling", "eda": "EDA", "backtranslate": "Back-translation",
          "llm_fewshot_llama3": "Llama 3 few-shot", "llm_zeroshot_llama3": "Llama 3 zero-shot"}
BASELINE_COLOR = "#7a7a7a"
TEXT = "#1f1f1f"
GRID = "#e4e4e4"

PANELS = [("macro_f1", "Test macro-F1 (4 classes)"),
          ("minority_f1", "Minority-class F1 (mean of Business, Sci/Tech)")]


def _style(m: str, i_other: int) -> tuple[str, str]:
    slot = METHOD_ORDER.index(m) if m in METHOD_ORDER else len(METHOD_ORDER) + i_other
    return (PALETTE[slot] if slot < len(PALETTE) else BASELINE_COLOR), MARKERS[slot % len(MARKERS)]


def plot_ruler(df, out_dir, name: str = "ruler"):
    """Draw and save the ruler figure from a load_results() frame. Returns the saved paths."""
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    methods += sorted(set(df["method"]) - set(METHOD_ORDER) - {"none"})
    base = df[df["method"] == "none"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b5b5b5", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
    for ax, (metric, ylabel) in zip(axes, PANELS):
        n_other = 0
        for m in methods:
            if m not in METHOD_ORDER:
                n_other += 1
            color, marker = _style(m, n_other - 1)
            g = (df[df["method"] == m].groupby("n_extra_per_class")[metric]
                 .agg(["mean", "std", "count"]).reset_index().sort_values("n_extra_per_class"))
            g = g[g["n_extra_per_class"] > 0]
            if g.empty:
                continue
            x, mu, sd = g["n_extra_per_class"], g["mean"], g["std"].fillna(0)
            ax.plot(x, mu, color=color, marker=marker, lw=2, ms=6, label=LABELS.get(m, m),
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0, zorder=2)
            ax.errorbar(x, mu, yerr=sd, fmt="none", ecolor=color, elinewidth=1, capsize=3, zorder=3)
        if not base.empty:
            mu, sd = base[metric].mean(), base[metric].std()
            sd = 0.0 if sd != sd else sd
            ax.axhline(mu, color=BASELINE_COLOR, ls="--", lw=1.5, label="No extra data (50 real)", zorder=1)
            ax.axhspan(mu - sd, mu + sd, color=BASELINE_COLOR, alpha=0.12, lw=0, zorder=0)
        ax.set_xscale("log")
        ticks = sorted(set(df.loc[df["n_extra_per_class"] > 0, "n_extra_per_class"]))
        if ticks:
            # label a tick only if it is not crowded by the previous labelled one (e.g. 450 vs 500)
            labels, last = [], None
            for t in ticks:
                show = last is None or t / last > 1.25
                labels.append(f"{t:g}" if show else "")
                last = t if show else last
            ax.set_xticks(ticks, labels)
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("Extra examples per minority class (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" (")[0] + " vs. extra data")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), frameon=False)
    n_seeds = int(df["seed"].nunique())
    fig.suptitle(f"How much is extra minority-class data worth? (mean ± std over {n_seeds} seed"
                 f"{'s' if n_seeds != 1 else ''})", fontsize=12)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main(argv: list[str] | None = None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--name", default="ruler")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    df = load_results(resolve(args.results_dir or cfg["paths"]["results_dir"]))
    if df.empty:
        raise SystemExit("No results to plot.")
    paths = plot_ruler(df, resolve(args.out_dir or cfg["paths"]["figures_dir"]), args.name)
    for path in paths:
        print(f"Wrote {path}")
    return paths


if __name__ == "__main__":
    main()
