"""Contract 4: the exchange rate (how many real examples one extra example is worth).

Usage:
    python -m src.analysis.exchange_rate [--results-dir results] [--metric macro_f1|minority_f1]
                                         [--out results/exchange_rate.csv]

1. Reads every ``{results_dir}/*.json`` written by ``src.train``. Runs are grouped by
   ``run_name``; the method is the run name minus its trailing ``_{n}``.
2. The **ruler** uses the ``none`` and ``real_*`` runs: mean test metric over seeds
   against the total number of real examples per minority class
   (``50 + n_extra_per_class``), interpolated linearly in log10(x).
   If noise makes the ruler non-monotone, its running maximum is used, so the inverse
   gives the *smallest* real count that reaches a given score; a warning is printed.
3. For every other run, it finds the real count ``n*`` whose ruler score equals the run's
   mean score and reports ``exchange_rate = (n* - 50) / n_extra_per_class``.
   Below the ruler's lowest point (worse than no extra data) or above its highest
   (better than 2,000 real) it reports ``below_ruler`` / ``above_ruler`` and leaves
   ``n_star`` and ``exchange_rate`` empty instead of extrapolating.

Output CSV columns: method, run_name, n_extra_per_class, n_seeds, metric_mean, metric_std,
status (ok / below_ruler / above_ruler), n_star, exchange_rate, ruler_min, ruler_max.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import load_config, parse_run_name, resolve


def load_results(results_dir: str | Path) -> pd.DataFrame:
    """One row per results JSON: run_name, method, seed, n_extra_per_class, macro_f1, minority_f1."""
    rows = []
    for path in sorted(Path(results_dir).glob("*.json")):
        r = json.loads(path.read_text())
        if "run_name" not in r or "macro_f1" not in r:
            continue
        method, _ = parse_run_name(r["run_name"])
        rows.append({"run_name": r["run_name"], "method": method, "seed": r["seed"],
                     "n_extra_per_class": float(r["n_extra_per_class"]),
                     "macro_f1": r["macro_f1"], "minority_f1": r.get("minority_f1", np.nan)})
    return pd.DataFrame(rows, columns=["run_name", "method", "seed", "n_extra_per_class",
                                       "macro_f1", "minority_f1"])


def is_ruler_run(run_name: str) -> bool:
    return run_name == "none" or run_name.startswith("none_") or run_name.startswith("real_")


def summarize(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean / std of ``metric`` over seeds for each run_name."""
    g = df.groupby(["method", "run_name"], as_index=False)
    return g.agg(n_extra_per_class=("n_extra_per_class", "mean"), n_seeds=("seed", "nunique"),
                 metric_mean=(metric, "mean"), metric_std=(metric, "std"))


class Ruler:
    """Monotone (running-max) piecewise-linear map between log10(real count) and score."""

    def __init__(self, real_counts: np.ndarray, scores: np.ndarray):
        order = np.argsort(real_counts)
        self.x = np.asarray(real_counts, float)[order]
        self.raw = np.asarray(scores, float)[order]
        self.y = np.maximum.accumulate(self.raw)
        self.logx = np.log10(self.x)
        self.monotone = bool(np.all(np.diff(self.raw) >= 0))

    @property
    def lo(self) -> float:
        return float(self.y[0])

    @property
    def hi(self) -> float:
        return float(self.y[-1])

    def invert(self, score: float) -> tuple[str, float | None]:
        """Return (status, n*) for a score; n* is None outside the ruler's range."""
        if score < self.lo:
            return "below_ruler", None
        if score > self.hi:
            return "above_ruler", None
        i = int(np.argmax(self.y >= score))           # first point reaching the score
        if i == 0:
            return "ok", float(self.x[0])
        t = (score - self.y[i - 1]) / (self.y[i] - self.y[i - 1])
        return "ok", float(10 ** (self.logx[i - 1] + t * (self.logx[i] - self.logx[i - 1])))


def build_ruler(summary: pd.DataFrame, base_real: int) -> tuple[Ruler, pd.DataFrame]:
    rs = summary[summary["run_name"].map(is_ruler_run)].copy()
    if rs["n_extra_per_class"].nunique() < 2:
        raise SystemExit("Need at least two ruler points (none and real_* results) to build the ruler.")
    rs["real_per_class"] = base_real + rs["n_extra_per_class"]
    rs = rs.sort_values("real_per_class")
    return Ruler(rs["real_per_class"].to_numpy(), rs["metric_mean"].to_numpy()), rs


def exchange_rates(summary: pd.DataFrame, ruler: Ruler, base_real: int) -> pd.DataFrame:
    rows = []
    for _, r in summary[~summary["run_name"].map(is_ruler_run)].iterrows():
        status, n_star = ruler.invert(r["metric_mean"])
        n = r["n_extra_per_class"]
        rate = (n_star - base_real) / n if (n_star is not None and n > 0) else None
        rows.append({**r.to_dict(), "status": status, "n_star": n_star, "exchange_rate": rate,
                     "ruler_min": ruler.lo, "ruler_max": ruler.hi})
    cols = ["method", "run_name", "n_extra_per_class", "n_seeds", "metric_mean", "metric_std",
            "status", "n_star", "exchange_rate", "ruler_min", "ruler_max"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values(["method", "n_extra_per_class"]).reset_index(drop=True)


def _fmt(v, spec):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def main(argv: list[str] | None = None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--metric", default=None, choices=["macro_f1", "minority_f1"])
    p.add_argument("--out", default=None, help="CSV path (default: {results_dir}/exchange_rate_{metric}.csv)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    metric = args.metric or cfg.get("analysis", {}).get("metric", "macro_f1")
    base_real = cfg["data"]["minority_train_per_class"]
    results_dir = resolve(args.results_dir or cfg["paths"]["results_dir"])

    df = load_results(results_dir)
    if df.empty:
        raise SystemExit(f"No results found in {results_dir}")
    summary = summarize(df, metric)
    ruler, ruler_rows = build_ruler(summary, base_real)

    print(f"Ruler ({metric}, mean over seeds):")
    for _, r in ruler_rows.iterrows():
        print(f"  {int(r['real_per_class']):>5} real/class  {r['metric_mean']:.4f} "
              f"± {_fmt(r['metric_std'], '.4f') or 'n/a'}  ({r['n_seeds']} seeds, {r['run_name']})")
    if not ruler.monotone:
        print("  WARNING: ruler is not monotone; using its running maximum for interpolation.")

    out = exchange_rates(summary, ruler, base_real)
    out_path = Path(args.out) if args.out else results_dir / f"exchange_rate_{metric}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    if out.empty:
        print("\nNo non-ruler runs yet.")
    else:
        table = pd.DataFrame({
            "method": out["method"], "n_extra": out["n_extra_per_class"].map(lambda v: f"{v:g}"),
            "seeds": out["n_seeds"], metric: out["metric_mean"].map(lambda v: f"{v:.4f}"),
            "n*": [_fmt(v, ".0f") or s for v, s in zip(out["n_star"], out["status"])],
            "rate": [_fmt(v, ".3f") or "-" for v in out["exchange_rate"]],
        })
        print("\nExchange rate = (n* - 50) / n_extra  (real examples one extra example is worth)")
        print(table.to_string(index=False))
    print(f"\nWrote {out_path}")
    return out


if __name__ == "__main__":
    main()
