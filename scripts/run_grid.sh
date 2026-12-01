#!/usr/bin/env bash
# Train every (method, n) for the poster, in priority order, then refresh the analysis.
#
# Usage: bash scripts/run_grid.sh [extra args passed to src.train]
# Env:   SEEDS="0"  FORCE=1 (rerun existing results)
#
# Order: ruler (none + real_*), LLM pools, baselines at the sizes shared with the LLM pools
# (50/150/450), then the larger sizes. Missing aug files are skipped with a message (rerun
# later to pick them up). After every run, exchange_rate.py and plot.py are refreshed, so the
# figures in figures/ are always up to date.
set -eo pipefail
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0"}
PY=${PYTHON:-python}
mkdir -p logs results

QUEUE=(none)
for n in 50 150 450 950 1950; do QUEUE+=("real_$n"); done
for n in 50 150 450; do QUEUE+=("llm_fewshot_$n" "llm_zeroshot_$n"); done
for n in 50 150 450; do QUEUE+=("oversample_$n" "eda_$n" "backtranslate_$n"); done
QUEUE+=(llm_fewshot_500 llm_zeroshot_500)
for n in 950 1950; do QUEUE+=("oversample_$n" "eda_$n" "backtranslate_$n"); done

refresh() {
  "$PY" -m src.analysis.exchange_rate --metric macro_f1 >/dev/null 2>&1 || true
  "$PY" -m src.analysis.exchange_rate --metric minority_f1 >/dev/null 2>&1 || true
  "$PY" -m src.analysis.plot >/dev/null 2>&1 || true
}

for seed in $SEEDS; do
  for name in "${QUEUE[@]}"; do
    out="results/${name}_s${seed}.json"
    if [[ -f "$out" && -z "${FORCE:-}" ]]; then echo "skip $out (exists)"; continue; fi
    if [[ "$name" == none ]]; then extra=none; else extra="data/aug/${name}.csv"; fi
    if [[ "$extra" != none && ! -f "$extra" ]]; then echo "missing $extra, skipping for now"; continue; fi
    # share the CPU with back-translation if it is still running (avoids thread oversubscription)
    if pgrep -f "^python -m src.augment.backtranslate" >/dev/null; then export OMP_NUM_THREADS=2; else export OMP_NUM_THREADS=$(nproc); fi
    echo "=== $(date -u +%H:%M) $name seed $seed (threads $OMP_NUM_THREADS) ==="
    "$PY" -m src.train --extra "$extra" --seed "$seed" --run-name "$name" "$@" \
      > "logs/${name}_s${seed}.log" 2>&1 && tail -1 "logs/${name}_s${seed}.log" \
      || echo "FAILED $name seed $seed (see logs/${name}_s${seed}.log)"
    refresh
  done
done
echo "grid done $(date -u +%H:%M)"
