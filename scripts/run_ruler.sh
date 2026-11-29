#!/usr/bin/env bash
# Train the ruler: the no-extra baseline plus every real top-up size, for every seed.
#
# Usage: bash scripts/run_ruler.sh [extra args passed to src.train, e.g. --max-train 200 --cpu]
# Env:   SEEDS="0 1 2"  SIZES="50 150 450 950 1950"  CONFIG=configs/default.yaml  FORCE=1
#
# Needs data/splits/ and data/aug/real_*.csv (run make_splits and real_topup first).
# Skips runs whose results/{run_name}_s{seed}.json already exists unless FORCE=1.
set -eo pipefail  # no -u: empty "$@" breaks under bash 3.2 (macOS)
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-"0 1 2"}
SIZES=${SIZES:-"50 150 450 950 1950"}
CONFIG=${CONFIG:-configs/default.yaml}
PY=${PYTHON:-python}

run() {  # run <run_name> <extra>
  local name=$1 extra=$2
  for seed in $SEEDS; do
    out="results/${name}_s${seed}.json"
    if [[ -f "$out" && -z "${FORCE:-}" ]]; then
      echo "skip $out (exists)"; continue
    fi
    echo "=== $name seed $seed ==="
    "$PY" -m src.train --extra "$extra" --seed "$seed" --run-name "$name" --config "$CONFIG" "${@:3}"
  done
}

run none none "$@"
for n in $SIZES; do
  f="data/aug/real_${n}.csv"
  [[ -f "$f" ]] || { echo "missing $f; run: python -m src.data.real_topup"; exit 1; }
  run "real_${n}" "$f" "$@"
done

"$PY" -m src.analysis.plot --config "$CONFIG"
