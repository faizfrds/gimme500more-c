#!/usr/bin/env bash
# Sequential CPU fine-tuning queue (seed 0) for the key conditions; skips finished runs.
# Usage: nohup bash scripts/run_finetune_queue.sh > logs/ft_queue.log 2>&1 &
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false
RUNS=${RUNS:-"none real_450 llm_fewshot_450 llm_zeroshot_450 real_150 real_950 oversample_450 eda_450 backtranslate_450 real_1950"}
for r in $RUNS; do
  [[ -f results/${r}_s0.json ]] && { echo "skip $r"; continue; }
  extra=none; [[ $r != none ]] && extra=data/aug/${r}.csv
  echo "=== $r $(date)"
  .venv/bin/python -m src.train --extra "$extra" --seed 0 --run-name "$r" --cpu > logs/ft_${r}.log 2>&1 \
    && echo "done $r $(date) $(.venv/bin/python -c "import json;d=json.load(open('results/${r}_s0.json'));print(round(d['macro_f1'],4),round(d['minority_f1'],4))")" \
    || echo "FAILED $r"
done
echo "=== queue finished $(date)"
