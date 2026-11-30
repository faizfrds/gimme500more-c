#!/usr/bin/env bash
# Overnight LLM generation: few-shot then zero-shot, 500 per minority class each, via Ollama.
#
# Usage: bash scripts/run_generation.sh            (foreground)
#        nohup caffeinate -i bash scripts/run_generation.sh > data/generated/run.log 2>&1 &   (overnight)
# Env:   PER_CLASS=500  MODEL=qwen3:8b  PYTHON=python
#
# Safe to rerun: each mode resumes from data/generated/llm_{mode}_raw.csv, and a mode that
# crashes does not stop the next one.
cd "$(dirname "$0")/.."
PER_CLASS=${PER_CLASS:-500}
PY=${PYTHON:-python}
EXTRA=()
[[ -n "${MODEL:-}" ]] && EXTRA=(--model "$MODEL")

for mode in fewshot zeroshot; do
  echo "=== $mode: $(date) ==="
  "$PY" -m src.generate.generate --mode "$mode" --per-class "$PER_CLASS" "${EXTRA[@]}" || echo "!!! $mode exited with an error"
done
echo "=== done: $(date) ==="
