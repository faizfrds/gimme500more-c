#!/usr/bin/env bash
# Probe grids for the qwen3 950/1000 and llama3 generations (CPU).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
N=""
for m in llm_fewshot llm_zeroshot; do for n in 950 1000; do N="$N ${m}_$n"; done; done
for m in llm_fewshot_llama3 llm_zeroshot_llama3; do for n in 50 150 450 500 950 1000; do N="$N ${m}_$n"; done; done
$PY -m src.analysis.probe --features distilbert --runs $N > logs/probe_new_d.log 2>&1; echo "distilbert done $(date)"
$PY -m src.analysis.probe --features distilbert --balanced --runs $N > logs/probe_new_b.log 2>&1; echo "balanced done $(date)"
$PY -m src.analysis.probe --features tfidf --runs $N > logs/probe_new_t.log 2>&1; echo "tfidf done $(date)"
echo "ALL DONE $(date)"
