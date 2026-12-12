#!/usr/bin/env bash
# Rebuild filter sets, then run all probe grids and the coverage statistics (CPU).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY -m src.quality.run_filters > logs/filters.log 2>&1; echo "filters done $(date)"
F=$(ls data/aug/filtered/*.csv)
E=$(ls data/aug/eda_*.csv data/aug/backtranslate_*.csv)
$PY -m src.analysis.probe --features distilbert --runs $E $F > logs/probe_d3.log 2>&1; echo "distilbert done $(date)"
B="none real_50 real_150 real_450 real_950 real_1950 oversample_50 oversample_150 oversample_450 oversample_950 oversample_1950 eda_50 eda_150 eda_450 eda_950 eda_1950 backtranslate_50 backtranslate_150 backtranslate_450 backtranslate_950 backtranslate_1950 llm_fewshot_50 llm_fewshot_150 llm_fewshot_450 llm_fewshot_500 llm_zeroshot_50 llm_zeroshot_150 llm_zeroshot_450 llm_zeroshot_500"
$PY -m src.analysis.probe --features distilbert --balanced --runs $B > logs/probe_b3.log 2>&1; echo "balanced done $(date)"
$PY -m src.quality.coverage > logs/coverage.log 2>&1; echo "coverage done $(date)"
$PY -m src.analysis.probe --features tfidf --all > logs/probe_t3.log 2>&1; echo "tfidf done $(date)"
echo "ALL DONE $(date)"
