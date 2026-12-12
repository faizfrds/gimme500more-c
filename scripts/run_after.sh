#!/usr/bin/env bash
# CPU queue after the DistilBERT probe: wait for it and back-translation, then fine-tune key baselines (seed 0),
# then the balanced and TF-IDF probes.
cd "$(dirname "$0")/.."
while pgrep -f "probe --features distilbert --all" >/dev/null; do sleep 20; done
echo "probe done $(date)"
# run baselines fine-tuning while BT still running only one at a time
export TOKENIZERS_PARALLELISM=false
ft() { r=$1; [[ -f results_ftcpu/${r}_s0.json ]] && return; echo "=== ft $r $(date)";
  .venv/bin/python -m src.train --extra data/aug/${r}.csv --seed 0 --run-name $r --cpu --results-dir results_ftcpu > logs/ft_${r}.log 2>&1 && echo "done $r $(date)" || echo "FAILED $r"; }
ft oversample_450
ft eda_450
while pgrep -f "augment.backtranslate" >/dev/null; do sleep 20; done
[[ -f data/aug/backtranslate_450.csv ]] && ft backtranslate_450
B="none real_50 real_150 real_450 real_950 real_1950 oversample_50 oversample_150 oversample_450 oversample_950 oversample_1950 eda_50 eda_150 eda_450 eda_950 eda_1950 llm_fewshot_50 llm_fewshot_150 llm_fewshot_450 llm_fewshot_500 llm_zeroshot_50 llm_zeroshot_150 llm_zeroshot_450 llm_zeroshot_500"
BT=$(ls data/aug/backtranslate_*.csv 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/.csv//' | tr '\n' ' ')
echo "=== probes $(date)"
.venv/bin/python -m src.analysis.probe --features distilbert --runs $BT > logs/probe_d2_bt.log 2>&1
.venv/bin/python -m src.analysis.probe --features distilbert --balanced --runs $B $BT > logs/probe_b2.log 2>&1
.venv/bin/python -m src.analysis.probe --features tfidf --all > logs/probe_t2.log 2>&1
echo "=== all done $(date)"
