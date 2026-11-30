# gimme500more: what is LLM-generated training data worth for rare classes?

CS 682 class project. We cut two AG News classes (Business, Sci/Tech) down to 50 training
examples each, add extra data for them (more real data, classic augmentation, or
LLM-written snippets), fine-tune DistilBERT, and compare test F1. The main result is an
**exchange rate**: how many real examples one LLM-written example is worth.

## Setup

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# LLM generation only: install Ollama (https://ollama.com), then
ollama pull qwen3:8b            # nothing to pip install, and no vLLM / CUDA needed
# EDA only (needs WordNet):
python -m nltk.downloader wordnet omw-1.4
```

AG News and `distilbert-base-uncased` download from Hugging Face on first use.
`data/`, `results/`, `checkpoints/`, `share/`, `logs/` and `.venv/` are git-ignored. Everyone regenerates
`data/` locally, and with the fixed seed the files are identical everywhere. Compare
against these md5 sums (seed 0):

| file | rows | md5 |
|---|---|---|
| train.csv | 4,100 | `01dff6f45f9a55de568cd0224923371a` |
| val.csv | 800 | `9f0bc8571429a19c155127f7cd3d06f4` |
| pool.csv | 3,900 | `e73171d2edbce7529858836d0fb4ade9` |
| test.csv | 7,600 | `a1b2dab71bd368dd77fab118af34d89f` |

All hyperparameters and paths live in [configs/default.yaml](configs/default.yaml).

## How to run

Run everything from the repo root as modules (`python -m ...`).

```bash
# 1. Splits -> data/splits/{train,val,pool,test}.csv, prints class counts
python -m src.data.make_splits

# 2. Extra data -> data/aug/{method}_{n}.csv  (n = extra examples per minority class)
python -m src.data.real_topup                      # real_{50,150,450,950,1950}.csv
python -m src.augment.oversample                   # oversample_{n}.csv
python -m src.augment.eda                          # eda_{n}.csv           (TODO)
python -m src.augment.backtranslate                # backtranslate_{n}.csv (TODO)
python -m src.generate.generate --mode fewshot     # llm_fewshot_{n}.csv   (needs Ollama running, see below)
bash scripts/run_generation.sh                     # few-shot + zero-shot, PER_CLASS=500 by default, resumable

# 3. Training -> results/{run_name}_s{seed}.json
python -m src.train --extra none --seed 0 --run-name none
python -m src.train --extra data/aug/real_150.csv --seed 0 --run-name real_150
#   tiny CPU run:        --max-train 200 --max-eval 200 --cpu
#   keep the checkpoint: --save-model

# Whole ruler (none + real_*, seeds 0 1 2), then the plot:
bash scripts/run_ruler.sh

# 4. Analysis
python -m src.analysis.exchange_rate               # -> results/exchange_rate_macro_f1.csv + table
python -m src.analysis.plot                        # -> figures/ruler.{png,pdf}

# Tests (~1-2 min on a laptop CPU)
python -m pytest -s
```

Use the aug file name as `--run-name` (`real_150`, `eda_450`, `llm_fewshot_1950`) and
`none` for no extra data. The analysis scripts rely on this naming.

## LLM-generated data

Generation uses **Ollama** (not vLLM): install it from https://ollama.com, run `ollama pull qwen3:8b`,
and nothing else needs installing. Only the person generating needs this. Everyone else just
uses the finished files.

- Model: `qwen3:8b` (config `generate.model`), temperature 1.0. Every snippet is saved the moment it is
  made to `data/generated/llm_{mode}_raw.csv`, so a crash loses nothing and rerunning resumes.
- Files: `data/aug/llm_fewshot_{n}.csv` and `data/aug/llm_zeroshot_{n}.csv` for **n = 50, 150, 450, 500**.
  `n` is **per class**, so `llm_fewshot_500.csv` has 1,000 rows (500 Business + 500 Sci/Tech).
  Files are nested: each smaller file is the first n rows per class of the larger ones.
  Columns are `id,text,label,source` with `source` = `llm_fewshot` or `llm_zeroshot`.
  (950 and 1950 are not available: generation only covers up to 500 per class so far.)
- Sidecar files `data/aug/llm_{mode}_pool_meta.csv` with columns `id,label,req_idx,prompt_example_ids`:
  `req_idx` is the prompt number that produced the snippet, and `prompt_example_ids` lists the real
  `train.csv` ids shown in that few-shot prompt (empty for zero-shot). Use them to check for copies.
  They are separate files so the aug CSVs keep the exact `id,text,label,source` format.
- **These LLM data files are committed to git** (the rest of `data/` is not). After a `git pull` they appear in
  `data/aug/`: `llm_{fewshot,zeroshot}_{50,150,450,500}.csv` and the two `llm_*_pool_meta.csv` sidecars.
  `n` is per class; labels are 2 = Business and 3 = Sci/Tech.

## Who's doing what

| Person | Area | Files |
|---|---|---|
| **Aryan Vakil** | Training and ruler | `src/data/`, `src/train.py`, `src/analysis/`, `scripts/` |
| **Mykaala Kajan** | LLM generation | `src/generate/` |
| **Faiz Firdaus** | Baselines and data quality | `src/augment/`, `src/quality/` |

Unfinished files have `TODO` markers. Their docstrings say what goes in and what comes out.

## Layout

```
configs/default.yaml       hyperparameters and paths
src/utils.py               shared constants and helpers
src/data/                  make_splits.py, real_topup.py
src/train.py               fine-tuning + evaluation
src/augment/               oversample.py, eda.py, backtranslate.py
src/generate/              generate.py, prompts.py (Ollama)
src/quality/               metrics.py, filters.py
src/analysis/              exchange_rate.py, plot.py
scripts/run_ruler.sh       runs the full ruler, then the plot
scripts/run_generation.sh  overnight LLM generation (few-shot then zero-shot)
tests/test_smoke.py        end-to-end smoke test
```
