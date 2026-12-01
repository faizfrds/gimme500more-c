# gimme500more: what is LLM-generated training data worth for rare classes?

CS 682 class project. We cut two AG News classes (Business, Sci/Tech) down to 50 training examples
each, add extra data for them (real, classic augmentation, or LLM-written), fine-tune DistilBERT,
and compare test F1. Main result: the **exchange rate**, how many real examples one LLM example is worth.

## Quickstart (A and C)

```bash
git clone https://github.com/mykaala/gimme500more.git && cd gimme500more      # or, if you have it: git pull
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python -m src.data.make_splits && python -m src.data.real_topup                 # builds data/splits and data/aug/real_*
python -m src.train --extra data/aug/llm_fewshot_150.csv --seed 0 --run-name llm_fewshot_150
```

The LLM data is already committed in `data/aug/`. **Nobody needs Ollama or any model** unless regenerating it.
Tiny CPU test run: add `--max-train 200 --max-eval 200 --cpu`. Tests: `python -m pytest`.

## Data in `data/aug/`

`n` = extra examples **per class**, so `*_500.csv` has 1,000 rows. Labels: **2 = Business, 3 = Sci/Tech**.

| Files | n | Where from |
|---|---|---|
| `llm_fewshot_{n}.csv`, `llm_zeroshot_{n}.csv` | 50, 150, 450, 500 | committed (made with qwen3:8b) |
| `llm_{fewshot,zeroshot}_pool_meta.csv` | the 500 rows | committed: `id,label,req_idx,prompt_example_ids` (real train ids shown in each few-shot prompt) |
| `real_{n}.csv` | 50, 150, 450, 950, 1950 | `python -m src.data.real_topup` |
| `oversample_{n}.csv` | 50, 150, 450, 950, 1950 | `python -m src.augment.oversample` |
| `eda_{n}.csv` | 50, 150, 450, 950, 1950 | `python -m src.augment.eda` (seconds) |
| `backtranslate_{n}.csv` | 50, 150, 450, 950, 1950 | `python -m src.augment.backtranslate` (MarianMT en-de/fr; ~1 h on CPU, cached in `data/generated/`) |

Each smaller file is the first n rows per class of the larger ones. Splits are seeded, so everyone's
`data/splits/train.csv` has md5 `01dff6f45f9a55de568cd0224923371a`. Only the LLM files are committed;
the rest of `data/`, plus `results/`, `figures/`, `logs/` and `share/`, are git-ignored.

## Running the grid on a Colab GPU

Open [colab/run_grid.ipynb](https://colab.research.google.com/github/faizfrds/gimme500more-c/blob/faiz/person-c-baselines-quality/colab/run_grid.ipynb),
set a GPU runtime, choose `SEEDS`, and **Run all**. About 2-4 min per run on a T4; results go to Google Drive
(`MyDrive/gimme500more_results`) as they finish, so a disconnect loses at most one run. The back-translation files are
committed in `data/aug/` for this.

## Who owns what

- **A (Aryan Vakil):** training and ruler: `src/data/`, `src/train.py`, `src/analysis/`, `scripts/run_ruler.sh`
- **B (Mykaala Kajan):** LLM generation: `src/generate/`, `scripts/run_generation.sh`
- **C (Faiz Firdaus):** baselines and data quality: `src/augment/`, `src/quality/` (EDA needs `python -m nltk.downloader wordnet omw-1.4`)

Shared (tell the others before changing): `src/utils.py`, `configs/default.yaml`, `requirements.txt`.

## File formats

- **Splits** `data/splits/{train,val,pool,test}.csv`: `id,text,label` (0 World, 1 Sports, 2 Business, 3 Sci/Tech).
  train = 2000/2000/50/50; val = 200 per class; pool = 1950 more Business and Sci/Tech (nested order); test = official test set.
- **Extra data** `data/aug/{method}_{n}.csv`: `id,text,label,source` (labels only 2 and 3, unique ids).
  Write them with `src.utils.write_aug_csv`.
- **Results** `results/{run_name}_s{seed}.json`: run_name, seed, extra_file, n_extra_per_class, n_train_total, macro_f1,
  per_class, accuracy, confusion_matrix, val_macro_f1_per_epoch, wall_time_sec, git_commit.
  Use the aug file name (`real_150`, `llm_fewshot_450`) as `--run-name`, and `none` for no extra data.
- **Analysis:** `python -m src.analysis.exchange_rate` and `python -m src.analysis.plot`; the full ruler is `bash scripts/run_ruler.sh`.
  The whole poster grid (ruler, LLM, oversample, EDA, back-translation; resumable, refreshes the figures after each run) is `bash scripts/run_grid.sh` (`SEEDS="0 1 2"` for 3 seeds).
- **Data quality (C):** `python -m src.quality.report --n 450` writes `results/quality/quality_summary_450.csv` and
  `figures/quality_bm25.png` (BM25 / ROUGE-L closeness to the 50 seeds) and `figures/quality_diversity.png`
  (self-ROUGE-L, distinct-2, label agreement with a TF-IDF judge trained on unused AG News rows).
  Filters for generated data are in `src/quality/filters.py` (prompt copies, near-duplicates, off-topic).

Hyperparameters and paths are in [configs/default.yaml](configs/default.yaml).

## Regenerating LLM data (B only)

Needs [Ollama](https://ollama.com) running and the model used for all committed data: **`qwen3:8b`**.

```bash
ollama pull qwen3:8b
python -m src.generate.generate --mode fewshot --per-class 500       # or --mode zeroshot; --sample = 10 per class
bash scripts/run_generation.sh                                       # both modes; PER_CLASS=1000 for more; resumable
python -m src.generate.offtopic --input data/aug/llm_fewshot_500.csv # labels only -> data/aug/offtopic/, never edits the CSVs
```

Every snippet is saved as it is generated to `data/generated/llm_{mode}_raw.csv`, so a crash loses nothing and
rerunning resumes. A bigger run keeps the first 500 per class unchanged. Sizes 950 and 1000 exist only on B's machine.
