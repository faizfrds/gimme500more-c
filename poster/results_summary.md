# Poster results summary (in progress)

Status: 20 of 29 runs, **1 seed (seed 0)**, DistilBERT on CPU, 3 epochs. Still to come: LLM at 500, and oversampling / EDA / back-translation at 950 and 1,950. 3 seeds are planned after Dec 2.
Numbers come from `results/*.json`, `results/exchange_rate_macro_f1.csv` and `results/quality/quality_summary_450.csv`.

## 1. Test macro-F1

Business and Sci/Tech start with 50 real training examples each; every column adds n extra per class.

| Extra per rare class | Real (ruler) | LLM few-shot | LLM zero-shot | Back-translation | Oversampling | EDA |
|---|---|---|---|---|---|---|
| 0 (baseline) | 0.725 | | | | | |
| 50 | 0.821 | 0.813 | 0.806 | 0.801 | 0.801 | 0.795 |
| 150 | 0.862 | 0.838 | 0.839 | 0.818 | 0.804 | 0.799 |
| 450 | 0.895 | 0.839 | 0.831 | 0.820 | 0.800 | 0.790 |
| 950 | 0.903 | | | | | |
| 1,950 | 0.907 | | | | | |

## 2. Exchange rate (real examples one extra example is worth)

Computed against the real-data ruler: exchange rate = (n* - 50) / n, where n* is the real count per class that
gives the same test macro-F1, interpolated on a log scale.

| Extra per class | LLM few-shot | LLM zero-shot | Back-translation | Oversampling | EDA |
|---|---|---|---|---|---|
| 50 | 0.89 | 0.80 | 0.73 | 0.73 | 0.65 |
| 150 | 0.56 | 0.57 | 0.32 | 0.26 | 0.24 |
| 450 | 0.19 | 0.15 | 0.11 | 0.08 | 0.07 |

## 3. Data quality (n = 450 per class)

| Method | ROUGE-L to the 50 seeds (lower = more novel) | Distinct-2 (higher = more diverse) | Label agreement* |
|---|---|---|---|
| Real (held-out pool) | 0.16 | 0.74 | 0.90 |
| LLM few-shot | 0.15 | 0.49 | 0.94 |
| LLM zero-shot | 0.15 | 0.43 | 0.95 |
| Back-translation | 0.55 | 0.57 | 0.80 |
| EDA | 0.91 | 0.27 | 0.85 |
| Oversampling | 1.00 | 0.10 | 0.85 |

\* Share assigned to the intended label by a TF-IDF + logistic-regression judge trained on AG News rows that are in
none of our splits. Test leakage (ROUGE-L of 0.8 or more to a test text) is 0-1% for every method, real included.

## 4. Key findings

1. **LLM data is the best substitute for real data, but it saturates.** Value peaks around 150 generated examples
   per class (worth about 85 real ones, test macro-F1 0.84); generating more adds nothing. Real data keeps
   improving to 0.91.
2. **The exchange rate depends heavily on pool size:** about 0.9 at 50, 0.56 at 150, under 0.2 at 450.
3. **Much of the early gain is rebalancing.** Plain duplication lifts macro-F1 from 0.725 to 0.80, then stays
   flat. What matters is the gain beyond oversampling: LLM about +3.5 points at 150, back-translation about +1.5,
   EDA about 0.
4. **Novelty predicts value.** Methods rank the same on novelty (ROUGE-L to the seeds) as on F1:
   LLM > back-translation > EDA ≈ oversampling.
5. **The likely cause of the LLM plateau is low diversity.** LLM text is as novel as real text and correctly
   labeled, but repetitive (distinct-2 of 0.43-0.49 vs. 0.74).
6. **Few-shot vs. zero-shot hardly matters:** within one F1 point at every size.
7. **Near-copy augmentation can hurt at scale.** EDA drops from 0.799 (150) to 0.790 (450) and its validation
   F1 falls every epoch at 450 (overfitting to scrambled copies of the same 50 seeds).
8. **Imbalance costs recall, not precision.** Baseline Business recall is 0.42 at precision 0.86; extra data mostly
   fixes recall.

Caveats: one seed (gaps under about 1 F1 point may be noise); 3 epochs (validation F1 was sometimes still rising);
one generator (qwen3:8b); the top of the ruler is flat, so exchange rates near 1,000-2,000 are imprecise.

## 5. Suggested poster layout

Three columns, read left to right. Headline sentence across the top, for example:
*"LLM-written examples are worth almost as much as real ones at first, but stop helping after ~150 per class."*

**Left: motivation and method**
- **Intro and related work (C):** the question, plus EDA (Wei & Zou 2019), back-translation, and LLM data augmentation.
- **Setup (A):** AG News, Business and Sci/Tech cut to 50 examples each, DistilBERT, macro-F1. Small diagram: train
  data plus one extra-data file per run, then the test set.
- **Method (B):** generation pipeline diagram, a few-shot prompt example, 1-2 real vs. generated snippets from
  `poster/examples.md`.

**Center: main result (largest panel, A)**
- Ruler plot `figures/ruler.png`: every method against extra examples per class, no-extra baseline dashed.
- Exchange-rate table (section 2), with the key line in bold.

**Right: why, plus takeaways**
- **Data quality (C):** `figures/quality_bm25.png` (novelty) and `figures/quality_diversity.png` (diversity,
  label agreement). Message: novel ≠ diverse.
- **Takeaways:** findings 1, 3 and 4 as three bullets.
- **Limitations and next steps:** seeds, epochs, one generator; diversity-promoting generation as future work.

Use the same method colors in every figure (`src/analysis/plot.py` already does this).
