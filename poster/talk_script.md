# Poster talk script

About 3 minutes for the full walk-through, plus a 30-second version for people passing by and answers to likely
questions. Numbers are seed-0 results (see `poster/results_summary.md`). Point at the panel named in brackets.

---

## 30-second version (for passers-by)

> "When a classifier has very few examples of some class, a popular fix is to have an LLM write more. We asked:
> how much is one LLM-written example actually worth compared with a real one? At first, almost one-for-one.
> But after about 150 examples per class the value flattens out: more generated data stops helping, because the
> LLM keeps writing similar-sounding text. Real data keeps improving. So LLM data is a good quick boost, not a
> replacement for collecting real labels."

---

## Full walk-through (about 3 minutes)

### 1. The problem [Intro panel] (about 30 s)

> "Text classifiers struggle with rare classes. If one category only has a handful of labeled examples, the model
> barely learns to predict it. Getting more real labels is slow and expensive, so people increasingly ask an LLM to
> write extra examples instead. It's fast and nearly free.
>
> But cheap doesn't mean equally good. Our question is: **how many real examples is one LLM-written example
> worth?** We call that the exchange rate."

### 2. The setup [Setup panel] (about 30 s)

> "We used AG News, which has four topics: World, Sports, Business and Sci/Tech. We kept 2,000 training examples for
> World and Sports but cut Business and Sci/Tech down to just 50 each, to simulate rare classes.
>
> Then we fine-tuned DistilBERT many times, each time adding a different kind of extra data for the two rare
> classes:
> - more **real** examples, which is our measuring stick,
> - **LLM-written** examples from Qwen3-8B, either zero-shot from a class description or few-shot with real examples
>   in the prompt,
> - and three classic tricks: **oversampling** (copying the 50), **EDA** (random word edits), and
>   **back-translation** (English to German or French and back).
>
> We measure test macro-F1 on the full AG News test set."

### 3. The main result [Ruler plot, center] (about 60 s)

> "This is the main figure. The blue line is real data, our ruler: with no extra data we get 0.73 macro-F1 [point at
> the dashed line], and adding real examples climbs to about 0.91.
>
> Now the LLM lines [orange and teal]. At 50 extra examples per class they almost match real data: 50 LLM examples
> are worth about 44 real ones, an exchange rate of about 0.9.
>
> But look what happens next. From 150 to 500 generated examples per class the LLM curves go flat at about 0.84.
> Generating three times more adds nothing. At that point 150 LLM examples are worth only about 85 real ones, and
> the exchange rate drops below 0.2 at 450.
>
> The classic methods [yellow, pink, green] are lower still. Oversampling alone jumps to 0.80, which tells us a lot
> of the early gain is just rebalancing the classes. The model with 50 examples simply rarely predicts the rare
> class. What really counts is what you add *beyond* copying: the LLM adds about 3.5 F1 points at 150, back-translation
> about 1.5, and EDA basically nothing."

### 4. Why [Data quality panel] (about 45 s)

> "To understand why, we looked at the extra data itself.
>
> [Left histogram] First, novelty: how close is each example to what the model already has? We used BM25 search
> scores and ROUGE-L overlap with the 50 seed examples. LLM text sits right on top of fresh real data: it's
> genuinely new, it doesn't copy its prompts, and nothing leaks from the test set. EDA and oversampling are
> near-copies of the seeds, and back-translation is in between. That ordering matches the accuracy ordering exactly:
> **more novel data is worth more.**
>
> [Diversity bars] Second, diversity. Here the LLM's weakness shows up. Its text is correctly labeled, about 95%
> agreement with an independent topic classifier, but repetitive: distinct-2 of about 0.45 versus 0.74 for real
> news, and 9 to 16% of LLM snippets are near-duplicates of each other versus 0.1% for real data. Once the model has
> learned those recurring patterns, more of the same brings nothing new. That's our explanation for the plateau."

### 5. Takeaways [Takeaways box] (about 20 s)

> "Three takeaways:
> 1. LLM data is the best synthetic option, worth almost one real example each at first, but it saturates around
>    150 per class.
> 2. Always compare against oversampling: much of the early gain is just rebalancing.
> 3. Novelty predicts value, and diversity is what limits LLM data.
>
> In practice: oversample, add a modest LLM pool, and spend the rest of your budget on real labels."

---

## Likely questions and short answers

**"How many LLM examples equal one real example?"**
> "About one at small scale (exchange rate about 0.9 at 50 per class), about two at 150, and five or more at 450.
> Beyond about 150 no amount gets you past the value of roughly 85 real examples."

**"Does the LLM just copy the examples in its prompt?"**
> "No. Its overlap with the seed examples is the same as fresh real data's (ROUGE-L about 0.15), and the closest
> any few-shot snippet comes to its own prompt examples is about 0.27 word overlap. It doesn't copy; it repeats itself."

**"Do real examples in the prompt help?"**
> "Not for accuracy. Few-shot and zero-shot are within one F1 point at every size. Few-shot text is a bit more
> varied (9% vs 16% near-duplicates), but that didn't translate into a better classifier."

**"How is the exchange rate computed?"**
> "We read it off the real-data curve. If a method reaches the score you'd get with n* real examples per class,
> the rate is (n* - 50) divided by the number of extra examples. We interpolate on a log scale between ruler points."

**"Why does oversampling help at all?"**
> "With only 50 examples the model almost never predicts the rare class: Business recall is 0.42 while precision is
> 0.86. Any extra rows of that class, even copies, push the model to predict it more often."

**"What about the jump at 950 for the classic methods?"**
> "That's a training-schedule artifact. With 19 or more copies of each seed, one epoch already shows each example
> many times, so the model peaks after epoch 1 and then overfits. We compare methods at 50 to 450, where training
> behaved normally, and flag the larger points."

**"How confident are you?"**
> "These are single-seed results, so gaps under about one F1 point, like few-shot versus zero-shot, are within
> noise. The plateau is consistent across both prompting styles and three pool sizes, and it matches the diversity
> numbers, so we're fairly confident in it. Multi-seed runs are next."

**"What would you do next?"**
> "Generate for diversity, not volume: vary topics, styles and entities in the prompts or filter pools for
> near-duplicates. Also test other generators and datasets, and use a training schedule matched by update steps."

**"Which model and how much did it cost?"**
> "Qwen3-8B run locally through Ollama, so no API cost. Training is DistilBERT, 3 epochs, about 15 to 35 minutes per
> run on a 4-core CPU or a few minutes on a GPU."
