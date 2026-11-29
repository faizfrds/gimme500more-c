"""Contract 3: fine-tune DistilBERT on train.csv (+ optional extra data) and evaluate on test.csv.

Usage:
    python -m src.train --extra <csv or none> --seed <int> --run-name <str> [--config configs/default.yaml]
                        [--save-model] [--max-train N] [--max-eval N] [--cpu]

* Trains on ``{splits_dir}/train.csv`` plus the ``--extra`` file (a Contract 2 CSV, or
  ``none``) using the ``train`` section of the config (model, epochs, lr, batch size,
  max length, ...).
* Evaluates on ``val.csv`` after every epoch and keeps the epoch with the best val
  macro-F1 (held in memory, so nothing is written to disk).
* Evaluates that best model on ``test.csv`` and writes ``{results_dir}/{run_name}_s{seed}.json``.
* Checkpoints are discarded unless ``--save-model`` is given (then saved to
  ``{checkpoints_dir}/{run_name}_s{seed}/``).
* ``--max-train`` / ``--max-eval`` take a stratified random subsample (for smoke tests);
  ``--max-eval`` applies to both val and test.

Results JSON keys (see REQUIRED_RESULT_KEYS): run_name, seed, extra_file,
n_extra_per_class (mean over minority classes of rows in the extra file; 0 for none),
n_train_total, macro_f1, minority_f1 (mean F1 of Business and Sci/Tech), per_class
({label name: {f1, precision, recall, support}}), accuracy, confusion_matrix
(rows = true, cols = predicted, label order 0..3), val_macro_f1_per_epoch,
wall_time_sec, git_commit, plus some extra bookkeeping keys.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src.utils import LABEL_NAMES, MINORITY_LABELS, git_commit, load_config, read_split_csv, resolve

REQUIRED_RESULT_KEYS = [
    "run_name", "seed", "extra_file", "n_extra_per_class", "n_train_total",
    "macro_f1", "per_class", "accuracy", "confusion_matrix",
    "val_macro_f1_per_epoch", "wall_time_sec", "git_commit",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--extra", required=True, help="Contract 2 CSV with extra training rows, or 'none'")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--run-name", required=True, help="e.g. none, real_150, llm_fewshot_450")
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
    p.add_argument("--save-model", action="store_true", help="keep the best checkpoint")
    p.add_argument("--max-train", type=int, default=None, help="subsample training rows (smoke test)")
    p.add_argument("--max-eval", type=int, default=None, help="subsample val and test rows (smoke test)")
    p.add_argument("--cpu", action="store_true", help="force CPU even if a GPU/MPS device exists")
    p.add_argument("--splits-dir", default=None, help="override config paths.splits_dir")
    p.add_argument("--results-dir", default=None, help="override config paths.results_dir")
    return p.parse_args(argv)


def _subsample(df: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """Stratified random subsample of ``n`` rows (no-op if n is None or >= len(df))."""
    if n is None or n >= len(df):
        return df
    sub, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sub.reset_index(drop=True)


def load_train_data(splits_dir: Path, extra: str) -> tuple[pd.DataFrame, dict[int, int]]:
    """train.csv plus the extra file. Returns (frame, {minority label: extra row count})."""
    train = read_split_csv(splits_dir / "train.csv")
    n_extra = {lab: 0 for lab in MINORITY_LABELS}
    if extra.lower() != "none":
        ext = read_split_csv(extra)
        counts = ext["label"].value_counts()
        n_extra = {lab: int(counts.get(lab, 0)) for lab in MINORITY_LABELS}
        train = pd.concat([train, ext[["id", "text", "label"]]], ignore_index=True)
    return train, n_extra


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(LABEL_NAMES)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {LABEL_NAMES[i]: {"f1": float(f[i]), "precision": float(p[i]), "recall": float(r[i]),
                             "support": int(s[i])} for i in labels}


def _compute_val_metrics(eval_pred) -> dict:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro", labels=list(range(len(LABEL_NAMES))),
                                 zero_division=0),
            "accuracy": accuracy_score(labels, preds)}


class BestEpochCallback(TrainerCallback):
    """Records val macro-F1 after each epoch and keeps a CPU copy of the best weights."""

    def __init__(self):
        self.history: list[float] = []
        self.best_f1 = -1.0
        self.best_epoch: int | None = None
        self.best_state: dict | None = None

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        f1 = float(metrics["eval_macro_f1"])
        self.history.append(f1)
        if f1 > self.best_f1:
            self.best_f1, self.best_epoch = f1, len(self.history)
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _to_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_dict({"text": df["text"].tolist(), "labels": df["label"].astype(int).tolist()})
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
                  batched=True, remove_columns=["text"])


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    t0 = time.time()
    cfg = load_config(args.config)
    tcfg = cfg["train"]
    splits_dir = resolve(args.splits_dir or cfg["paths"]["splits_dir"])
    results_dir = resolve(args.results_dir or cfg["paths"]["results_dir"])
    set_seed(args.seed)

    train_df, n_extra = load_train_data(splits_dir, args.extra)
    train_df = _subsample(train_df, args.max_train, args.seed)
    val_df = _subsample(read_split_csv(splits_dir / "val.csv"), args.max_eval, args.seed)
    test_df = _subsample(read_split_csv(splits_dir / "test.csv"), args.max_eval, args.seed)

    tokenizer = AutoTokenizer.from_pretrained(tcfg["model_name"])
    model = AutoModelForSequenceClassification.from_pretrained(
        tcfg["model_name"], num_labels=len(LABEL_NAMES),
        id2label=dict(enumerate(LABEL_NAMES)), label2id={n: i for i, n in enumerate(LABEL_NAMES)},
    )
    ds_train, ds_val, ds_test = (_to_dataset(d, tokenizer, int(tcfg["max_length"]))
                                 for d in (train_df, val_df, test_df))

    use_cuda = torch.cuda.is_available() and not args.cpu
    tmp_dir = tempfile.mkdtemp(prefix="trainer_")
    training_args = TrainingArguments(
        output_dir=tmp_dir,
        num_train_epochs=float(tcfg["epochs"]),
        learning_rate=float(tcfg["lr"]),
        per_device_train_batch_size=int(tcfg["batch_size"]),
        per_device_eval_batch_size=int(tcfg.get("eval_batch_size", tcfg["batch_size"])),
        weight_decay=float(tcfg.get("weight_decay", 0.0)),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.0)),
        eval_strategy="epoch",
        save_strategy="no",           # best epoch is kept in memory by BestEpochCallback
        logging_strategy="epoch",
        report_to="none",
        seed=args.seed,
        fp16=bool(tcfg.get("fp16", False)) and use_cuda,
        use_cpu=args.cpu,
        dataloader_num_workers=0,
    )
    best = BestEpochCallback()
    trainer = Trainer(
        model=model, args=training_args, train_dataset=ds_train, eval_dataset=ds_val,
        data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=_compute_val_metrics,
        callbacks=[best],
    )
    try:
        trainer.train()
        model.load_state_dict(best.best_state)
        pred = trainer.predict(ds_test)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    y_true = np.asarray(pred.label_ids)
    y_pred = pred.predictions.argmax(axis=-1)
    per_class = _per_class_metrics(y_true, y_pred)
    labels = list(range(len(LABEL_NAMES)))
    result = {
        "run_name": args.run_name,
        "seed": args.seed,
        "extra_file": None if args.extra.lower() == "none" else str(args.extra),
        "n_extra_per_class": float(np.mean(list(n_extra.values()))),
        "n_extra_by_class": {LABEL_NAMES[k]: v for k, v in n_extra.items()},
        "n_train_total": int(len(train_df)),
        "n_train_by_class": {LABEL_NAMES[k]: int(v) for k, v in
                             train_df["label"].value_counts().sort_index().items()},
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "minority_f1": float(np.mean([per_class[LABEL_NAMES[k]]["f1"] for k in MINORITY_LABELS])),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "confusion_matrix_labels": LABEL_NAMES,
        "val_macro_f1_per_epoch": best.history,
        "best_epoch": best.best_epoch,
        "best_val_macro_f1": best.best_f1,
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "max_train": args.max_train,
        "max_eval": args.max_eval,
        "device": str(trainer.args.device),
        "train_config": tcfg,
        "wall_time_sec": time.time() - t0,
        "git_commit": git_commit(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if args.save_model:
        ckpt = resolve(cfg["paths"]["checkpoints_dir"]) / f"{args.run_name}_s{args.seed}"
        trainer.save_model(str(ckpt))
        tokenizer.save_pretrained(str(ckpt))
        result["checkpoint"] = str(ckpt)

    results_dir.mkdir(parents=True, exist_ok=True)
    out = results_dir / f"{args.run_name}_s{args.seed}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"[{args.run_name} s{args.seed}] test macro-F1 {result['macro_f1']:.4f}  "
          f"minority F1 {result['minority_f1']:.4f}  val per epoch "
          f"{[round(v, 4) for v in best.history]}  ({result['wall_time_sec']:.0f}s) -> {out}")
    return result


if __name__ == "__main__":
    main()
