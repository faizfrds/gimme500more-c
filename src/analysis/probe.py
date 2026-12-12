"""Cheap classifiers for the full grid: frozen DistilBERT features or TF-IDF, + logistic regression.

Usage:
    python -m src.analysis.probe --features distilbert --runs none real_150 llm_fewshot_450 ...
    python -m src.analysis.probe --features tfidf --all

Fine-tuning DistilBERT on CPU takes ~45 min per run, so the full grid uses these probes.
Each run trains on train.csv (+ an extra file), picks the inverse regularisation C on the
validation macro-F1, evaluates on test.csv, and writes a results JSON with the same keys
as ``src.train`` to ``results_{features}/{run_name}_s0.json`` (the probe is deterministic,
so there is a single "seed"). Test-set bootstrap samples of macro-F1 are stored too.

DistilBERT features: mean-pooled last hidden state of ``distilbert-base-uncased``
(max_length 128), cached by text in ``cache/emb_distilbert.npz``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.utils import LABEL_NAMES, MINORITY_LABELS, REPO_ROOT, load_config, read_split_csv, resolve

C_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
CACHE = REPO_ROOT / "cache" / "emb_distilbert.npz"


def _key(t: str) -> str:
    return hashlib.md5(t.encode()).hexdigest()


class Embedder:
    def __init__(self, model_name="distilbert-base-uncased", max_length=128):
        self.model_name, self.max_length = model_name, max_length
        self.store: dict[str, np.ndarray] = {}
        if CACHE.exists():
            z = np.load(CACHE)
            self.store = dict(zip(z["keys"].tolist(), z["vecs"]))
        self._model = None

    def _load(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).eval()
        self.torch = torch

    def __call__(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if _key(t) not in self.store))
        if missing:
            if self._model is None:
                self._load()
            missing.sort(key=len)
            for i in range(0, len(missing), batch_size):
                chunk = missing[i:i + batch_size]
                enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True,
                               max_length=self.max_length)
                with self.torch.no_grad():
                    h = self._model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = ((h * m).sum(1) / m.sum(1)).numpy().astype(np.float32)
                for t, e in zip(chunk, v):
                    self.store[_key(t)] = e
                if (i // batch_size) % 20 == 0:
                    print(f"    embedded {i + len(chunk)}/{len(missing)}", flush=True)
            self.save()
        return np.stack([self.store[_key(t)] for t in texts])

    def save(self):
        CACHE.parent.mkdir(exist_ok=True)
        keys = list(self.store)
        np.savez(CACHE, keys=np.array(keys), vecs=np.stack([self.store[k] for k in keys]))


def featurizer(kind: str, fit_texts: list[str]):
    if kind == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit(fit_texts)
        return vec.transform
    emb = Embedder()
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(emb(fit_texts))
    return lambda texts: sc.transform(emb(texts))


def run_one(kind, run_name, extra, splits, out_dir, n_boot=1000, balanced=False):
    train, val, test = splits
    tr = train
    n_extra = {lab: 0 for lab in MINORITY_LABELS}
    if extra is not None:
        ext = extra if isinstance(extra, pd.DataFrame) else read_split_csv(extra)
        vc = ext["label"].value_counts()
        n_extra = {lab: int(vc.get(lab, 0)) for lab in MINORITY_LABELS}
        tr = pd.concat([train, ext[["id", "text", "label"]]], ignore_index=True)
    f = featurizer(kind, tr["text"].tolist())
    Xtr, Xva, Xte = f(tr["text"].tolist()), f(val["text"].tolist()), f(test["text"].tolist())
    ytr, yva, yte = tr["label"].to_numpy(), val["label"].to_numpy(), test["label"].to_numpy()
    best = None
    hist = []
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced" if balanced else None).fit(Xtr, ytr)
        s = f1_score(yva, clf.predict(Xva), average="macro")
        hist.append(float(s))
        if best is None or s > best[0]:
            best = (s, C, clf)
    _, C, clf = best
    yp = clf.predict(Xte)
    labels = list(range(4))
    p, r, f1, s = precision_recall_fscore_support(yte, yp, labels=labels, zero_division=0)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(yte), size=(n_boot, len(yte)))
    boot = [float(f1_score(yte[i], yp[i], average="macro")) for i in idx]
    res = {
        "run_name": run_name, "seed": 0, "features": kind, "best_C": C,
        "extra_file": None if extra is None else str(getattr(extra, "name", run_name)),
        "n_extra_per_class": float(np.mean(list(n_extra.values()))), "n_train_total": int(len(tr)),
        "macro_f1": float(f1_score(yte, yp, average="macro")),
        "minority_f1": float(np.mean([f1[l] for l in MINORITY_LABELS])),
        "per_class": {LABEL_NAMES[i]: {"f1": float(f1[i]), "precision": float(p[i]), "recall": float(r[i]),
                                       "support": int(s[i])} for i in labels},
        "accuracy": float((yp == yte).mean()),
        "confusion_matrix": confusion_matrix(yte, yp, labels=labels).tolist(),
        "val_macro_f1_per_epoch": hist, "wall_time_sec": 0.0, "git_commit": "",
        "test_pred": yp.tolist(), "boot_macro_f1": boot,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{run_name}_s0.json").write_text(json.dumps(res))
    print(f"  {kind:10s} {run_name:28s} n_extra={res['n_extra_per_class']:6.0f} "
          f"macroF1={res['macro_f1']:.4f} minF1={res['minority_f1']:.4f} C={C}", flush=True)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", choices=["distilbert", "tfidf"], required=True)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--all", action="store_true", help="every file in data/aug (+ none, + data/aug/filtered)")
    p.add_argument("--balanced", action="store_true", help="class_weight=balanced (removes the class-prior effect)")
    args = p.parse_args(argv)
    cfg = load_config()
    sd = resolve(cfg["paths"]["splits_dir"])
    splits = tuple(read_split_csv(sd / f"{s}.csv") for s in ("train", "val", "test"))
    aug = resolve(cfg["paths"]["aug_dir"])
    runs = list(args.runs)
    if args.all:
        files = sorted(aug.glob("*_[0-9]*.csv")) + sorted((aug / "filtered").glob("*.csv"))
        runs = ["none"] + [str(f) for f in files]
    out_dir = REPO_ROOT / f"results_{args.features}{'_bal' if args.balanced else ''}"
    for r in runs:
        if r == "none":
            run_one(args.features, "none", None, splits, out_dir, balanced=args.balanced)
            continue
        path = Path(r) if r.endswith(".csv") else aug / f"{r}.csv"
        run_one(args.features, path.stem, path, splits, out_dir, balanced=args.balanced)


if __name__ == "__main__":
    main()
