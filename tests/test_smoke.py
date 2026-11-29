"""End-to-end smoke test: make_splits -> real_topup -> tiny CPU training run -> analysis.

Runs everything in a temp dir (does not touch data/ or results/). Downloads AG News and
distilbert-base-uncased on first run. Takes a few minutes on a laptop CPU.

    python -m pytest tests/test_smoke.py -s
"""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest

from src.train import REQUIRED_RESULT_KEYS
from src.utils import AUG_COLUMNS, LABEL_NAMES, REPO_ROOT, SPLIT_COLUMNS, read_split_csv


def _run(*args: str) -> str:
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, f"{args} failed:\n{proc.stdout}\n{proc.stderr}"
    return proc.stdout


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("smoke")
    _run("src.data.make_splits", "--out-dir", str(d / "splits"))
    _run("src.data.real_topup", "--splits-dir", str(d / "splits"), "--out-dir", str(d / "aug"))
    return d


def test_splits(work):
    s = {n: read_split_csv(work / "splits" / f"{n}.csv") for n in ("train", "val", "pool", "test")}
    for df in s.values():
        assert list(df.columns) == SPLIT_COLUMNS
    assert s["train"]["label"].value_counts().to_dict() == {0: 2000, 1: 2000, 2: 50, 3: 50}
    assert s["val"]["label"].value_counts().to_dict() == {i: 200 for i in range(4)}
    assert s["pool"]["label"].value_counts().to_dict() == {2: 1950, 3: 1950}
    assert s["test"]["label"].value_counts().to_dict() == {i: 1900 for i in range(4)}
    ids = [set(s[n]["id"]) for n in ("train", "val", "pool")]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert s["train"]["id"].str.startswith("train_").all() and s["test"]["id"].str.startswith("test_").all()


def test_real_topup_nested(work):
    prev = None
    for n in (50, 150, 450, 950, 1950):
        df = read_split_csv(work / "aug" / f"real_{n}.csv")
        assert list(df.columns) == AUG_COLUMNS and (df["source"] == "real").all()
        assert df["label"].value_counts().to_dict() == {2: n, 3: n}
        if prev is not None:
            assert prev <= set(df["id"])
        prev = set(df["id"])


def test_tiny_cpu_train_and_analysis(work):
    res = work / "results"
    for name, extra in (("none", "none"), ("real_50", str(work / "aug" / "real_50.csv"))):
        _run("src.train", "--extra", extra, "--seed", "0", "--run-name", name,
             "--max-train", "200", "--max-eval", "200", "--cpu",
             "--splits-dir", str(work / "splits"), "--results-dir", str(res))

    r = json.loads((res / "real_50_s0.json").read_text())
    missing = [k for k in REQUIRED_RESULT_KEYS if k not in r]
    assert not missing, f"results JSON missing keys {missing}"
    assert r["run_name"] == "real_50" and r["seed"] == 0 and r["n_extra_per_class"] == 50
    assert r["n_train_total"] == 200
    assert set(r["per_class"]) == set(LABEL_NAMES)
    assert all({"f1", "precision", "recall"} <= set(v) for v in r["per_class"].values())
    assert len(r["confusion_matrix"]) == 4 and sum(map(sum, r["confusion_matrix"])) == 200
    assert len(r["val_macro_f1_per_epoch"]) == 3
    assert 0.0 <= r["macro_f1"] <= 1.0 and 0.0 <= r["accuracy"] <= 1.0

    # Analysis scripts run on these two ruler points.
    _run("src.analysis.exchange_rate", "--results-dir", str(res))
    _run("src.analysis.plot", "--results-dir", str(res), "--out-dir", str(work / "figures"))
    assert (work / "figures" / "ruler.png").exists() and (work / "figures" / "ruler.pdf").exists()
