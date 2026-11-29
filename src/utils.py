"""Shared constants and helpers used by every part of the project.

Keep this file small and stable: all three teammates import from it.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"

# AG News labels (fixed by the dataset).
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
MINORITY_LABELS = (2, 3)  # Business, Sci/Tech

# Contract 1 and Contract 2 column orders.
SPLIT_COLUMNS = ["id", "text", "label"]
AUG_COLUMNS = ["id", "text", "label", "source"]

# Contract 2 file name: data/aug/{method}_{n}.csv
_AUG_NAME_RE = re.compile(r"^(?P<method>.+)_(?P<n>\d+)$")


def load_config(path: str | Path | None = None) -> dict:
    """Load a YAML config (default: configs/default.yaml)."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a config path relative to the repo root (absolute paths pass through)."""
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def read_split_csv(path: str | Path) -> pd.DataFrame:
    """Read a Contract 1 or Contract 2 CSV without turning texts such as "NA" into NaN."""
    df = pd.read_csv(path, dtype={"id": str, "text": str}, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    return df


def aug_path(aug_dir: str | Path, method: str, n: int) -> Path:
    """Path of a Contract 2 file: {aug_dir}/{method}_{n}.csv."""
    return Path(aug_dir) / f"{method}_{n}.csv"


def write_aug_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Validate and write a Contract 2 file (columns id,text,label,source).

    Checks: exact columns, unique ids, non-empty text, labels in MINORITY_LABELS.
    """
    missing = [c for c in AUG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Contract 2 file is missing columns {missing}")
    df = df[AUG_COLUMNS].copy()
    df["label"] = df["label"].astype(int)
    if df["id"].duplicated().any():
        raise ValueError("Contract 2 ids must be unique")
    if (df["text"].astype(str).str.strip() == "").any():
        raise ValueError("Contract 2 texts must be non-empty")
    bad = set(df["label"]) - set(MINORITY_LABELS)
    if bad:
        raise ValueError(f"Contract 2 labels must be minority classes {MINORITY_LABELS}, got {bad}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def parse_run_name(run_name: str) -> tuple[str, int]:
    """Split a run name like "llm_fewshot_450" into ("llm_fewshot", 450). "none" -> ("none", 0)."""
    if run_name == "none":
        return "none", 0
    m = _AUG_NAME_RE.match(run_name)
    if not m:
        return run_name, -1
    return m.group("method"), int(m.group("n"))


def git_commit() -> str:
    """Current git commit hash, with a "-dirty" suffix if tracked files have uncommitted changes."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"
