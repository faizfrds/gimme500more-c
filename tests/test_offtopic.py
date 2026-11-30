"""Offline tests for src/generate/offtopic.py (fake client, no Ollama server needed)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.generate.offtopic import OUT_COLUMNS, classify, parse_category, run, summarize


@pytest.mark.parametrize("answer,expected", [
    ("Business", "Business"), ("**Business**.", "Business"), ("Category: World", "World"),
    ("sports", "Sports"), ("Sport", "Sports"), ("Sci/Tech", "Sci/Tech"), ("Science/Technology", "Sci/Tech"),
    ("Technology", "Sci/Tech"), ("Sci-Tech", "Sci/Tech"), ("science and technology", "Sci/Tech"),
    ("<think>maybe sports?</think>Business", "Business"),
    ("Business or Sci/Tech", "unknown"), ("I am not sure", "unknown"), ("", "unknown"),
])
def test_parse_category(answer, expected):
    assert parse_category(answer) == expected


def test_classify_retries_then_gives_up():
    calls = []

    def flaky(messages):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("server hiccup")
        return "Sci/Tech"

    assert classify(flaky, "text", retries=3, backoff=0) == "Sci/Tech" and len(calls) == 3
    with pytest.raises(RuntimeError):
        classify(lambda m: (_ for _ in ()).throw(RuntimeError("down")), "text", retries=3, backoff=0)


def test_run_resume_and_failures(tmp_path):
    df = pd.DataFrame({"id": [f"a{i}" for i in range(6)], "label": [2, 3, 2, 3, 2, 3],
                       "text": ["biz", "tech", "oops", "sports story", "biz2", "tech2"]})
    out = tmp_path / "offtopic" / "x_labels.csv"
    seen = []

    def fake(messages):
        text = messages[-1]["content"]
        seen.append(text)
        if "oops" in text:
            raise RuntimeError("always fails")
        return "Sports" if "sports" in text else ("Business" if "biz" in text else "Technology")

    n_ok, n_fail = run(df, out, fake, workers=2, retries=2, backoff=0)
    assert (n_ok, n_fail) == (5, 1)
    res = pd.read_csv(out, dtype=str, keep_default_na=False).set_index("id")
    assert list(pd.read_csv(out).columns) == OUT_COLUMNS and "a2" not in res.index     # failed row not written
    assert res.loc["a3", "predicted_label"] == "Sports" and res.loc["a3", "keep"] == "False"
    assert res.loc["a0", "keep"] == "True" and res.loc["a1", "keep"] == "True"

    seen.clear()                                                    # resume: only the failed row is retried
    assert run(df, out, lambda m: "Business", workers=2, retries=1, backoff=0) == (1, 0)
    assert len(pd.read_csv(out)) == 6

    text = summarize(pd.read_csv(out, dtype=str, keep_default_na=False))
    assert "Flagged" in text and "Confusion matrix" in text and "Sci/Tech" in text
