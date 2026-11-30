"""Offline tests for src/generate (no Ollama server needed)."""
from __future__ import annotations

import pandas as pd

from src.generate.generate import parse_snippet, to_contract2, write_nested_sizes
from src.generate.prompts import few_shot_prompt, rotating_examples, zero_shot_prompt
from src.utils import AUG_COLUMNS, read_split_csv

GOOD = ("HEADLINE: Oil Prices Rise on Supply Fears\n"
        "BODY: Crude oil climbed 2 percent on Friday as traders worried about supply disruptions "
        "in the Gulf, pushing benchmark futures above $50 a barrel for the first time this year.")


def test_parse_snippet():
    out = parse_snippet(GOOD)
    assert out.startswith("Oil Prices Rise on Supply Fears Crude oil climbed") and "\n" not in out
    assert parse_snippet("<think>hmm</think>\n" + GOOD) == out
    assert parse_snippet("**HEADLINE:** \"Oil Rises\"\n**BODY:** " + GOOD.split("BODY: ")[1]).startswith("Oil Rises Crude")
    assert parse_snippet("Here is a snippet about oil.") is None           # wrong format
    assert parse_snippet("HEADLINE: Short\nBODY: Too short.") is None      # too few words


def test_prompts_and_rotation():
    pool = [f"real{i}" for i in range(50)]
    w0, w1, w10 = (rotating_examples(pool, 5, i) for i in (0, 1, 10))
    assert w0 == pool[:5] and w1 == pool[5:10] and w10 != w0 and len(set(w10)) == 5
    msgs = few_shot_prompt("Business", w0, variant=3)
    assert msgs[0]["role"] == "system" and "real0" in msgs[1]["content"] and "HEADLINE:" in msgs[1]["content"]
    assert "real0" not in zero_shot_prompt("Sci/Tech", 0)[1]["content"]


def test_nested_files(tmp_path):
    rows = [{"id": f"llm_fewshot_{lab}_{k}", "text": f"text {lab} {k}", "label": str(lab),
             "source": "llm_fewshot", "prompt_example_ids": "", "model": "m"} for lab in (2, 3) for k in range(60)]
    df = to_contract2(pd.DataFrame(rows))
    paths = write_nested_sizes(df, "fewshot", [50, 150, 450], tmp_path)
    assert [p.name for p in paths] == ["llm_fewshot_50.csv", "llm_fewshot_60.csv"]   # 150/450 skipped
    a, b = (read_split_csv(p) for p in paths)
    assert list(a.columns) == AUG_COLUMNS and a["label"].value_counts().to_dict() == {2: 50, 3: 50}
    assert set(a["id"]) <= set(b["id"])
