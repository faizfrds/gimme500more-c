"""LLM data generation with vLLM: write ``data/aug/llm_{mode}_{n}.csv``.  OWNER: Person B.

Usage (once implemented; needs a CUDA GPU and ``pip install -r requirements-gen.txt``):
    python -m src.generate.generate --mode zeroshot|fewshot --n 1950 [--model Qwen/Qwen2.5-7B-Instruct]
                                    [--seed 0] [--sizes 50 150 450 950 1950]

* Model: ``generate.model`` in the config (Qwen/Qwen2.5-7B-Instruct); if it does not fit,
  use ``generate.fallback_model`` (Qwen/Qwen2.5-1.5B-Instruct). Record which one was used.
* Modes: ``zeroshot`` and ``fewshot`` (5 rotating real examples of the class from
  ``data/splits/train.csv``; see ``src.generate.prompts``).
* Generates N snippets per minority class (Business = 2, Sci/Tech = 3), sampling params
  from ``generate`` in the config. Generate ``oversample_factor`` x N so that after
  filtering (``src.quality.filters``) at least N remain.
* Raw, unfiltered generations go to ``{generate.raw_dir}/llm_{mode}_raw.csv`` (columns
  ``id,text,label,source,prompt_example_ids`` so filters can check for prompt copies).
* Final output (Contract 2): ``data/aug/llm_{mode}_{n}.csv`` with columns
  ``id,text,label,source``, ``source = "llm_zeroshot"`` or ``"llm_fewshot"``,
  ``id = "llm_{mode}_{label}_{k}"``, exactly ``n`` rows per minority class. Write the
  largest n once and take nested prefixes (first n per class) for the smaller sizes, so
  the files are nested like the real top-up. Use ``src.utils.write_aug_csv``.
"""
from __future__ import annotations

import pandas as pd


def load_llm(model_name: str, cfg: dict, seed: int = 0):
    """Create a ``vllm.LLM`` (max_model_len, gpu_memory_utilization from ``cfg``) and return it."""
    # TODO(Person B): from vllm import LLM; fall back to cfg["fallback_model"] on OOM.
    raise NotImplementedError


def build_prompts(mode: str, label: int, n: int, train: pd.DataFrame, cfg: dict) -> list[tuple[list[dict], list[str]]]:
    """Build ``n`` prompts for one class.

    Args:
        mode: "zeroshot" or "fewshot".
        label: 2 (Business) or 3 (Sci/Tech).
        n: number of prompts.
        train: train.csv frame (few-shot examples come from rows of this label).
        cfg: the ``generate`` config section.

    Returns:
        List of (chat messages, ids of real examples shown in the prompt).
    """
    # TODO(Person B): use src.generate.prompts.
    raise NotImplementedError


def generate_snippets(llm, prompts: list[list[dict]], cfg: dict, seed: int = 0) -> list[str]:
    """Run vLLM chat generation on ``prompts`` and return one cleaned text per prompt.

    Cleaning: strip whitespace, quotes, "Title:" style prefixes; join to one line.
    """
    # TODO(Person B): vllm.SamplingParams(temperature, top_p, max_tokens, seed); llm.chat(...)
    raise NotImplementedError


def write_nested_sizes(df: pd.DataFrame, mode: str, sizes: list[int], aug_dir: str) -> list[str]:
    """Write ``llm_{mode}_{n}.csv`` for each n using the first n rows per class of ``df``.

    Returns:
        Paths written. Raises ValueError if a class has fewer than max(sizes) rows.
    """
    # TODO(Person B)
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    """CLI (see module docstring)."""
    # TODO(Person B)
    raise NotImplementedError


if __name__ == "__main__":
    main()
