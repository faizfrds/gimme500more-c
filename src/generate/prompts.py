"""Prompt templates for LLM generation.  OWNER: Person B.

Two modes:
* zero-shot: only the class name and a short description of AG News style.
* few-shot: the same, plus 5 real examples of the class from ``data/splits/train.csv``,
  rotated so that consecutive prompts use different examples.

Prompts should ask for ONE news snippet (title + 1-2 sentence description, like AG News)
and nothing else, so outputs can be used directly as ``text``. Returned prompts are lists
of chat messages (``[{"role": "system"|"user", "content": str}, ...]``) for the
tokenizer's chat template.
"""
from __future__ import annotations

# Short descriptions shown to the model for each minority class. TODO(Person B): finalize.
CLASS_DESCRIPTIONS: dict[str, str] = {
    "Business": "business and economy news: companies, markets, earnings, trade, jobs",
    "Sci/Tech": "science and technology news: computing, internet, space, research, gadgets",
}


def zero_shot_prompt(label_name: str, variant: int = 0) -> list[dict]:
    """Chat messages asking for one news snippet of class ``label_name``.

    Args:
        label_name: "Business" or "Sci/Tech".
        variant: index used to vary the instruction wording/topic hint across calls (diversity).

    Returns:
        List of chat messages.
    """
    # TODO(Person B)
    raise NotImplementedError


def few_shot_prompt(label_name: str, examples: list[str], variant: int = 0) -> list[dict]:
    """Chat messages with ``examples`` (5 real texts of the class) followed by the request.

    Args:
        label_name: "Business" or "Sci/Tech".
        examples: real example texts to show (from train.csv, same class).
        variant: index used to vary wording across calls.

    Returns:
        List of chat messages.
    """
    # TODO(Person B)
    raise NotImplementedError


def rotating_examples(pool: list[str], k: int, i: int) -> list[str]:
    """The i-th window of ``k`` examples from ``pool``, rotating so each example is used equally.

    With 50 real examples and k=5, prompt i uses examples [(5i) % 50, ..., (5i+4) % 50].
    """
    # TODO(Person B)
    raise NotImplementedError
