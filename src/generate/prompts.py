"""Prompt templates for LLM generation.  OWNER: Person B.

Two modes:
* zero-shot: only the class name, a short description, and a topic hint.
* few-shot: the same, plus 5 real examples of the class from ``data/splits/train.csv``,
  rotated so that consecutive prompts show different examples.

Every prompt asks for ONE news snippet in a fixed two-line format::

    HEADLINE: <headline>
    BODY: <one or two sentences>

``src.generate.generate.parse_snippet`` joins the two parts with a space, which matches
how AG News stores its ``text`` field (headline directly followed by the description).
Returned prompts are lists of chat messages (``[{"role": ..., "content": ...}, ...]``).
"""
from __future__ import annotations

# Short descriptions shown to the model for each minority class.
CLASS_DESCRIPTIONS: dict[str, str] = {
    "Business": "business and economy news: companies, markets, earnings, mergers, oil prices, "
                "trade, jobs, banking",
    "Sci/Tech": "science and technology news: computing, software, the internet, gadgets, "
                "space, research, telecom",
}

# Topic hints rotated by ``variant`` so the model does not write about the same thing every time.
TOPIC_HINTS: dict[str, list[str]] = {
    "Business": [
        "a merger or acquisition", "quarterly earnings", "oil and energy prices",
        "a stock market move", "the airline or auto industry", "interest rates or a central bank",
        "layoffs or jobs data", "retail and consumer spending", "banking and finance",
        "international trade", "a company IPO", "an antitrust or regulatory case",
        "a company based in Asia or Europe", "the pharmaceutical business", "real estate or housing",
    ],
    "Sci/Tech": [
        "software or operating systems", "computer chips and hardware", "internet companies and search",
        "computer security, viruses or hacking", "space exploration", "a medical or biology study",
        "mobile phones and gadgets", "video games", "environment or climate science",
        "telecom and broadband", "open-source software", "a physics or astronomy discovery",
        "digital music and online media", "robotics or computer science research", "a technology patent dispute",
    ],
}

SYSTEM = (
    "You write short news article snippets in the style of the AG News dataset: real wire and web news "
    "from 2004-2005 (Reuters, AP, BBC, technology news sites). Each snippet is a headline plus one or two "
    "sentences of body text, about 30-45 words in total. Use specific, realistic names, places and numbers.\n"
    "Rules:\n"
    "- Everything must fit the year 2004 or 2005. Do not mention anything that did not exist yet: no "
    "iPhone or smartphones-as-apps, Windows 10/11, cloud computing, Facebook, Twitter, YouTube, "
    "cryptocurrency, ChatGPT or modern AI, OPEC+, COVID, or post-2005 deals and products.\n"
    "- Vary the companies. Do not default to Microsoft, Google, Apple or Amazon; use a mix of mid-size "
    "firms, non-US companies, or plausible lesser-known ones.\n"
    "- Write only in the requested format and add nothing else."
)

REGIONS = ["the US", "the UK or Europe", "Asia", "Canada or Australia", "Latin America, the Middle East or Africa"]

FORMAT_RULE = "Reply in exactly this format, with no other text:\nHEADLINE: <headline>\nBODY: <one or two sentences>"


def _hint(label_name: str, variant: int) -> str:
    """Topic and region for prompt number ``variant`` (the region shifts after each pass over the topics)."""
    hints = TOPIC_HINTS[label_name]
    region = REGIONS[(variant + variant // len(hints)) % len(REGIONS)]
    return f"{hints[variant % len(hints)]}, with a focus on {region}"


def zero_shot_prompt(label_name: str, variant: int = 0) -> list[dict]:
    """Chat messages asking for one news snippet of class ``label_name``.

    Args:
        label_name: "Business" or "Sci/Tech".
        variant: index used to rotate the topic hint across calls (diversity).

    Returns:
        List of chat messages (system + user).
    """
    user = (
        f"Write one news snippet for the category \"{label_name}\" ({CLASS_DESCRIPTIONS[label_name]}).\n"
        f"Topic for this one: {_hint(label_name, variant)}.\n\n{FORMAT_RULE}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def few_shot_prompt(label_name: str, examples: list[str], variant: int = 0) -> list[dict]:
    """Chat messages with ``examples`` (real texts of the class) followed by the request.

    Args:
        label_name: "Business" or "Sci/Tech".
        examples: real example texts to show (from train.csv, same class).
        variant: index used to rotate the topic hint across calls.

    Returns:
        List of chat messages (system + user).
    """
    shown = "\n".join(f"{i}. {t}" for i, t in enumerate(examples, 1))
    user = (
        f"Here are {len(examples)} real news snippets from the category \"{label_name}\" "
        f"({CLASS_DESCRIPTIONS[label_name]}). Each one is a headline directly followed by its body text:\n\n"
        f"{shown}\n\n"
        f"Write ONE new snippet of the same kind and similar length. Do not copy or closely paraphrase "
        f"the examples; write about a different event.\n"
        f"Topic for this one: {_hint(label_name, variant)}.\n\n{FORMAT_RULE}"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def rotating_examples(pool: list[str], k: int, i: int) -> list[str]:
    """The i-th window of ``k`` examples from ``pool``, rotating so every example is used equally.

    Prompt i starts at ``(k * i + i // (len(pool) // k)) % len(pool)``: consecutive prompts take
    consecutive blocks of ``k``, and after each full pass over the pool the start shifts by one,
    so the windows keep changing (50 examples, k=5: 10 prompts per pass, then a shifted pass).
    """
    n = len(pool)
    start = (k * i + i // max(n // k, 1)) % n
    return [pool[(start + j) % n] for j in range(k)]
