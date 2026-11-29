"""Contract 2 (back-translation baseline): write ``data/aug/backtranslate_{n}.csv``.  OWNER: Person C.

Usage (once implemented):
    python -m src.augment.backtranslate [--sizes 50 150 450 950 1950] [--seed 0]

Translate English -> pivot -> English with MarianMT models
(``Helsinki-NLP/opus-mt-en-{pivot}`` and ``opus-mt-{pivot}-en``; pivots from
``augment.backtranslate.pivot_languages``). To get more than one variant per source,
use several pivots and/or sampling (top-p) in the decode. Source texts are the 50 real
training examples per minority class in ``data/splits/train.csv``.

Output (Contract 2): columns ``id,text,label,source``; ``source = "backtranslate"``;
``id = "{original_id}_bt{k}"``; exactly ``n`` rows per minority class (labels 2 and 3).
Drop outputs identical to their source. Write with ``src.utils.write_aug_csv``.
Tip: generate the largest n once and take nested prefixes for smaller n.
"""
from __future__ import annotations

import pandas as pd


def back_translate(texts: list[str], pivot: str, cfg: dict, n_variants: int = 1, seed: int = 0,
                   device: str | None = None) -> list[list[str]]:
    """Back-translate each text through ``pivot``.

    Args:
        texts: source texts.
        pivot: pivot language code, e.g. "de".
        cfg: the ``augment.backtranslate`` config section (model_template, batch_size, num_beams).
        n_variants: variants per text (via sampling / beams).
        seed: RNG seed.
        device: "cuda", "cpu", or None for auto.

    Returns:
        One list of ``n_variants`` strings per input text.
    """
    # TODO(Person C): load the two MarianMT models, translate in batches.
    raise NotImplementedError


def make_backtranslate(train: pd.DataFrame, n: int, cfg: dict, seed: int = 0) -> pd.DataFrame:
    """Build ``n`` back-translated rows per minority class.

    Returns:
        DataFrame with columns id,text,label,source (source="backtranslate").
    """
    # TODO(Person C)
    raise NotImplementedError


def main(argv: list[str] | None = None) -> None:
    """CLI: write data/aug/backtranslate_{n}.csv for each n in --sizes."""
    # TODO(Person C)
    raise NotImplementedError


if __name__ == "__main__":
    main()
