"""Adapters for public corpora that do not follow the one-folder-per-speaker layout."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

_FSDD = re.compile(r"^(?P<digit>\d)_(?P<speaker>[A-Za-z0-9]+)_(?P<index>\d+)\.wav$")


def fsdd_sources(root: str | Path, utts_per_speaker: int = 5, digits_per_utt: int = 5,
                 seed: int = 0, gap_ms: int = 80) -> list[dict]:
    """Free Spoken Digit Dataset (6 speakers, 8 kHz, CC BY-SA).

    Single digits are too short for phonetic measurements (jitter, formants), so each
    utterance is built by concatenating ``digits_per_utt`` random recordings of ONE speaker
    with short gaps (about 2-3 s). Files are named ``{digit}_{speaker}_{index}.wav``.
    Speaker = group, so train/test splits are speaker-disjoint.
    """
    by_speaker: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(Path(root).glob("*.wav")):
        m = _FSDD.match(p.name)
        if m:
            by_speaker[m["speaker"]].append(p)
    items = []
    for spk in sorted(by_speaker):
        rng = np.random.default_rng([seed, sum(map(ord, spk))])
        files = by_speaker[spk]
        for u in range(utts_per_speaker):
            pick = rng.choice(len(files), size=min(digits_per_utt, len(files)), replace=False)
            items.append({"id": f"fsdd_{spk}_u{u:02d}_s{seed}", "group": spk,
                          "concat": [str(files[i]) for i in pick], "gap_ms": gap_ms})
    return items
