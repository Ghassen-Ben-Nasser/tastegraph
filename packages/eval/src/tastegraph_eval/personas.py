"""The committed G2 text-persona prompt bank (ADR-0007: 40 prompts, split 20 / 20).

The data pipeline embeds :func:`load_personas` prompts with the CLIP B/32 text tower, in this
order, and writes them to the eval bundle as ``persona_text_emb`` plus
``manifest["personas"] = load_personas()``.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

__all__ = ["DEFAULT_PERSONAS_PATH", "load_personas"]

DEFAULT_PERSONAS_PATH = Path(__file__).resolve().parents[2] / "configs" / "personas.toml"


def load_personas(path: Path | str = DEFAULT_PERSONAS_PATH) -> list[dict[str, str]]:
    """Return ``[{"prompt": ..., "split": "tuning" | "evaluation"}, ...]`` (tuning first).

    Raises:
        ValueError: A split is missing or empty, or a prompt is duplicated / blank.
    """
    with Path(path).open("rb") as fh:
        data = tomllib.load(fh)
    out: list[dict[str, str]] = []
    for split in ("tuning", "evaluation"):
        prompts = data.get(split)
        if not isinstance(prompts, list) or not prompts:
            raise ValueError(f"personas: missing or empty {split!r} list")
        for p in prompts:
            if not isinstance(p, str) or not p.strip():
                raise ValueError("personas: prompts must be non-empty strings")
            out.append({"prompt": p, "split": split})
    texts = [p["prompt"] for p in out]
    if len(set(texts)) != len(texts):
        raise ValueError("personas: duplicate prompt")
    return out
