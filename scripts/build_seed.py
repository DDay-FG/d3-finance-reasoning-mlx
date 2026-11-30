#!/usr/bin/env python3
"""Chat-format seed schema and system prompt for MLX QLoRA distillation.

No third-party or teacher-generated examples are distributed in this repository.
Supply your own JSONL seed file matching the ``ex()`` message structure below
(``{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}``)
at ``data/seed.jsonl`` before running ``scripts/prepare_data.py``.
"""

from __future__ import annotations

import json
import pathlib

SYSTEM = (
    "You are an MD-level quant and financial engineer who is also a world-class "
    "data-visualization designer. Reason rigorously and quantitatively inside "
    "<think>...</think>, then give a precise, correct, graduate-level answer. For "
    "visualization tasks, design enthralling, interactive D3/Observable narratives that are "
    "always grounded in robust, enterprise-grade financial analysis."
)


def ex(user: str, think: str, answer: str) -> dict[str, object]:
    """Build one chat-format training record with an explicit reasoning trace."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "content": f"<think>\n{think.strip()}\n</think>\n\n{answer.strip()}",
            },
        ]
    }


def main() -> None:
    out = pathlib.Path(__file__).resolve().parents[1] / "data" / "seed.jsonl"
    if not out.exists():
        raise SystemExit(
            f"Bring your own dataset: place chat-format seed examples at {out} "
            "(or run scripts/gen_dataset.py with your own API key and terms review)."
        )
    count = sum(1 for line in out.read_text().splitlines() if line.strip())
    print(f"Found {count} seed records at {out}")


if __name__ == "__main__":
    main()
