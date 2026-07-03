"""Render the 3 paraphrases per task and freeze them into paraphrases.json.

Run manually (`python -m arh.tasks.perturb.build_paraphrases`) whenever the
wording templates change. Eval code only ever reads the committed JSON.
"""

from __future__ import annotations

import json

from arh.tasks import load_bundles
from arh.tasks.schema import PARAPHRASES_PATH
from arh.tasks.wordings import render_instruction


def build() -> dict[str, list[str]]:
    return {
        task.task_id: [render_instruction(task.domain, recipe, w) for w in (1, 2, 3)]
        for task, recipe in load_bundles()
    }


def main() -> None:
    paraphrases = build()
    PARAPHRASES_PATH.write_text(json.dumps(paraphrases, indent=2, sort_keys=True) + "\n")
    n = sum(len(v) for v in paraphrases.values())
    print(f"wrote {n} paraphrases for {len(paraphrases)} tasks -> {PARAPHRASES_PATH}")


if __name__ == "__main__":
    main()
