"""Domain 1: multi-step data-pipeline tasks.

Bucket-B tasks chain B/5 dependent 5-step segments: the opener (P1) builds
report1; every later segment (P2) joins its own aggregate against the
previous report, so one wrong intermediate poisons everything downstream.
"""

from __future__ import annotations

import random
from zlib import crc32

from arh.agent.tools import REGIONS, TOOL_NAMES, make_env
from arh.config import BUCKETS, VARIANTS
from arh.tasks.schema import Checker, StateAssertion, Task, load_paraphrases
from arh.tasks.wordings import Recipe, render_goal_instruction, render_instruction

DOMAIN = "pipeline"


def _seed(bucket: int, variant: int) -> int:
    return crc32(f"arh:{DOMAIN}:b{bucket}:t{variant}".encode()) & 0x7FFFFFFF


def _call(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def _names(k: int) -> dict:
    return {"a": f"g{k}a", "b": f"g{k}b", "c": f"g{k}c", "d": f"g{k}d", "rep": f"report{k}"}


def _build_one(bucket: int, variant: int) -> tuple[Task, Recipe]:
    seed = _seed(bucket, variant)
    env = make_env(DOMAIN, seed)
    rng = random.Random(seed ^ 0x5EED)
    n_segments = bucket // 5
    sources = env.state["sources"]
    src_names = rng.sample(sorted(sources), n_segments)

    recipe: Recipe = []
    solution: list[dict] = []
    for k in range(1, n_segments + 1):
        src = src_names[k - 1]
        rows = sources[src]
        nm = _names(k)
        if k == 1:
            amounts = sorted(r["amount"] for r in rows)
            amt = amounts[len(amounts) // 2]
            kept = [r for r in rows if r["amount"] >= amt]
            region = next(
                (rg for rg in REGIONS if sum(r["region"] == rg for r in kept) >= 2),
                kept[0]["region"],
            )
            recipe.append(("P1", {"k": k, "src": src, "amt": amt, "region": region, **nm}))
            segment = [
                _call("load_dataset", source=src, dest=nm["a"]),
                _call("filter_rows", src=nm["a"], dest=nm["b"], column="amount", op="gte", value=amt),
                _call("filter_rows", src=nm["b"], dest=nm["c"], column="region", op="eq", value=region),
                _call("aggregate", src=nm["c"], dest=nm["d"], group_by="category", column="amount", fn="sum"),
                _call("sort_table", src=nm["d"], dest=nm["rep"], column="sum_amount", order="desc"),
            ]
        else:
            prev = f"report{k - 1}"
            prev_cats = {r["category"] for r in env.state["tables"][prev]}
            unit_values = sorted({r["units"] for r in rows})
            units = None
            for u in reversed(unit_values[: (len(unit_values) // 2) + 1]):
                kept = [r for r in rows if r["units"] >= u]
                if kept and ({r["category"] for r in kept} & prev_cats):
                    units = u
                    break
            if units is None:  # never expected with 10-14 rows over 3 categories
                raise RuntimeError(f"no viable units threshold for {DOMAIN} b{bucket} t{variant} seg {k}")
            recipe.append(("P2", {"k": k, "src": src, "units": units, "prev": prev, **nm}))
            segment = [
                _call("load_dataset", source=src, dest=nm["a"]),
                _call("filter_rows", src=nm["a"], dest=nm["b"], column="units", op="gte", value=units),
                _call("aggregate", src=nm["b"], dest=nm["c"], group_by="category", column="units", fn="sum"),
                _call("join_tables", left=prev, right=nm["c"], dest=nm["d"], on="category"),
                _call("sort_table", src=nm["d"], dest=nm["rep"], column="category", order="asc"),
            ]
        for step in segment:
            result = env.call(step["tool"], step["args"])
            if not result["ok"]:
                raise RuntimeError(f"canonical trace failed at {step}: {result['error']}")
        solution += segment

    final = env.snapshot()
    checker = Checker(
        assertions=[
            StateAssertion(path=["tables", f"report{k}"], op="eq", value=final["tables"][f"report{k}"])
            for k in range(1, n_segments + 1)
        ]
    )
    task = Task(
        task_id=f"{DOMAIN}-b{bucket:02d}-t{variant}",
        domain=DOMAIN,
        bucket=bucket,
        variant=variant,
        seed=seed,
        instruction=render_instruction(DOMAIN, recipe, 0),
        goal_instruction=render_goal_instruction(DOMAIN, recipe),
        paraphrases=load_paraphrases().get(f"{DOMAIN}-b{bucket:02d}-t{variant}", []),
        tool_whitelist=list(TOOL_NAMES[DOMAIN]),
        min_steps=bucket,
        checker=checker,
        solution=solution,
    )
    return task, recipe


def build_bundles() -> list[tuple[Task, Recipe]]:
    return [_build_one(b, v) for b in BUCKETS for v in VARIANTS]


def build_tasks() -> list[Task]:
    return [task for task, _ in build_bundles()]
