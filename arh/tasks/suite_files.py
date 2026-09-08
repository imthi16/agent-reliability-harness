"""Domain 2: simulated-filesystem workflows.

The opener (F1) builds /out1/report1.txt from a grep over a seeded log file;
every later segment (F2) copies the previous report forward and appends its
own matches, so the final file content depends on every earlier segment.
Matched lines are only discoverable via grep (hidden in seeded state).
"""

from __future__ import annotations

import random
from zlib import crc32

from arh.agent.tools import LOG_TAGS, TOOL_NAMES, make_env
from arh.config import BUCKETS, VARIANTS
from arh.tasks.schema import Checker, StateAssertion, Task, load_paraphrases
from arh.tasks.wordings import Recipe, render_goal_instruction, render_instruction

DOMAIN = "files"


def _seed(bucket: int, variant: int) -> int:
    return crc32(f"arh:{DOMAIN}:b{bucket}:t{variant}".encode()) & 0x7FFFFFFF


def _call(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def _pick_key(lines: list[str]) -> str:
    for min_count in (2, 1):
        for tag in LOG_TAGS:
            if sum(tag in line for line in lines) >= min_count:
                return tag
    raise RuntimeError("no usable grep key in seeded file")


def _build_one(bucket: int, variant: int) -> tuple[Task, Recipe]:
    seed = _seed(bucket, variant)
    env = make_env(DOMAIN, seed)
    rng = random.Random(seed ^ 0x5EED)
    n_segments = bucket // 5
    src_names = rng.sample(sorted(env.state["files"]), n_segments)

    recipe: Recipe = []
    solution: list[dict] = []
    for k in range(1, n_segments + 1):
        src = src_names[k - 1]
        lines = env.state["files"][src].split("\n")
        key = _pick_key(lines)
        matched = [line for line in lines if key in line]
        block = "\n".join(matched)
        rep = f"/out{k}/report{k}.txt"
        if k == 1:
            recipe.append(("F1", {"k": k, "src": src, "key": key, "rep": rep}))
            segment = [
                _call("make_dir", path=f"/out{k}"),
                _call("grep_file", path=src, substring=key),
                _call("write_file", path=rep, content=f"REPORT {k}"),
                _call("append_line", path=rep, text=block),
                _call("append_line", path=rep, text=f"total={len(matched)}"),
            ]
        else:
            prev_rep = f"/out{k - 1}/report{k - 1}.txt"
            recipe.append(("F2", {"k": k, "src": src, "key": key, "rep": rep, "prev_rep": prev_rep}))
            segment = [
                _call("make_dir", path=f"/out{k}"),
                _call("copy_file", src=prev_rep, dst=rep),
                _call("grep_file", path=src, substring=key),
                _call("append_line", path=rep, text=block),
                _call("append_line", path=rep, text=f"total={len(matched)}"),
            ]
        for step in segment:
            result = env.call(step["tool"], step["args"])
            if not result["ok"]:
                raise RuntimeError(f"canonical trace failed at {step}: {result['error']}")
        solution += segment

    final = env.snapshot()
    assertions = []
    for k in range(1, n_segments + 1):
        rep = f"/out{k}/report{k}.txt"
        assertions.append(StateAssertion(path=["files", rep], op="eq", value=final["files"][rep]))
        assertions.append(StateAssertion(path=["dirs"], op="contains", value=f"/out{k}"))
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
        checker=Checker(assertions=assertions),
        solution=solution,
    )
    return task, recipe


def build_bundles() -> list[tuple[Task, Recipe]]:
    return [_build_one(b, v) for b in BUCKETS for v in VARIANTS]


def build_tasks() -> list[Task]:
    return [task for task, _ in build_bundles()]
