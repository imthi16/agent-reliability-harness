"""Domain 3: mock order/CRM workflows.

The opener (O1) places an order for a customer identified only by email;
every later segment (O2) reads an archived order (contents hidden in seeded
state — the agent must retrieve it) and places a dependent order for the same
customer with that order's first line-item sku. Order ids are sequential, so
any extra or missing order shifts the expected state.
"""

from __future__ import annotations

import random
from zlib import crc32

from arh.agent.tools import TOOL_NAMES, make_env
from arh.config import BUCKETS, VARIANTS
from arh.tasks.schema import Checker, StateAssertion, Task, load_paraphrases
from arh.tasks.wordings import Recipe, render_goal_instruction, render_instruction

DOMAIN = "orders"


def _seed(bucket: int, variant: int) -> int:
    return crc32(f"arh:{DOMAIN}:b{bucket}:t{variant}".encode()) & 0x7FFFFFFF


def _call(tool: str, **args) -> dict:
    return {"tool": tool, "args": args}


def _build_one(bucket: int, variant: int) -> tuple[Task, Recipe]:
    seed = _seed(bucket, variant)
    env = make_env(DOMAIN, seed)
    rng = random.Random(seed ^ 0x5EED)
    n_segments = bucket // 5

    customers = env.state["customers"]
    email = customers[rng.choice(sorted(customers))]["email"]
    sku1, sku2 = rng.sample(sorted(env.state["products"]), 2)
    q1, q2 = rng.randint(1, 5), rng.randint(1, 5)
    arch_ids = rng.sample(sorted(o for o in env.state["orders"]), n_segments - 1) if n_segments > 1 else []

    recipe: Recipe = []
    solution: list[dict] = []
    for k in range(1, n_segments + 1):
        oid = f"ORD-{1000 + k}"
        if k == 1:
            cust_id = next(c for c in customers if customers[c]["email"] == email)
            recipe.append(("O1", {"k": k, "email": email, "q1": q1, "sku1": sku1, "q2": q2, "sku2": sku2}))
            segment = [
                _call("find_customer", email=email),
                _call("create_order", customer_id=cust_id),
                _call("add_item", order_id=oid, sku=sku1, qty=q1),
                _call("add_item", order_id=oid, sku=sku2, qty=q2),
                _call("submit_order", order_id=oid),
            ]
        else:
            arch = arch_ids[k - 2]
            arch_order = env.state["orders"][arch]
            q = rng.randint(1, 5)
            disc = rng.choice([5, 10, 15, 20])
            recipe.append(("O2", {"k": k, "arch": arch, "q": q, "disc": disc}))
            segment = [
                _call("get_order", order_id=arch),
                _call("create_order", customer_id=arch_order["customer_id"]),
                _call("add_item", order_id=oid, sku=arch_order["items"][0]["sku"], qty=q),
                _call("apply_discount", order_id=oid, percent=disc),
                _call("submit_order", order_id=oid),
            ]
        for step in segment:
            result = env.call(step["tool"], step["args"])
            if not result["ok"]:
                raise RuntimeError(f"canonical trace failed at {step}: {result['error']}")
        solution += segment

    final = env.snapshot()
    checker = Checker(
        assertions=[
            StateAssertion(path=["orders"], op="eq", value=final["orders"]),
            StateAssertion(path=["products"], op="eq", value=final["products"]),
            StateAssertion(path=["customers"], op="eq", value=final["customers"]),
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
