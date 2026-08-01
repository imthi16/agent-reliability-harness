"""Phase 1 gate: task suite shape, determinism, checkers vs canonical and
hand-built solution traces, whitelists, frozen paraphrases."""

import pytest

from arh.agent.tools import TOOL_NAMES, make_env
from arh.config import BUCKETS, DOMAINS, VARIANTS
from arh.tasks import load_suite, select_tasks
from arh.tasks.perturb.build_paraphrases import build as build_paraphrases
from arh.tasks.schema import apply_solution, load_paraphrases


@pytest.fixture(scope="module")
def suite():
    return load_suite()


def _get(suite, task_id):
    return next(t for t in suite if t.task_id == task_id)


# ------------------------------------------------------------------ suite shape


def test_suite_shape(suite):
    assert len(suite) == 36
    assert len({t.task_id for t in suite}) == 36
    for domain in DOMAINS:
        per_domain = [t for t in suite if t.domain == domain]
        assert len(per_domain) == 12
        for bucket in BUCKETS:
            assert len([t for t in per_domain if t.bucket == bucket]) == 3
    for t in suite:
        assert t.bucket in BUCKETS
        assert t.variant in VARIANTS
        assert t.min_steps == t.bucket


def test_config_selection():
    smoke = select_tasks("smoke")
    assert len(smoke) == 12
    assert all(t.variant == 1 for t in smoke)
    assert len(select_tasks("full")) == 36


# ------------------------------------------------------------------ determinism


def test_suite_build_is_deterministic(suite):
    rebuilt = load_suite()
    for a, b in zip(suite, rebuilt):
        assert a.model_dump() == b.model_dump()


def test_env_determinism_and_isolation():
    for domain in DOMAINS:
        assert make_env(domain, 42).snapshot() == make_env(domain, 42).snapshot()
        assert make_env(domain, 43).snapshot() != make_env(domain, 42).snapshot()
    env_a, env_b = make_env("files", 7), make_env("files", 7)
    env_a.call("make_dir", {"path": "/x"})
    assert env_a.snapshot() != env_b.snapshot()


def test_unknown_tool_and_bad_args_are_soft_errors():
    env = make_env("pipeline", 1)
    r = env.call("rm_rf", {})
    assert r["ok"] is False and "unknown tool" in r["error"]
    r = env.call("load_dataset", {"nope": 1})
    assert r["ok"] is False and "invalid arguments" in r["error"]


def test_body_type_error_is_not_reported_as_bad_argument_names():
    """A TypeError from inside a tool must not be blamed on the argument names.

    The two are different mistakes needing opposite corrections, and conflating
    them cost the first intervention campaign 16 episodes: the agent passed
    `value` as a string, was told its argument *names* were wrong, found nothing
    to change about names that were already correct, and re-emitted a
    byte-identical call until its retries ran out. The error text is the only
    thing standing between the agent and that loop, so it is pinned here.
    """
    env = make_env("pipeline", 1)
    env.call("load_dataset", {"source": sorted(env.state["sources"])[0], "dest": "t"})

    # Correct names, but a value the body cannot compare against an int column.
    body = env.call("filter_rows",
                    {"src": "t", "dest": "u", "column": "amount", "op": "gte", "value": "301"})
    assert body["ok"] is False
    assert "invalid arguments" not in body["error"]
    assert "not supported between" in body["error"]

    # A real signature mismatch still says so, and still lists what was expected.
    sig = env.call("filter_rows",
                   {"source": "t", "dest": "u", "column": "amount", "op": "gte", "value": 301})
    assert sig["ok"] is False and "invalid arguments" in sig["error"]
    assert "'src'" in sig["error"]

    # The two diagnoses must be distinguishable — that is the whole point.
    assert body["error"] != sig["error"]


# ------------------------------------------------------------------ canonical traces


def test_every_canonical_trace_passes_its_checker(suite):
    for t in suite:
        env = make_env(t.domain, t.seed)
        results = apply_solution(env, t.solution)
        bad = [r for r in results if not r["ok"]]
        assert not bad, (t.task_id, bad)
        assert len(t.solution) == t.min_steps == t.bucket
        snap = env.snapshot()
        assert t.checker.check(snap), (t.task_id, t.checker.failures(snap))


def test_solutions_stay_within_whitelist(suite):
    for t in suite:
        assert set(t.tool_whitelist) == set(TOOL_NAMES[t.domain])
        assert {s["tool"] for s in t.solution} <= set(t.tool_whitelist)


def test_truncated_trace_fails_checker(suite):
    for t in suite:
        if not (t.bucket == 5 and t.variant == 1):
            continue
        env = make_env(t.domain, t.seed)
        apply_solution(env, t.solution[:-1])
        assert not t.checker.check(env.snapshot()), t.task_id


# ------------------------------------------------------------------ hand-built traces
# Written by hand from the rendered instructions (not from the generator), so a
# generator that drifts from its own instructions fails here.


def test_hand_trace_pipeline_b05_t1(suite):
    t = _get(suite, "pipeline-b05-t1")
    env = make_env("pipeline", t.seed)
    steps = [
        ("load_dataset", {"source": "upgrades_q4", "dest": "g1a"}),
        ("filter_rows", {"src": "g1a", "dest": "g1b", "column": "amount", "op": "gte", "value": 301}),
        ("filter_rows", {"src": "g1b", "dest": "g1c", "column": "region", "op": "eq", "value": "north"}),
        ("aggregate", {"src": "g1c", "dest": "g1d", "group_by": "category", "column": "amount", "fn": "sum"}),
        ("sort_table", {"src": "g1d", "dest": "report1", "column": "sum_amount", "order": "desc"}),
    ]
    for tool, args in steps:
        r = env.call(tool, args)
        assert r["ok"], r
    assert t.checker.check(env.snapshot())

    # near miss: wrong final table name must fail
    env2 = make_env("pipeline", t.seed)
    for tool, args in steps[:-1]:
        assert env2.call(tool, args)["ok"]
    env2.call("sort_table", {"src": "g1d", "dest": "report_1", "column": "sum_amount", "order": "desc"})
    assert not t.checker.check(env2.snapshot())


def test_hand_trace_files_b05_t1(suite):
    t = _get(suite, "files-b05-t1")
    env = make_env("files", t.seed)
    assert env.call("make_dir", {"path": "/out1"})["ok"]
    grep = env.call("grep_file", {"path": "/data/cache.log", "substring": "ERROR"})
    assert grep["ok"]
    lines = grep["result"]["lines"]
    assert lines
    rep = "/out1/report1.txt"
    assert env.call("write_file", {"path": rep, "content": "REPORT 1"})["ok"]
    assert env.call("append_line", {"path": rep, "text": "\n".join(lines)})["ok"]
    assert env.call("append_line", {"path": rep, "text": f"total={len(lines)}"})["ok"]
    assert t.checker.check(env.snapshot())

    # near miss: header content off by one space must fail
    env2 = make_env("files", t.seed)
    env2.call("make_dir", {"path": "/out1"})
    env2.call("write_file", {"path": rep, "content": "REPORT  1"})
    env2.call("append_line", {"path": rep, "text": "\n".join(lines)})
    env2.call("append_line", {"path": rep, "text": f"total={len(lines)}"})
    assert not t.checker.check(env2.snapshot())


def test_hand_trace_orders_b05_t1(suite):
    t = _get(suite, "orders-b05-t1")
    env = make_env("orders", t.seed)
    cust = env.call("find_customer", {"email": "hugo.meyer@example.com"})
    assert cust["ok"]
    created = env.call("create_order", {"customer_id": cust["result"]["customer_id"]})
    assert created["ok"]
    oid = created["result"]["order_id"]
    assert env.call("add_item", {"order_id": oid, "sku": "SKU-G8", "qty": 5})["ok"]
    assert env.call("add_item", {"order_id": oid, "sku": "SKU-D6", "qty": 1})["ok"]
    assert env.call("submit_order", {"order_id": oid})["ok"]
    assert t.checker.check(env.snapshot())

    # near miss: wrong quantity must fail
    env2 = make_env("orders", t.seed)
    cust2 = env2.call("find_customer", {"email": "hugo.meyer@example.com"})["result"]
    oid2 = env2.call("create_order", {"customer_id": cust2["customer_id"]})["result"]["order_id"]
    env2.call("add_item", {"order_id": oid2, "sku": "SKU-G8", "qty": 4})
    env2.call("add_item", {"order_id": oid2, "sku": "SKU-D6", "qty": 1})
    env2.call("submit_order", {"order_id": oid2})
    assert not t.checker.check(env2.snapshot())


# ------------------------------------------------------------------ paraphrases


def test_paraphrases_committed_and_in_sync(suite):
    frozen = load_paraphrases()
    assert set(frozen) == {t.task_id for t in suite}, "paraphrases.json out of date"
    for t in suite:
        assert len(t.paraphrases) == 3, t.task_id
        assert all(p and p != t.instruction for p in t.paraphrases), t.task_id
    # committed file must match what the templates render (rebuild-and-compare)
    assert build_paraphrases() == frozen
