"""Fault-injection wrapper: deterministic per (episode_seed, step), ~15% rate,
never mutates environment state."""

from arh.agent.tools import make_env
from arh.tasks.perturb.faults import FAULT_MESSAGE, FaultInjector, FaultyEnv


def test_fault_sequence_is_deterministic():
    a = [FaultInjector(123).should_fail(i) for i in range(500)]
    b = [FaultInjector(123).should_fail(i) for i in range(500)]
    assert a == b
    assert a != [FaultInjector(124).should_fail(i) for i in range(500)]


def test_fault_rate_close_to_nominal():
    n = 4000
    hits = sum(FaultInjector(7).should_fail(i) for i in range(n))
    assert 0.11 <= hits / n <= 0.19  # nominal 0.15


def test_faulty_env_injects_and_preserves_state():
    env = make_env("files", 5)
    wrapped = FaultyEnv(env, episode_seed=99)
    injected = None
    for i in range(200):
        path = f"/d{i}"
        r = wrapped.call("make_dir", {"path": path})
        if not r["ok"]:
            injected = (path, r)
            break
    assert injected is not None, "no fault within 200 steps at rate 0.15 — injector broken"
    path, r = injected
    assert r["error"] == FAULT_MESSAGE
    assert path not in env.snapshot()["dirs"]  # injected fault did not touch state
    assert wrapped.faults_injected == 1


def test_faulty_env_passes_calls_through():
    env = make_env("orders", 11)
    wrapped = FaultyEnv(env, episode_seed=3)
    ok_step = next(i for i in range(100) if not wrapped.injector.should_fail(i))
    wrapped.step_index = ok_step
    r = wrapped.call("list_products", {})
    assert r["ok"] and len(r["result"]["products"]) == 8
