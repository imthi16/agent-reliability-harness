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


# ---------------------------------------------------- structural (R_struct)


def test_struct_perturbation_actually_reaches_the_model_as_yaml():
    """The regression this file exists to prevent.

    `perturbation` and `obs_format` used to be independent, so the struct arm
    rendered JSON like every other arm: the episodes were identical to baseline,
    R_struct came out at exactly 1.0 ("perfectly robust to observation format")
    on an agent whose observations were never perturbed, and that 1.0 averaged
    into R_Rob — inflating a third of the headline profile with a measurement
    that never happened. Asserting the *observation the model received* is the
    only check that catches it; episode outcomes look fine either way.
    """
    from langchain_core.messages import ToolMessage

    from arh.agent.replay import ReplayModel
    from arh.runner.episode import run_episode
    from arh.tasks import load_suite

    class Spy(ReplayModel):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.observations: list[str] = []

        def invoke(self, messages, *args, **kwargs):
            for m in messages:
                if isinstance(m, ToolMessage):
                    self.observations.append(str(m.content))
            return super().invoke(messages, *args, **kwargs)

    task = next(t for t in load_suite() if t.task_id == "pipeline-b05-t1")

    plain = Spy(task.solution)
    run_episode(task, plain, perturbation="none")
    assert all(o.lstrip().startswith("{") for o in plain.observations)

    perturbed = Spy(task.solution)
    run_episode(task, perturbed, perturbation="struct")
    assert perturbed.observations, "the struct arm executed no tool calls"
    assert not any(o.lstrip().startswith("{") for o in perturbed.observations)
    assert any("ok: true" in o for o in perturbed.observations)


def test_every_perturbation_declares_its_observation_format():
    """A new arm must decide explicitly, not inherit JSON by falling through."""
    from arh.runner.record import EpisodeRecord
    from arh.tasks.perturb.structural import OBS_FORMAT_BY_PERTURBATION, obs_format_for

    declared = set(OBS_FORMAT_BY_PERTURBATION)
    arms = set(EpisodeRecord.model_fields["perturbation"].annotation.__args__)
    assert arms <= declared, f"perturbations with no declared format: {arms - declared}"
    assert obs_format_for("struct") == "yaml"
    assert obs_format_for("none") == "json"


def test_explicit_obs_format_still_overrides_the_perturbation():
    """Kept so a test can exercise an encoding without adopting a whole arm."""
    from arh.agent.replay import ReplayModel
    from arh.runner.episode import run_episode
    from arh.tasks import load_suite

    task = next(t for t in load_suite() if t.task_id == "files-b05-t1")
    rec = run_episode(task, ReplayModel(task.solution), perturbation="struct",
                      obs_format="json")
    assert rec.success is True


def test_yaml_rendering_is_deterministic_and_recognisably_not_json():
    from arh.tasks.perturb.structural import render_observation, to_yaml

    payload = {"ok": True, "result": {"rows": 3, "table": "r1"}, "items": [1, 2]}
    once, twice = to_yaml(payload), to_yaml(payload)
    assert once == twice, "two renders of one payload must be byte-identical"
    assert render_observation(payload, "yaml") == once
    assert not once.lstrip().startswith("{")
    assert "ok: true" in once
    # empty containers still render, rather than vanishing
    assert to_yaml({}) == "{}" and to_yaml([]) == "[]"
