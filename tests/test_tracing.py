"""LangSmith wiring: correct names, and inert without credentials.

The load-bearing property is negative. `metrics.json` must carry project names so
every number is traceable to raw traces — but a project name is a *claim* that
traces exist. Since the name is a pure function of (config, condition, sha), it
would be trivial to stamp on every record whether tracing was on or not, and a
reader following it to a project that does not exist is worse off than one seeing
`null`. So: names only when traces were actually sent.

The enabled path has not been round-tripped against the live service (no
`LANGSMITH_API_KEY` here). These tests cover the naming, the tagging, and every
disabled path.
"""

import pytest

from arh.agent.replay import ReplayModel
from arh.runner import tracing
from arh.runner.episode import run_episode
from arh.tasks import load_suite


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


@pytest.fixture
def no_langsmith(monkeypatch):
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)


# ------------------------------------------------------------------ enablement


def test_tracing_needs_both_the_flag_and_the_key(monkeypatch):
    """Either half alone sends nothing: a flag with no key silently drops every
    trace, a key with the flag off never starts one."""
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert tracing.enabled() is False

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert tracing.enabled() is False, "flag without key must not claim tracing"

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-fake")
    assert tracing.enabled() is True

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert tracing.enabled() is False, "key without flag must not claim tracing"


@pytest.mark.parametrize("value,expected", [
    ("true", True), ("TRUE", True), ("1", True), ("yes", True), ("on", True),
    ("false", False), ("0", False), ("", False), ("maybe", False),
])
def test_tracing_flag_parsing(monkeypatch, value, expected):
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-fake")
    monkeypatch.setenv("LANGSMITH_TRACING", value)
    assert tracing.enabled() is expected


# ------------------------------------------------------------------- naming


def test_project_name_matches_the_specified_shape():
    name = tracing.project_name("smoke", 0.7, "none", False, "abc1234")
    assert name == "arh-smoke-t07-none-base-abc1234"


def test_project_name_separates_every_arm_and_commit():
    """Traces from different arms or different commits must not pool into one
    project, where they would be silently compared."""
    base = dict(config="smoke", git_sha="abc1234")
    names = {
        tracing.project_name(temperature=t, perturbation=p, intervention=i, **base)
        for t in (0.0, 0.7) for p in ("none", "fault") for i in (False, True)
    }
    assert len(names) == 8, "each arm needs its own project"

    a = tracing.project_name("smoke", 0.7, "none", False, "aaaaaaa")
    b = tracing.project_name("smoke", 0.7, "none", False, "bbbbbbb")
    assert a != b, "a code change can alter what an episode means"


def test_condition_slug_is_filename_safe():
    slug = tracing.condition_slug(0.0, "prompt", True)
    assert slug == "t0-prompt-iv"
    assert "." not in slug and " " not in slug


def test_run_tags_cover_everything_claude_md_names():
    tags = tracing.run_tags(task_id="pipeline-b05-t1", bucket=5, seed=42, k_index=3,
                            perturbation="fault", intervention=True)
    assert set(tags) == {
        "task:pipeline-b05-t1", "bucket:5", "seed:42", "k:3",
        "perturbation:fault", "intervention:true",
    }


# -------------------------------------------------------------- disabled path


def test_trace_episode_is_inert_without_credentials(no_langsmith):
    with tracing.trace_episode(
        config="smoke", temperature=0.7, perturbation="none", intervention=False,
        git_sha="abc1234", task_id="t1", bucket=5, seed=1, k_index=0,
    ) as handle:
        assert handle.enabled is False

    assert handle.project is None, "no project name without traces to point at"
    assert handle.run_id is None
    assert handle.tags == []


def test_episode_records_null_trace_fields_when_tracing_is_off(no_langsmith, suite):
    """The regression that matters: a project name here would be a fabricated
    traceability claim."""
    task = suite["pipeline-b05-t1"]
    rec = run_episode(task, ReplayModel(task.solution))

    assert rec.success is True
    assert rec.langsmith_project is None
    assert rec.langsmith_run_id is None
    assert rec.git_sha, "provenance still needs the commit"


def test_episode_survives_a_broken_tracing_backend(monkeypatch, suite):
    """A tracing failure is a traceability gap, not an agent failure — the
    outcome is decided by the checker and must be unaffected."""
    monkeypatch.setattr(tracing, "enabled", lambda: True)

    import arh.runner.episode as episode_mod
    from contextlib import contextmanager

    @contextmanager
    def exploding(**kwargs):
        handle = tracing.TraceHandle(enabled=True, project="arh-x", tags=[])
        yield handle
        raise RuntimeError("langsmith unreachable")

    monkeypatch.setattr(episode_mod, "trace_episode", exploding)
    task = suite["files-b05-t1"]

    with pytest.raises(RuntimeError):
        run_episode(task, ReplayModel(task.solution))
    # The failure surfaces rather than being swallowed into a wrong outcome: an
    # episode whose traceability broke is not an episode the agent failed, and the
    # orchestrator classifies raised errors as harness problems, not agent ones.


def test_metrics_collect_project_names_when_present():
    """metrics.json must carry the project names so numbers trace to raw runs."""
    from arh.metrics.aggregate import compute_metrics
    from arh.runner.record import EpisodeRecord

    def rec(project):
        return EpisodeRecord(
            episode_id=f"e-{project}", task_id="t1", domain="pipeline", bucket=5,
            variant=1, seed=1, k_index=0, temperature=0.7, success=True,
            langsmith_project=project,
        )

    m = compute_metrics([rec("arh-smoke-t07-none-base-aaa"), rec(None)])
    assert m["langsmith_projects"] == ["arh-smoke-t07-none-base-aaa"]
