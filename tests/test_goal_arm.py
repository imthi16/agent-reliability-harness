"""The goal-only spec regime: less guidance, identical ground truth.

The enumerated baseline reports p_hat = 1.0 and s(B) = 1.000 flat from B=5 to
B=40 — no horizon decay whatsoever. The reason is in the instructions: all four
wordings name every tool call, every intermediate table and every parameter, so
each step is a transcription of one clause and there is no per-step uncertainty
to compound. The `goal` arm withholds the decomposition.

These tests pin the two properties that make the arm's numbers mean anything:

1. **Satisfiable** — the canonical trace still passes the checker under the goal
   instruction. If it did not, a failure would be an unsatisfiable task
   masquerading as a measured collapse, which is the failure mode this whole
   file exists to prevent.
2. **Actually withholding** — the intermediate names really are absent. A goal
   instruction that still leaked `g1a`/`g1b` would be a paraphrase wearing the
   arm's name, and would report a spurious null result.
"""

import pytest

from arh.agent.replay import ReplayModel
from arh.metrics.aggregate import compute_metrics
from arh.metrics.robustness import PERTURBATIONS, robustness_profile
from arh.runner.episode import run_episode
from arh.tasks import load_bundles, load_suite
from arh.tasks.wordings import GOAL_SEGMENTS, N_WORDINGS, render_goal_instruction


@pytest.fixture(scope="module")
def suite():
    return {t.task_id: t for t in load_suite()}


ONE_PER_DOMAIN = ["pipeline-b05-t1", "files-b05-t1", "orders-b05-t1"]
LONG_PER_DOMAIN = ["pipeline-b40-t1", "files-b40-t1", "orders-b40-t1"]


def test_every_task_has_a_goal_instruction(suite):
    for task in suite.values():
        assert task.goal_instruction, task.task_id
        assert task.goal_instruction != task.instruction, task.task_id
        assert task.goal_instruction not in task.paraphrases, task.task_id


@pytest.mark.parametrize("task_id", ONE_PER_DOMAIN + LONG_PER_DOMAIN)
def test_canonical_trace_still_satisfies_the_checker(suite, task_id):
    """The withheld decomposition changes the prompt, never the ground truth."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution), k_index=0,
                      perturbation="goal")
    assert rec.success, (task_id, rec.failure_mode, rec.checker_failures)


@pytest.mark.parametrize("task_id", ONE_PER_DOMAIN)
def test_a_truncated_trace_still_fails(suite, task_id):
    """Satisfiability must not have been bought by loosening the checker."""
    task = suite[task_id]
    rec = run_episode(task, ReplayModel(task.solution[:-1]), k_index=0,
                      perturbation="goal")
    assert not rec.success


def test_intermediate_table_names_are_withheld(suite):
    """The pipeline arm's whole point: the agent must invent its own scratch names.

    The enumerated instruction hands over g1a..g1d; the goal instruction names
    only the reportK tables, which the checker pins and so cannot be withheld.

    Every paraphrase hands them over too — which is precisely why the `prompt`
    arm cannot produce a horizon collapse and this arm can. A paraphrase reworders
    the recipe; it does not remove it.
    """
    for task in suite.values():
        if task.domain != "pipeline":
            continue
        for seg in range(1, task.bucket // 5 + 1):
            for suffix in "abcd":
                name = f"g{seg}{suffix}"
                for wording in [task.instruction, *task.paraphrases]:
                    assert name in wording, f"{task.task_id}: fixture drift, no {name}"
                assert name not in task.goal_instruction, \
                    f"{task.task_id}: {name} leaked into the goal instruction"


def test_checker_pinned_targets_are_retained(suite):
    """Withholding guidance must not withhold what the checker asserts on."""
    for task in suite.values():
        for seg in range(1, task.bucket // 5 + 1):
            if task.domain == "pipeline":
                assert f"report{seg}" in task.goal_instruction, task.task_id
            elif task.domain == "files":
                assert f"/out{seg}/report{seg}.txt" in task.goal_instruction, task.task_id
                assert f"total=N" in task.goal_instruction, task.task_id


# The operation words the enumerated instruction spends on naming each tool
# call. Character count is not the measure here — stating an end state
# declaratively is sometimes *longer* than listing imperatives — so what is
# pinned is that the procedure itself is gone.
PROCEDURAL_WORDS = {
    "pipeline": ["load", "filter", "aggregate", "sort", "group"],
    "files": ["create", "search", "write", "append"],
    "orders": ["look up", "create", "add ", "submit the"],
}
# Words the chained segment introduces, so they appear only in a B>=10 task.
CHAINED_ONLY = {"pipeline": [], "files": ["copy"], "orders": ["apply"]}
# Documented exception: pipeline's goal text keeps the word "join", because a
# join is the *shape of the target table*, not a step toward it — there is no way
# to state goal k's end state without it. Every other operation word is gone.


def test_the_procedure_is_withheld_not_merely_reworded(suite):
    """Every wording behind R_prompt spells out the tool calls; goal spells none.

    This is the difference between the `prompt` arm and this one: a paraphrase
    keeps all five operation words per segment and only rewords them, so it
    cannot create per-step uncertainty. Here they are absent entirely and the
    agent has to derive the sequence from the target state.
    """
    for task in suite.values():
        goal = task.goal_instruction.lower()
        words = list(PROCEDURAL_WORDS[task.domain])
        if task.bucket >= 10:
            words += CHAINED_ONLY[task.domain]
        assert words, task.domain
        for word in words:
            assert word in task.instruction.lower(), \
                f"{task.task_id}: fixture drift, {word!r} missing from the canonical wording"
            assert word not in goal, \
                f"{task.task_id}: {word!r} leaked into the goal instruction"


def test_goal_rendering_is_deterministic():
    """Same contract as the rest of the suite: pure function of the recipe."""
    a = {t.task_id: render_goal_instruction(t.domain, r) for t, r in load_bundles()}
    b = {t.task_id: render_goal_instruction(t.domain, r) for t, r in load_bundles()}
    assert a == b


def test_goal_regime_is_not_a_paraphrase():
    """It must stay out of paraphrases.json — one rendering, not a 5th wording."""
    assert N_WORDINGS == 4
    assert set(GOAL_SEGMENTS) == {"P1", "P2", "F1", "F2", "O1", "O2"}


# --------------------------------------------------------------------------
# Aggregation: the goal arm must not silently move R_Rob.
# --------------------------------------------------------------------------


def _episodes(suite, task_ids, perturbation, *, fail_from=None, k_runs=4):
    out = []
    for task_id in task_ids:
        task = suite[task_id]
        for k in range(k_runs):
            drop = fail_from is not None and k >= fail_from
            script = task.solution[:-1] if drop else task.solution
            out.append(run_episode(task, ReplayModel(script), k_index=k,
                                   temperature=0.7, perturbation=perturbation))
    return out


def test_goal_is_not_a_robustness_perturbation():
    assert "goal" not in PERTURBATIONS


def test_goal_episodes_leave_R_Rob_untouched(suite):
    base = _episodes(suite, ONE_PER_DOMAIN, "none")
    prompt = _episodes(suite, ONE_PER_DOMAIN, "prompt")
    before = robustness_profile(base + prompt)

    goal = _episodes(suite, ONE_PER_DOMAIN, "goal", fail_from=1)  # 3/4 fail
    after = robustness_profile(base + prompt + goal)

    assert after == before


def test_goal_episodes_stay_out_of_the_headline(suite):
    """The reported profile describes the enumerated agent, as it always has."""
    base = _episodes(suite, ONE_PER_DOMAIN, "none")
    goal = _episodes(suite, ONE_PER_DOMAIN, "goal", fail_from=0)  # all fail

    assert compute_metrics(base + goal)["pass_k"] == compute_metrics(base)["pass_k"]


def test_spec_regimes_is_null_until_the_arm_runs(suite):
    assert compute_metrics(_episodes(suite, ONE_PER_DOMAIN, "none"))["spec_regimes"] is None


def test_spec_regimes_reports_the_paired_delta(suite):
    base = _episodes(suite, ONE_PER_DOMAIN, "none")            # 4/4 pass
    goal = _episodes(suite, ONE_PER_DOMAIN, "goal", fail_from=2)  # 2/4 pass

    regimes = compute_metrics(base + goal)["spec_regimes"]

    assert regimes["n_cells_paired"] == 12
    assert regimes["enumerated"]["accuracy"] == pytest.approx(1.0)
    assert regimes["goal_only"]["accuracy"] == pytest.approx(0.5)
    assert regimes["delta"]["accuracy_points"] == pytest.approx(-50.0)
    # 2 of 4 runs pass per task -> pass^1 = 0.5, pass^4 = 0
    assert regimes["goal_only"]["pass_k"]["4"] == pytest.approx(0.0)
    assert regimes["delta"]["pass_k_max_points"] == pytest.approx(-100.0)


def test_spec_regimes_pairs_on_shared_cells_only(suite):
    """A half-finished goal arm must not read as a collapse via task coverage.

    The enumerated arm covers b05 and b40; the goal arm has only reached b05 and
    passes everything it ran. The paired comparison must report no difference,
    not a deficit manufactured by comparing different tasks.
    """
    base = _episodes(suite, ["pipeline-b05-t1", "pipeline-b40-t1"], "none")
    goal = _episodes(suite, ["pipeline-b05-t1"], "goal")

    regimes = compute_metrics(base + goal)["spec_regimes"]

    assert regimes["n_cells_paired"] == 4
    assert regimes["enumerated"]["n_episodes"] == 4
    assert regimes["delta"]["accuracy_points"] == pytest.approx(0.0)
