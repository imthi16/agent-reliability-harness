"""Task suite: 3 domains x 4 horizon buckets x 3 variants = 36 tasks."""

from __future__ import annotations

from arh.config import PLANS
from arh.tasks.schema import Task


def _suites():
    # imported lazily: the suites import arh.agent.tools, which imports
    # arh.tasks.schema — a top-level import here would be circular
    from arh.tasks import suite_files, suite_orders, suite_pipeline

    return suite_pipeline, suite_files, suite_orders


def load_suite() -> list[Task]:
    """All 36 tasks, ordered by (domain, bucket, variant)."""
    return [task for suite in _suites() for task in suite.build_tasks()]


def load_bundles() -> list[tuple]:
    """(task, recipe) pairs for all 36 tasks — recipes drive paraphrase rendering."""
    return [bundle for suite in _suites() for bundle in suite.build_bundles()]


def select_tasks(config: str) -> list[Task]:
    """Tasks included in a named run config ('smoke' -> 12, 'full' -> 36)."""
    plan = PLANS[config]
    return [t for t in load_suite() if t.variant in plan.variants]
