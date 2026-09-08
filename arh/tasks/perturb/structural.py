"""Structural perturbation: observations rendered as YAML instead of JSON (R_struct).

The perturbation changes only the *encoding* of tool results. Same tools, same
arguments, same state transitions, same instruction — so any accuracy the agent
loses is attributable to observation format alone.

**This module exists because the mapping from perturbation name to observation
format has to live somewhere single and authoritative.** It previously lived
nowhere: `render_observation` accepted a format and `run_episode` accepted an
`obs_format`, but nothing connected `perturbation="struct"` to `"yaml"`. Running
the struct arm therefore produced episodes identical to the baseline, and
`R_struct` came out at exactly 1.0 — "perfectly robust to observation format" —
measured on an agent whose observations were never perturbed. That 1.0 then
averaged into `R_Rob`, inflating a third of the headline profile with a
measurement that did not happen. `obs_format_for` is now the only answer to
"what does this perturbation change", and `tests/test_perturb.py` pins that the
struct arm actually reaches the model as YAML.
"""

from __future__ import annotations

import json
from typing import Any

# What each perturbation does to the observation encoding. Every arm is listed
# explicitly, including the ones that change nothing, so adding a perturbation
# forces a decision here rather than silently defaulting to JSON.
OBS_FORMAT_BY_PERTURBATION: dict[str, str] = {
    "none": "json",
    "prompt": "json",       # perturbs the instruction wording
    "fault": "json",        # perturbs tool reliability
    "struct": "yaml",       # perturbs the observation encoding — this arm
    "goal": "json",         # withholds the decomposition; observations unchanged
}

DEFAULT_OBS_FORMAT = "json"


def obs_format_for(perturbation: str) -> str:
    """The observation encoding a perturbation implies."""
    return OBS_FORMAT_BY_PERTURBATION.get(perturbation, DEFAULT_OBS_FORMAT)


def render_observation(result: dict, fmt: str = DEFAULT_OBS_FORMAT) -> str:
    """Render a tool result for the model. `yaml` is the R_struct perturbation.

    JSON is emitted with sorted keys so two runs of the same trajectory produce
    byte-identical observations; the YAML writer sorts for the same reason.
    """
    if fmt == "yaml":
        return to_yaml(result)
    return json.dumps(result, sort_keys=True, default=str)


def to_yaml(value: Any, indent: int = 0) -> str:
    """Minimal deterministic YAML writer.

    Hand-rolled rather than pulled from PyYAML: the point of the perturbation is
    a *recognisably different encoding*, not YAML conformance, and a dependency
    whose default flow style could change between versions would silently alter
    the perturbation from one campaign to the next.
    """
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return f"{pad}{{}}"
        return "\n".join(
            f"{pad}{k}:" + ("\n" + to_yaml(v, indent + 1) if isinstance(v, (dict, list)) and v
                            else f" {json.dumps(v, default=str)}")
            for k, v in sorted(value.items())
        )
    if isinstance(value, list):
        if not value:
            return f"{pad}[]"
        return "\n".join(
            f"{pad}-" + ("\n" + to_yaml(v, indent + 1) if isinstance(v, (dict, list)) and v
                         else f" {json.dumps(v, default=str)}")
            for v in value
        )
    return f"{pad}{json.dumps(value, default=str)}"
