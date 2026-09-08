"""Ordered provider credentials, and rotation across independent quota pools.

**The invariant this module exists to guarantee: a key value never appears in
output.** Callers obtain one only through `current()`, to hand straight to the
SDK; everything user-facing goes through `label()`, which yields "key 2 of 2".
Nothing here logs, prints, or writes a key, and `__repr__` is overridden because
a dataclass-style default would dump the whole list into a traceback.

Why this exists: the Gemini free-tier cap is
`GenerateRequestsPerDayPerProjectPerModel` — 500/day, scoped to the *project*. A
second key on the same project shares that pool and buys nothing (verified
2026-07-29, 0 episodes collected). A key on a *different* project has its own
500, verified 2026-07-30 by probing at proven exhaustion: the drained key
returned 429 while the new key returned 200 for the same model in the same
minute. So rotation is worth exactly as much as the keys are distinct projects,
and nothing here can tell the difference — it rotates, observes whether the next
key works, and reports honestly either way.

Keys are read from numbered environment variables, in order:

    GOOGLE_API_KEY, GOOGLE_API_KEY_2, GOOGLE_API_KEY_3, ...

Numbered rather than one comma-separated variable on purpose: each value stays
independently valid and copy-pasteable, a malformed entry cannot corrupt its
neighbours, and there is no delimiter to collide with a key's own characters.
The scan stops at the first gap, so `GOOGLE_API_KEY_3` without `_2` is ignored
rather than silently reordering the rotation.
"""

from __future__ import annotations

import os

# Highest suffix considered. A bound rather than an unbounded scan: without one, a
# typo'd variable name would be indistinguishable from "no more keys".
MAX_KEYS = 8

_BASE_VAR = {"google": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def env_var_names(provider: str) -> list[str]:
    """The variables consulted, in rotation order. Names only — never values."""
    base = _BASE_VAR.get(provider)
    if base is None:
        return []
    return [base] + [f"{base}_{i}" for i in range(2, MAX_KEYS + 1)]


def discover(provider: str) -> list[str]:
    """Ordered, de-duplicated keys for `provider` from the environment.

    De-duplication is not tidiness: two variables holding the same value would
    make `advance()` report a successful rotation onto the pool that just 429'd,
    which reads in the log exactly like finding a fresh one.
    """
    keys: list[str] = []
    for name in env_var_names(provider):
        value = (os.environ.get(name) or "").strip()
        if not value:
            break                   # stop at the first gap; see module docstring
        if value not in keys:
            keys.append(value)
    return keys


class KeyRotator:
    """Ordered keys with a cursor. Advancing is one-way within a sitting.

    One-way because the only reason to advance is a per-day 429, and that pool
    stays drained until the midnight-Pacific reset — cycling back would re-probe
    a key already known to be exhausted and turn a clean stop into a loop.
    """

    def __init__(self, keys: list[str]) -> None:
        self._keys = list(keys)
        self._i = 0
        self.n_rotations = 0

    def __repr__(self) -> str:      # never leak key material into a traceback
        return f"KeyRotator(n_keys={len(self._keys)}, index={self._i})"

    @property
    def n_keys(self) -> int:
        return len(self._keys)

    def current(self) -> str | None:
        """The key to use now, or None when the environment supplied none.

        None is returned rather than raising so a clean clone with no credentials
        behaves exactly as it did before this module existed: the SDK raises its
        own authentication error at call time, and every offline path (tests,
        `--dry-run`, `arh metrics`, `arh report`) keeps working.
        """
        if self._i < len(self._keys):
            return self._keys[self._i]
        return None

    def label(self) -> str:
        """Human-facing position, safe to log."""
        return f"key {self._i + 1} of {len(self._keys)}" if self._keys else "no key configured"

    def advance(self) -> bool:
        """Move to the next key. True if one was available, False if exhausted."""
        if self._i + 1 >= len(self._keys):
            return False
        self._i += 1
        self.n_rotations += 1
        return True


_rotator: KeyRotator | None = None


def get_rotator(provider: str | None = None) -> KeyRotator:
    """Process-wide rotator, built once so the cursor survives across episodes."""
    global _rotator
    if _rotator is None:
        if provider is None:
            from arh.config import get_settings
            provider = get_settings().arh_provider
        _rotator = KeyRotator(discover(provider))
    return _rotator


def reset_rotator() -> None:
    """Drop the cached rotator. For tests, and for a fresh sitting in-process."""
    global _rotator
    _rotator = None
