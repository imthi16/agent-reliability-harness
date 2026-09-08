"""Credential discovery and rotation.

Rotation exists because the Gemini free-tier cap is per *project*, so a key on a
different project carries its own 500/day (verified 2026-07-30 against the live
API). These tests pin the parts that would fail silently: a rotation that lands
back on the pool that just 429'd, a gap in the numbered variables reordering the
list, and key material reaching output.
"""

from __future__ import annotations

import pytest

from arh.agent.keys import KeyRotator, discover, env_var_names, get_rotator, reset_rotator


@pytest.fixture(autouse=True)
def _clean_rotator(monkeypatch):
    """Every test starts with no cached rotator and no inherited credentials."""
    reset_rotator()
    for name in env_var_names("google") + env_var_names("anthropic"):
        monkeypatch.delenv(name, raising=False)
    yield
    reset_rotator()


# ------------------------------------------------------------------ discovery


def test_keys_are_discovered_in_rotation_order(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "k2")
    monkeypatch.setenv("GOOGLE_API_KEY_3", "k3")
    assert discover("google") == ["k1", "k2", "k3"]


def test_discovery_stops_at_the_first_gap(monkeypatch):
    """`_3` without `_2` is ignored, not silently promoted into slot 2.

    Promoting it would rotate onto a key the operator did not think was next,
    which is the sort of thing noticed only when a sitting spends the wrong pool.
    """
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    monkeypatch.setenv("GOOGLE_API_KEY_3", "k3")
    assert discover("google") == ["k1"]


def test_duplicate_keys_are_collapsed(monkeypatch):
    """Two variables holding one value must not look like two pools.

    Otherwise `advance()` reports a successful rotation onto the very pool that
    just returned 429 — which in the log is indistinguishable from finding a
    fresh one, and yields a sitting that collects nothing while claiming to have
    rotated.
    """
    monkeypatch.setenv("GOOGLE_API_KEY", "same")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "same")
    assert discover("google") == ["same"]
    assert KeyRotator(discover("google")).advance() is False


def test_blank_and_whitespace_values_are_not_keys(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "   ")
    assert discover("google") == ["k1"]


def test_no_credentials_configured_is_not_an_error(monkeypatch):
    """A clean clone with no .env must behave as it did before rotation existed.

    `current()` returning None keeps the offline paths (tests, --dry-run, metrics,
    report) working and leaves the authentication error to the SDK at call time.
    """
    assert discover("google") == []
    r = KeyRotator([])
    assert r.current() is None
    assert r.advance() is False
    assert r.label() == "no key configured"


# ------------------------------------------------------------------ rotation


def test_advance_walks_the_list_then_refuses(monkeypatch):
    r = KeyRotator(["k1", "k2"])
    assert (r.current(), r.label()) == ("k1", "key 1 of 2")
    assert r.advance() is True
    assert (r.current(), r.label()) == ("k2", "key 2 of 2")
    assert r.advance() is False, "must not cycle back onto an exhausted pool"
    assert r.current() == "k2", "a refused advance leaves the cursor put"
    assert r.n_rotations == 1


def test_repr_never_contains_key_material():
    """A traceback or debug print must not become a credential leak."""
    r = KeyRotator(["super-secret-value", "another-secret"])
    r.advance()
    text = repr(r)
    assert "super-secret-value" not in text
    assert "another-secret" not in text
    assert "n_keys=2" in text and "index=1" in text


def test_label_is_safe_to_log():
    r = KeyRotator(["super-secret-value"])
    assert "super-secret-value" not in r.label()


def test_rotator_is_cached_so_the_cursor_survives_across_episodes(monkeypatch):
    """A per-episode rotator would reset to key 1 and re-probe a drained pool."""
    monkeypatch.setenv("GOOGLE_API_KEY", "k1")
    monkeypatch.setenv("GOOGLE_API_KEY_2", "k2")
    first = get_rotator("google")
    first.advance()
    assert get_rotator("google") is first
    assert get_rotator("google").current() == "k2"
