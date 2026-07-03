from arh.config import BUCKETS, FAULT_RATE, PLANS, get_settings


def test_buckets_and_plans():
    assert BUCKETS == [5, 10, 20, 40]
    assert FAULT_RATE == 0.15
    assert PLANS["smoke"].k_runs == 4
    assert PLANS["smoke"].temperatures == (0.7,)
    assert PLANS["smoke"].variants == (1,)
    assert PLANS["full"].k_runs == 8
    assert PLANS["full"].temperatures == (0.0, 0.7)


def test_model_defaults_read_from_env_layer():
    s = get_settings()
    assert s.agent_model.startswith("claude-")
    assert s.verifier_model.startswith("claude-")
    assert s.arh_config in ("smoke", "full")
