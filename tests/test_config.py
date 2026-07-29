from arh.config import BUCKETS, FAULT_RATE, PLANS, PROVIDER_MODELS, Settings, get_settings


def test_buckets_and_plans():
    assert BUCKETS == [5, 10, 20, 40]
    assert FAULT_RATE == 0.15
    assert PLANS["smoke"].k_runs == 4
    assert PLANS["smoke"].temperatures == (0.7,)
    assert PLANS["smoke"].variants == (1,)
    assert PLANS["full"].k_runs == 8
    assert PLANS["full"].temperatures == (0.0, 0.7)


def test_settings_resolve_to_a_known_provider():
    s = get_settings()
    assert s.arh_provider in PROVIDER_MODELS
    agent, verifier = s.models()
    assert agent and verifier
    assert s.arh_config in ("smoke", "full")


def test_provider_defaults_apply_and_env_overrides_win():
    for provider, (agent, verifier) in PROVIDER_MODELS.items():
        assert Settings(arh_provider=provider, _env_file=None).models() == (agent, verifier)
    overridden = Settings(arh_provider="google", agent_model="custom-model", _env_file=None)
    assert overridden.models()[0] == "custom-model"


def test_agent_model_is_not_a_temperature_ignoring_model():
    # gemini-3.6-flash silently drops `temperature`, which would collapse T0 into T7
    # and erase the stochastic-vs-systematic split the study depends on.
    for provider in PROVIDER_MODELS:
        assert Settings(arh_provider=provider, _env_file=None).models()[0] != "gemini-3.6-flash"
