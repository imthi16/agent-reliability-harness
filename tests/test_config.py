from arh.config import (
    BUCKETS,
    FAULT_RATE,
    PLANS,
    PROVIDER_MODELS,
    TEMPERATURE_IGNORING_MODELS,
    Settings,
    get_settings,
)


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
    """These models silently drop `temperature`, collapsing T0 into T7 and erasing
    the stochastic-vs-systematic split the study depends on.

    The list is a trap list, not trivia. Each entry was verified against the live
    API by sampling the same prompt at T=0.0 and T=1.8 and reading LangChain's
    warning ("uses fixed sampling defaults; the sampling parameter(s) temperature
    will be ignored"). `gemini-3.5-flash-lite` was added on 2026-07-29 after it
    came up as the obvious substitute when the agent model's daily quota was
    exhausted — it has its own free-tier pool, which makes it exactly the model
    someone reaches for under pressure, and it would have quietly invalidated
    both sampling conditions.
    """
    for name in TEMPERATURE_IGNORING_MODELS:
        for provider in PROVIDER_MODELS:
            assert Settings(arh_provider=provider, _env_file=None).models()[0] != name


def test_temperature_ignoring_models_are_documented():
    """The trap list must stay non-empty and must name the ones we verified."""
    assert {"gemini-3.6-flash", "gemini-3.5-flash-lite"} <= set(TEMPERATURE_IGNORING_MODELS)
