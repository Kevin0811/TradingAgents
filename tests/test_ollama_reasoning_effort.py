"""``ollama_reasoning_effort`` reaches Ollama's models, whatever they are named, and no others."""

import pytest
from langchain_core.messages import HumanMessage

from tradingagents.api.core.exceptions import InvalidRequestError
from tradingagents.api.domain.services.config_overrides import check_run_config, resolve_overrides
from tradingagents.api.schemas.request import AnalyzeRequest
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients.factory import create_tier_client

OLLAMA = {**DEFAULT_CONFIG, "llm_provider": "ollama", "quick_think_llm": "qwen3.5:9b", "deep_think_llm": "qwen3.5:9b"}


def sent(config, tier="quick"):
    """The body of one request the tier's model would send."""
    return create_tier_client(config, tier).get_llm()._get_request_payload([HumanMessage("hi")])


@pytest.mark.parametrize("tier", ["quick", "deep"])
def test_none_is_sent_to_ollama(tier):
    assert sent({**OLLAMA, "ollama_reasoning_effort": "none"}, tier)["reasoning_effort"] == "none"


def test_unset_leaves_the_model_to_its_default():
    assert "reasoning_effort" not in sent(OLLAMA)


def test_openai_does_not_receive_it(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = create_tier_client({**DEFAULT_CONFIG, "llm_provider": "openai", "ollama_reasoning_effort": "none"}, "quick")
    assert client.get_llm().reasoning_effort is None


def test_a_request_can_set_it():
    request = AnalyzeRequest(ticker="AAPL", trade_date="2026-06-01", ollama_reasoning_effort="none")
    assert resolve_overrides(request) == {"ollama_reasoning_effort": "none"}


def test_a_value_ollama_does_not_know_is_refused_before_the_run():
    with pytest.raises(InvalidRequestError, match="Invalid LLM configuration"):
        check_run_config({**OLLAMA, "ollama_reasoning_effort": "off"}, {})
