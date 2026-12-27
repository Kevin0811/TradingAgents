"""Decisions asked of Ollama are held to their schema, not offered it as a tool."""

import json

import httpx
import pytest

from tradingagents.agents.schemas import (
    PortfolioDecision,
    ResearchPlan,
    SentimentReport,
    TraderProposal,
)
from tradingagents.agents.structured import bind_structured, invoke_structured
from tradingagents.llm_clients.openai_client import OpenAIClient

SELL = {"action": "Sell", "reasoning": "Below its averages.", "entry_price": None, "stop_loss": 345.5,
        "position_sizing": None}


def ask(schema, content, provider="ollama"):
    """What an agent gets for the server's reply ``content``, and the request body it sent."""
    sent = []

    def reply(request):
        sent.append(json.loads(request.content))
        message = {"role": "assistant", "content": content}
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}]})

    llm = OpenAIClient("qwen3.5:9b", provider=provider, base_url="http://localhost:1/v1",
                       http_client=httpx.Client(transport=httpx.MockTransport(reply))).get_llm()
    messages = [{"role": "user", "content": "Decide"}]
    return invoke_structured(bind_structured(llm, schema, "Agent"), messages, "Agent"), sent[0]


@pytest.mark.parametrize("schema", [ResearchPlan, TraderProposal, PortfolioDecision, SentimentReport])
def test_the_schema_constrains_the_answer_and_is_in_the_prompt(schema):
    _, body = ask(schema, "{}")
    assert body["response_format"]["type"] == "json_schema"
    enforced = body["response_format"]["json_schema"]["schema"]
    assert set(enforced["required"]) == set(schema.model_fields)
    assert "tools" not in body
    first, last = body["messages"]
    assert first["content"] == "Decide"
    shown = json.loads(last["content"].split("\n", 1)[1])
    for name, field in schema.model_fields.items():
        assert shown["properties"][name]["description"] == field.description


def test_the_answer_is_read_as_the_schema():
    proposal, _ = ask(TraderProposal, json.dumps(SELL))
    assert (proposal.action, proposal.entry_price, proposal.stop_loss) == ("Sell", None, 345.5)


def test_an_answer_that_is_not_the_schema_leaves_the_free_text_fallback():
    assert ask(TraderProposal, "**Action**: Sell")[0] is None


def test_other_local_servers_keep_the_tool():
    _, body = ask(TraderProposal, "", "openai_compatible")
    assert body["tools"] and "response_format" not in body
    assert len(body["messages"]) == 1
