"""An analyst's reply that holds nothing is asked for again, not filed as its report."""

import logging

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from tradingagents.agents.analysts.turn import BLANK_RETRIES, WRAP_UP, take_turn
from tradingagents.graph.analyst_execution import build_analyst_execution_plan
from tradingagents.graph.setup import _analyst_graph

CALL = {"name": "prices", "args": {"ticker": "NVDA"}, "id": "1"}
PROMPT = ChatPromptTemplate.from_messages(
    [("system", "Tools: {tool_names}"), MessagesPlaceholder("messages")]
).partial(tool_names="prices")
ASKED = [HumanMessage("NVDA")]
WITH_DATA = [*ASKED, AIMessage("", tool_calls=[CALL]), ToolMessage("close 100", name="prices", tool_call_id="1")]


@tool
def prices(ticker: str) -> str:
    """Prices of a ticker."""
    return "close 100"


class Model(GenericFakeChatModel):
    """Answers from a script and records each prompt and whether tools were offered."""

    seen: list = []
    offered: bool = False

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"offered": True})

    def _generate(self, messages, *args, **kwargs):
        self.seen.append((messages, self.offered))
        return super()._generate(messages, *args, **kwargs)


def model(*replies):
    return Model(messages=iter([r if isinstance(r, AIMessage) else AIMessage(r) for r in replies]), seen=[])


@pytest.mark.parametrize("blank", ["", " \n\n"])
def test_a_blank_reply_is_asked_for_again(blank):
    llm = model(blank, "The report")
    result, report = take_turn(PROMPT, llm, (prices,), WITH_DATA)
    assert report == result.content == "The report"
    (first, _), (second, offered) = llm.seen
    assert offered, "the analyst may still need a tool"
    assert second[:-1] == first
    assert "empty" in second[-1].content


def test_an_analyst_asked_again_may_call_a_tool():
    result, report = take_turn(PROMPT, model("", AIMessage("", tool_calls=[CALL])), (prices,), ASKED)
    assert result.tool_calls and report == ""


@pytest.mark.parametrize("reply", ["The report", AIMessage("", tool_calls=[CALL])])
def test_a_reply_that_holds_something_is_not_asked_for_again(reply):
    llm = model(reply, "never asked")
    take_turn(PROMPT, llm, (prices,), WITH_DATA)
    assert len(llm.seen) == 1


def test_a_blank_last_turn_is_asked_for_again_without_tools():
    llm = model("", "The report")
    _, report = take_turn(PROMPT, llm, (prices,), [*WITH_DATA, HumanMessage(WRAP_UP)])
    assert report == "The report"
    assert [offered for _, offered in llm.seen] == [False, False]
    assert not any(isinstance(m, ToolMessage) for m in llm.seen[1][0])


def test_a_model_that_stays_blank_ends_with_a_warning(caplog):
    llm = model(*[""] * 10)
    with caplog.at_level(logging.WARNING):
        _, report = take_turn(PROMPT, llm, (prices,), WITH_DATA)
    assert report == ""
    assert len(llm.seen) == 1 + BLANK_RETRIES
    assert "no report" in caplog.records[-1].getMessage()


def test_the_analyst_graph_files_the_report_that_follows_a_blank_reply():
    llm = model(AIMessage("", tool_calls=[CALL]), "", "The report")
    spec = build_analyst_execution_plan(["market"]).specs[0]

    class Spec:
        key, report_key, agent_node, tools = spec.key, spec.report_key, spec.agent_node, (prices,)

    def agent(state):
        result, report = take_turn(PROMPT, llm, (prices,), state["messages"])
        return {"messages": [result], "market_report": report}

    assert _analyst_graph(Spec, agent, 3).invoke({"messages": ASKED}) == {"market_report": "The report"}
