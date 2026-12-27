"""One turn of a tool-using analyst, and its last turn once its tool rounds are spent."""

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

logger = logging.getLogger(__name__)

WRAP_UP = (
    "You have used every tool round this report allows. Write your final report "
    "now from the tool results above, and say which data you could not retrieve."
)
# Follows a blank reply. A model at a fixed temperature may repeat itself when
# sent the same prompt, so the retry says what was wrong.
ASK_AGAIN = (
    "Your last reply was empty. Call the tools whose data you still need or, if "
    "you have it, write your final report now."
)
ASK_AGAIN_WITHOUT_TOOLS = (
    "Your last reply was empty. Write your final report now from the tool results above."
)
BLANK_RETRIES = 2
# Text this long beside a call to a tool that does not exist is the report; less
# is the model saying what it is about to look up.
REPORT_CHARS = 1000


def take_turn(prompt, llm, tools, messages):
    """The analyst's reply and its report, which stays empty while it calls tools.

    Told to wrap up, it answers without tools: a model offered tools may call one
    whatever it is told. Its earlier calls and their results reach it as text,
    since a provider may refuse a history holding tool calls when none are bound.

    A reply with neither text nor a tool call is no report: a reasoning model can
    stop inside its thinking. It is asked again, up to ``BLANK_RETRIES`` times.

    A report written beside calls to tools that do not exist, once there is data
    to report on, is kept and the calls are dropped: they would only fail, and
    the turn after them need not repeat the report.
    """
    if messages and isinstance(messages[-1], HumanMessage) and messages[-1].content == WRAP_UP:
        # The prompt lists the tools it offers; a model told of tools it cannot
        # call may still try, and some providers then answer with nothing.
        prompt = prompt.partial(tool_names="none; your tool rounds are spent")
        result = _ask(prompt | llm, _as_text(messages), ASK_AGAIN_WITHOUT_TOOLS, lambda r: not _blank(r))
        return result, result.content
    result = _ask(prompt | llm.bind_tools(tools), messages, ASK_AGAIN, lambda r: r.tool_calls or not _blank(r))
    if _reports_beside_unknown_tools(result, tools, messages):
        logger.warning("An analyst called tools that do not exist (%s) beside its report; keeping the report",
                       ", ".join(call["name"] for call in result.tool_calls))
        result = result.model_copy(update={"tool_calls": []})
    return result, "" if result.tool_calls else result.content


def _ask(chain, messages, ask_again, answered):
    """The chain's first reply that ``answered``, or its last blank one."""
    result = chain.invoke(messages)
    for attempt in range(1, BLANK_RETRIES + 1):
        if answered(result):
            return result
        logger.warning("An analyst's reply was empty; asking again (%d of %d)", attempt, BLANK_RETRIES)
        result = chain.invoke([*messages, HumanMessage(ask_again)])
    if not answered(result):
        logger.warning("An analyst's reply was empty %d times; it files no report", BLANK_RETRIES + 1)
    return result


def _reports_beside_unknown_tools(result, tools, messages) -> bool:
    offered = {tool.name for tool in tools}
    return (
        bool(result.tool_calls)
        and not any(call["name"] in offered for call in result.tool_calls)
        and any(isinstance(m, ToolMessage) and m.status != "error" for m in messages)
        and isinstance(result.content, str)
        and len(result.content.strip()) >= REPORT_CHARS
    )


def _blank(result) -> bool:
    content = result.content
    return not (content.strip() if isinstance(content, str) else content)


def _as_text(messages):
    """The history with its tool calls and tool results written out as plain messages."""
    written = []
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            said = message.content if isinstance(message.content, str) else ""
            calls = "; ".join(f"{c['name']}({json.dumps(c['args'], default=str)})" for c in message.tool_calls)
            written.append(AIMessage(content=f"{said}\n[Called {calls}]".strip()))
        elif isinstance(message, ToolMessage):
            written.append(HumanMessage(content=f"[{message.name or 'Tool'} returned]\n{message.content}"))
        else:
            written.append(message)
    return written
