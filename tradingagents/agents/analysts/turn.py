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


def take_turn(prompt, llm, tools, messages):
    """The analyst's reply and its report, which stays empty while it calls tools.

    Told to wrap up, it answers without tools: a model offered tools may call one
    whatever it is told. Its earlier calls and their results reach it as text,
    since a provider may refuse a history holding tool calls when none are bound.

    A reply with neither text nor a tool call is no report: a reasoning model can
    stop inside its thinking. It is asked again, up to ``BLANK_RETRIES`` times.
    """
    if messages and isinstance(messages[-1], HumanMessage) and messages[-1].content == WRAP_UP:
        # The prompt lists the tools it offers; a model told of tools it cannot
        # call may still try, and some providers then answer with nothing.
        prompt = prompt.partial(tool_names="none; your tool rounds are spent")
        result = _ask(prompt | llm, _as_text(messages), ASK_AGAIN_WITHOUT_TOOLS, lambda r: not _blank(r))
        return result, result.content
    result = _ask(prompt | llm.bind_tools(tools), messages, ASK_AGAIN, lambda r: r.tool_calls or not _blank(r))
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
