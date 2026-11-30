"""Optional: let Claude drive the research loop through tool calls.

This module is **switched off by default** and only used when the user
turns on the AI model switch with an Anthropic key (``sk-ant-...``). The
tools and the answer building are shared with the other providers in
:mod:`brainlite.llm_tools`; this module only speaks Anthropic's Messages
API through the official ``anthropic`` package.
"""

import json

from brainlite.agent import AgentStep
from brainlite.config import DEFAULT_CLAUDE_MODEL
from brainlite.llm_tools import (MAX_TOOL_ROUNDS, SYSTEM_PROMPT, TOOL_SPECS,
                                 ToolResearchAgent)


TOOLS = [{"name": spec["name"], "description": spec["description"],
          "input_schema": spec["parameters"], "strict": True}
         for spec in TOOL_SPECS]


def claude_available(api_key=None):
    """Return True if the ``anthropic`` package is installed."""
    try:
        import anthropic  # noqa: F401  (only checking it is installed)
    except ImportError:
        return False
    return True


class ClaudeResearchAgent(ToolResearchAgent):
    """A tool-using research agent powered by the Claude API."""

    label = "Claude"

    def __init__(self, engine, api_key=None, model=None):
        """Create the agent; raises ImportError if ``anthropic`` is missing.

        Args:
            engine: The :class:`~brainlite.search_engine.SearchEngine`.
            api_key: Optional key; otherwise ``ANTHROPIC_API_KEY`` is used.
            model: Claude model id (defaults to the newest Opus model).
        """
        import anthropic
        self.engine = engine
        self.model = model or DEFAULT_CLAUDE_MODEL
        self.client = anthropic.Anthropic(api_key=api_key) if api_key \
            else anthropic.Anthropic()
        self.seen_passages = []

    def call_model(self, messages):
        """Send the conversation to Claude and return the response.

        Server-side refusal fallbacks are enabled, so if the main model
        declines, the API retries on a fallback model in the same call.
        """
        return self.client.beta.messages.create(
            model=self.model, max_tokens=16000, system=SYSTEM_PROMPT,
            tools=TOOLS, messages=messages,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")

    def handle_tool_calls(self, response, steps):
        """Run every tool call in a response; return the tool results."""
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            text, is_error = self.run_tool(block.name, block.input or {})
            steps.append(AgentStep("tool", f"{block.name}"
                                   f"({json.dumps(block.input)})"))
            tool_results.append({"type": "tool_result",
                                 "tool_use_id": block.id,
                                 "content": text, "is_error": is_error})
        return tool_results

    def run(self, question, file_filter=None):
        """Let Claude research ``question``; return an AgentResult.

        ``file_filter`` is accepted for interface compatibility with the
        offline agent but Claude always searches the whole collection.
        """
        steps = [self.plan_step()]
        messages = [{"role": "user", "content": question}]
        response = None
        for _ in range(MAX_TOOL_ROUNDS):
            response = self.call_model(messages)
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason != "tool_use":
                break
            messages.append({"role": "user",
                             "content": self.handle_tool_calls(response,
                                                               steps)})
        text = "".join(block.text for block in response.content
                       if block.type == "text")
        if response.stop_reason == "refusal":
            text = ""
        return self.build_result(question, text, steps)
