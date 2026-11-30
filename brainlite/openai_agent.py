"""Research agent for every API that speaks the "OpenAI chat" format.

Many providers, including the **free** ones, accept the same
``/chat/completions`` request with function (tool) calling:

* Google Gemini (free key from https://aistudio.google.com/apikey);
* Groq (free key from https://console.groq.com/keys);
* OpenRouter, OpenAI, or any compatible server.

So one small client covers all of them. It uses only the Python standard
library (``urllib``), which means no extra package has to be installed.
The tools and the answer building are shared with the Claude agent in
:mod:`brainlite.llm_tools`.
"""

import json
import time
import urllib.error
import urllib.request

from brainlite.agent import AgentStep
from brainlite.llm_tools import (MAX_TOOL_ROUNDS, SYSTEM_PROMPT, TOOL_SPECS,
                                 ToolResearchAgent)


TIMEOUT_SECONDS = 60
RETRY_STATUSES = (429, 500, 503)
RETRY_WAIT_SECONDS = (2, 5)


class LLMError(RuntimeError):
    """Raised when the API answers with an error (bad key, quota...)."""

    def __init__(self, message, status=None):
        """Store the message and the HTTP status code (if any)."""
        super().__init__(message)
        self.status = status


def function_tools():
    """Return the tool list in the OpenAI "function" format."""
    tools = []
    for spec in TOOL_SPECS:
        parameters = {key: value for key, value in spec["parameters"].items()
                      if key != "additionalProperties"}
        tools.append({"type": "function", "function": {
            "name": spec["name"], "description": spec["description"],
            "parameters": parameters}})
    return tools


def error_message(body):
    """Pull the human-readable message out of an API error body.

    >>> error_message('{"error": {"message": "Invalid API Key"}}')
    'Invalid API Key'
    >>> error_message('[{"error": {"message": "Bad key"}}]')
    'Bad key'
    >>> error_message('plain text')
    'plain text'
    """
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return body.strip()[:200]
    data = data[0] if isinstance(data, list) and data else data
    error = data.get("error", data) if isinstance(data, dict) else data
    message = error.get("message") if isinstance(error, dict) else None
    return str(message or body).strip()[:200]


def post_json(url, payload, api_key):
    """POST ``payload`` as JSON and return the decoded JSON reply.

    Raises:
        LLMError: With the provider's own error message.
    """
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}",
                 "User-Agent": "CompanyBrainLite/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as reply:
            return json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error_message(error.read().decode("utf-8", "replace"))
        raise LLMError(f"HTTP {error.code}: {detail}",
                       error.code) from error
    except urllib.error.URLError as error:
        raise LLMError(f"Network error: {error.reason}") from error


class ChatCompletionsAgent(ToolResearchAgent):
    """A tool-using research agent for OpenAI-compatible chat APIs."""

    def __init__(self, engine, api_key, base_url, model, label="AI model"):
        """Create the agent.

        Args:
            engine: The :class:`~brainlite.search_engine.SearchEngine`.
            api_key: The provider's API key.
            base_url: API root, e.g. ``https://api.groq.com/openai/v1``.
            model: Model id understood by that provider.
            label: Provider name shown in the app ("Gemini", "Groq"...).
        """
        self.engine = engine
        self.api_key = api_key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.label = label
        self.seen_passages = []

    def call_model(self, messages):
        """Send the conversation and return the first choice's message.

        Free tiers are rate limited, so a "too many requests" or a
        temporary server error is retried twice after a short wait.
        """
        payload = {"model": self.model, "messages": messages,
                   "tools": function_tools(), "temperature": 0.2}
        for wait in RETRY_WAIT_SECONDS + (None,):
            try:
                reply = post_json(self.url, payload, self.api_key)
                return reply["choices"][0]["message"]
            except LLMError as error:
                if wait is None or error.status not in RETRY_STATUSES:
                    raise
                time.sleep(wait)
        raise LLMError("No reply from the model.")

    def handle_tool_calls(self, message, steps):
        """Run the tool calls of one reply; return the tool messages."""
        replies = []
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"].get("arguments")
                                       or "{}")
            except json.JSONDecodeError:
                arguments = None
            text, _ = (self.run_tool(name, arguments)
                       if isinstance(arguments, dict) else
                       ("Invalid JSON arguments.", True))
            steps.append(AgentStep("tool", f"{name}({json.dumps(arguments)})"))
            replies.append({"role": "tool", "tool_call_id": call["id"],
                            "content": text})
        return replies

    def run(self, question, file_filter=None):
        """Let the model research ``question``; return an AgentResult.

        ``file_filter`` is accepted for interface compatibility with the
        offline agent; the model always searches the whole collection.
        """
        steps = [self.plan_step()]
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
        message = {}
        for _ in range(MAX_TOOL_ROUNDS):
            message = self.call_model(messages)
            messages.append(message)
            if not message.get("tool_calls"):
                break
            messages.extend(self.handle_tool_calls(message, steps))
        return self.build_result(question, message.get("content"), steps)
