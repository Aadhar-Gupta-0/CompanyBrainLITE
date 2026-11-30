"""Tests for provider detection and the OpenAI-compatible agent loop.

No network is used: the HTTP call is replaced by a fake that replays
recorded-style replies, so the tests are free, fast and deterministic.
"""

import json

import pytest

from brainlite import openai_agent, providers
from brainlite.openai_agent import ChatCompletionsAgent


@pytest.fixture
def no_env_keys(monkeypatch):
    """Remove every provider key from the environment for one test."""
    for provider in providers.PROVIDERS.values():
        for name in provider.env_vars:
            monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("key, label", [
    ("AIzaSyAbc", "Gemini"), ("gsk_abc", "Groq"),
    ("sk-or-v1-abc", "OpenRouter"), ("sk-ant-api03-abc", "Claude"),
    ("sk-proj-abc", "OpenAI")])
def test_detect_provider_by_prefix(key, label):
    """Each key format maps to the right provider."""
    assert providers.detect_provider(key).label == label


def test_environment_key_is_used(no_env_keys, monkeypatch):
    """A key in GEMINI_API_KEY is found when none is typed."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFromEnv")
    provider, key = providers.resolve_provider(None)
    assert (provider.key, key) == ("gemini", "AIzaFromEnv")


def test_no_key_means_no_agent(no_env_keys, sample_brain):
    """Without any key the factory returns None (offline mode)."""
    assert providers.make_llm_agent(sample_brain.engine) is None


def test_gemini_agent_uses_free_endpoint(no_env_keys, sample_brain):
    """A Gemini key builds a chat agent on Google's endpoint."""
    agent = providers.make_llm_agent(sample_brain.engine, "AIzaTest")
    assert isinstance(agent, ChatCompletionsAgent)
    assert agent.url.startswith("https://generativelanguage.googleapis.com")
    assert agent.model == "gemini-flash-latest"


def test_chat_agent_loop_runs_tools_and_cites(sample_brain, monkeypatch):
    """Tool call -> our search runs -> final answer citations are mapped."""
    passage_id = sample_brain.search("vacation days").iloc[0]["passage_id"]
    replies = iter([
        {"choices": [{"message": {"role": "assistant", "content": None,
                                  "tool_calls": [{
                                      "id": "c1", "type": "function",
                                      "function": {
                                          "name": "search_documents",
                                          "arguments": json.dumps({
                                              "query": "vacation days",
                                              "top_k": 3})}}]}}]},
        {"choices": [{"message": {"role": "assistant", "content":
                                  f"You get 26 days [{passage_id}]."}}]},
    ])
    sent = []
    monkeypatch.setattr(openai_agent, "post_json",
                        lambda url, payload, key: sent.append(payload)
                        or next(replies))
    agent = ChatCompletionsAgent(sample_brain.engine, "key", "https://x",
                                 "test-model", "Gemini")
    result = agent.run("How many vacation days?")
    assert result.answer.text == "You get 26 days [1]."
    assert result.answer.method == "Gemini"
    assert result.answer.citations[0].file_name == "employee_handbook.pdf"
    tool_message = sent[-1]["messages"][3]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "c1"


def test_rate_limit_is_retried(sample_brain, monkeypatch):
    """A 429 reply is retried before giving up."""
    calls = []

    def flaky(url, payload, key):
        """Fail once with HTTP 429, then answer."""
        calls.append(1)
        if len(calls) == 1:
            raise openai_agent.LLMError("HTTP 429: slow down", 429)
        return {"choices": [{"message": {"content": "No answer found."}}]}

    monkeypatch.setattr(openai_agent, "post_json", flaky)
    monkeypatch.setattr(openai_agent.time, "sleep", lambda seconds: None)
    agent = ChatCompletionsAgent(sample_brain.engine, "key", "https://x",
                                 "m", "Groq")
    assert agent.run("anything").answer.text == "No answer found."
    assert len(calls) == 2


def test_bad_key_falls_back_to_offline_agent(sample_brain):
    """An unrecognised key never breaks the app: the offline agent answers."""
    result = sample_brain.ask("How many vacation days?", True, "not-a-key")
    assert result.steps[0].action == "fallback"
    assert result.answer.method == "extractive"
    assert result.answer.citations
