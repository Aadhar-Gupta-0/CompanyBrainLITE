"""Choose an AI provider from an API key, so (almost) any key works.

The app and the command line accept one API key. Its first characters tell
which company issued it, so the user does not have to pick a provider:

==============  =================  ==========================================
Key starts      Provider           Cost
==============  =================  ==========================================
``AIza``        Google Gemini      free tier (aistudio.google.com/apikey)
``gsk_``        Groq               free tier (console.groq.com/keys)
``sk-or-``      OpenRouter         free models available
``sk-ant-``     Anthropic Claude   paid
``sk-``         OpenAI             paid
==============  =================  ==========================================

Keys can also come from environment variables (``GEMINI_API_KEY``,
``GROQ_API_KEY``...), and the model can be overridden with ``model=``.
"""

import os
from dataclasses import dataclass

from brainlite.config import DEFAULT_CLAUDE_MODEL


@dataclass(frozen=True)
class Provider:
    """How to reach one AI provider."""

    key: str
    label: str
    prefix: str
    env_vars: tuple
    base_url: str
    default_model: str
    free: bool


PROVIDERS = {
    "gemini": Provider("gemini", "Gemini", "AIza",
                       ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                       "https://generativelanguage.googleapis.com/v1beta/"
                       "openai", "gemini-flash-latest", True),
    "groq": Provider("groq", "Groq", "gsk_", ("GROQ_API_KEY",),
                     "https://api.groq.com/openai/v1",
                     "llama-3.3-70b-versatile", True),
    "openrouter": Provider("openrouter", "OpenRouter", "sk-or-",
                           ("OPENROUTER_API_KEY",),
                           "https://openrouter.ai/api/v1",
                           "openrouter/free", True),
    "claude": Provider("claude", "Claude", "sk-ant-",
                       ("ANTHROPIC_API_KEY",), "", DEFAULT_CLAUDE_MODEL,
                       False),
    "openai": Provider("openai", "OpenAI", "sk-", ("OPENAI_API_KEY",),
                       "https://api.openai.com/v1", "gpt-4.1-mini", False),
}
GET_FREE_KEY_URL = "https://aistudio.google.com/apikey"


def detect_provider(api_key):
    """Return the :class:`Provider` that issued ``api_key``, or None.

    >>> detect_provider("AIzaSyExample").label
    'Gemini'
    >>> detect_provider("sk-ant-api03-x").label
    'Claude'
    >>> detect_provider("hello") is None
    True
    """
    key = (api_key or "").strip()
    for provider in PROVIDERS.values():  # longer prefixes come first
        if key.startswith(provider.prefix):
            return provider
    return None


def key_from_environment():
    """Return the first API key found in the environment, or None."""
    for provider in PROVIDERS.values():
        for name in provider.env_vars:
            if os.environ.get(name, "").strip():
                return os.environ[name].strip()
    return None


def resolve_provider(api_key=None, provider_key=None):
    """Return ``(provider, api_key)`` or ``(None, None)`` if there is none.

    The key typed by the user wins over the environment. ``provider_key``
    ("gemini", "groq"...) forces a provider when the key format is unusual.
    """
    api_key = (api_key or "").strip() or key_from_environment()
    if not api_key:
        return None, None
    provider = PROVIDERS.get(provider_key) or detect_provider(api_key)
    return provider, api_key


def make_llm_agent(engine, api_key=None, provider_key=None, model=None):
    """Build the right research agent for a key, or return None.

    Raises:
        ValueError: If the key's provider cannot be recognised.
        ImportError: For Claude when ``anthropic`` is not installed.
    """
    provider, api_key = resolve_provider(api_key, provider_key)
    if api_key is None:
        return None
    if provider is None:
        raise ValueError("Unrecognised API key. Use a Gemini (AIza...), "
                         "Groq (gsk_...), OpenRouter, Claude or OpenAI key.")
    model = (model or "").strip() or provider.default_model
    if provider.key == "claude":
        from brainlite.llm_agent import ClaudeResearchAgent
        return ClaudeResearchAgent(engine, api_key, model)
    from brainlite.openai_agent import ChatCompletionsAgent
    return ChatCompletionsAgent(engine, api_key, provider.base_url, model,
                                provider.label)
