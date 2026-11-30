"""Ask page: a chat with the research agent, with sources and a trace."""

import html

import streamlit as st

from brainlite.providers import GET_FREE_KEY_URL, resolve_provider
from brainlite.ui import (page_header, render_answer, require_brain,
                          result_card)

ASK_EXAMPLES = ["Who owns payments and when is the launch?",
                "Why was the API down in October?",
                "How long do I have to submit expenses?"]


def describe_key(api_key):
    """Tell the user which provider their key (or environment) maps to."""
    provider, found_key = resolve_provider(api_key)
    if found_key is None:
        st.caption("No key yet: the offline agent will answer.")
    elif provider is None:
        st.warning("This key is not recognised. Gemini keys start with "
                   "`AIza`, Groq keys with `gsk_`, Claude keys with "
                   "`sk-ant-`.")
    else:
        cost = "free tier" if provider.free else "paid"
        source = "typed key" if api_key else "environment variable"
        st.caption(f"Detected **{provider.label}** ({cost}, {source}) · "
                   f"default model `{provider.default_model}`")


def ai_settings():
    """Draw the optional AI switch; return ``(use_ai, api_key, model)``."""
    state = "on" if st.session_state.get("use_ai") else "off"
    with st.expander(f"AI model  ·  {state}"):
        st.caption(
            f"Optional. Paste a **free** Google Gemini key "
            f"([get one]({GET_FREE_KEY_URL})) or a Groq, OpenRouter, Claude "
            "or OpenAI key; the provider is recognised from the key. The "
            "model researches with this app's search engine as its tools, "
            "and only the passages it reads are sent to the provider.")
        use_ai = st.toggle("Use an AI model", key="use_ai")
        left, right = st.columns([3, 2])
        api_key = left.text_input("API key", type="password", key="api_key",
                                  help="Leave empty to use GEMINI_API_KEY, "
                                       "GROQ_API_KEY, ANTHROPIC_API_KEY... "
                                       "from the environment.")
        model = right.text_input("Model (optional)", key="ai_model",
                                 placeholder="provider default")
        describe_key(api_key)
    return use_ai, api_key.strip() or None, model.strip() or None


def show_trace(steps):
    """Show the agent's steps as a quiet timeline inside an expander."""
    with st.expander(f"How the agent worked  ·  {len(steps)} steps"):
        items = "".join(f"<li><span>{html.escape(step.action)}</span>"
                        f"<div>{html.escape(step.detail)}</div></li>"
                        for step in steps)
        st.html(f"<ul class='cb-trace'>{items}</ul>")


def show_evidence(result):
    """Show the passages the agent based its answer on."""
    with st.expander(f"Evidence  ·  {len(result.evidence)} passages"):
        for _, row in result.evidence.iterrows():
            result_card(row, result.question, show_ranks=False)


def show_exchange(result):
    """Draw one question/answer pair of the chat history."""
    st.html(f"<div class='cb-q'>{html.escape(result.question)}</div>")
    if result.steps and result.steps[0].action == "fallback":
        st.caption(result.steps[0].detail)
    render_answer(result.answer)
    show_trace(result.steps)
    show_evidence(result)


def pick_question(history, slot):
    """Return the question typed, linked (``?q=``) or picked as example.

    The example chips are drawn in ``slot`` so they can be removed as soon
    as the first question is asked.
    """
    question = st.chat_input("Ask about your documents...")
    if history:
        return question
    if "q" in st.query_params:  # deep link: /ask?q=...
        question = st.query_params["q"]
        del st.query_params["q"]
    picked = slot.pills("Try", ASK_EXAMPLES, key="ask_example")
    return question or picked


def main():
    """Render the chat page."""
    page_header("Research agent", "Ask, and get a <em>cited</em> answer.",
                "The agent splits your question, searches, checks whether "
                "the passages really cover it, searches again if needed and "
                "answers with quotes from your documents.")
    brain = require_brain()
    use_ai, api_key, model = ai_settings()
    history = st.session_state.setdefault("chat_history", [])
    for result in history:
        show_exchange(result)
    slot = st.empty()
    question = pick_question(history, slot)
    if question:
        slot.empty()
        with st.spinner("Researching..."):
            result = brain.ask(question, use_ai, api_key, model=model)
        history.append(result)
        show_exchange(result)
    if history and st.button("Clear conversation", type="tertiary"):
        history.clear()
        st.session_state.pop("ask_example", None)
        st.rerun()


main()
