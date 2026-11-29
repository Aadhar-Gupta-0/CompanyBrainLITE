"""Ask page: a chat with the research agent, with sources and a trace."""

import os

import streamlit as st

from brainlite.config import DEFAULT_CLAUDE_MODEL
from brainlite.llm_agent import claude_available
from brainlite.ui import render_answer, require_brain, result_card


STEP_ICONS = {"plan": "\U0001F5FA️", "search": "\U0001F50E",
              "reflect": "\U0001F501", "merge": "\U0001F517",
              "answer": "✍️", "tool": "\U0001F6E0️",
              "fallback": "⚠️"}


def claude_settings():
    """Draw the optional Claude switch; return ``(use_claude, api_key)``."""
    with st.expander("Optional: let Claude write the answer"):
        st.caption(f"Off by default. When on, {DEFAULT_CLAUDE_MODEL} runs "
                   "the research loop with this app's search engine as its "
                   "tools. Only the passages it reads are sent to the API. "
                   "Without a key the offline agent is used.")
        use_claude = st.toggle("Use Claude", value=False)
        typed_key = st.text_input("Anthropic API key", type="password",
                                  help="Leave empty to use the "
                                       "ANTHROPIC_API_KEY environment "
                                       "variable.")
    api_key = typed_key or os.environ.get("ANTHROPIC_API_KEY")
    if use_claude and not claude_available(api_key):
        st.info("No API key found, so the offline agent will answer.")
    return use_claude, api_key or None


def show_trace(steps):
    """Show the agent's steps inside an expander."""
    with st.expander(f"How the agent worked ({len(steps)} steps)"):
        for step in steps:
            icon = STEP_ICONS.get(step.action, "•")
            st.markdown(f"{icon} **{step.action}** — {step.detail}")


def show_evidence(result):
    """Show the passages the agent based its answer on."""
    with st.expander(f"Evidence ({len(result.evidence)} passages)"):
        for _, row in result.evidence.iterrows():
            result_card(row, result.question, show_ranks=False)


def show_exchange(result):
    """Draw one question/answer pair of the chat history."""
    with st.chat_message("user"):
        st.markdown(result.question)
    with st.chat_message("assistant", avatar="\U0001F9E0"):
        render_answer(result.answer)
        show_trace(result.steps)
        show_evidence(result)


def main():
    """Render the chat page."""
    st.title("\U0001F916 Ask the research agent")
    st.caption("The agent splits your question, searches, checks whether "
               "the passages really cover it, searches again if needed and "
               "writes an answer quoting the documents.")
    brain = require_brain()
    use_claude, api_key = claude_settings()
    history = st.session_state.setdefault("chat_history", [])
    for result in history:
        show_exchange(result)
    question = st.chat_input("Ask about your documents...")
    if not history and "q" in st.query_params:  # deep link: /ask?q=...
        question = st.query_params["q"]
        del st.query_params["q"]
    if question:
        with st.spinner("Researching..."):
            result = brain.ask(question, use_claude, api_key)
        history.append(result)
        show_exchange(result)
    if history and st.button("Clear conversation"):
        history.clear()
        st.rerun()


main()
