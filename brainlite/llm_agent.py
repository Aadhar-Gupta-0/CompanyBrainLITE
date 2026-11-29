"""Optional: let Claude drive the research loop through tool calls.

This module is **switched off by default**. Company Brain Lite works fully
offline with :class:`brainlite.agent.ResearchAgent`; this agent is only used
when the user ticks "Use Claude" and an Anthropic API key is available
(environment variable ``ANTHROPIC_API_KEY`` or typed into the app).

Claude is given three tools that call *our own* search engine:

* ``search_documents(query, top_k)`` - hybrid BM25 + TF-IDF + LSA search;
* ``read_passage(passage_id)`` - the full text of one passage;
* ``list_documents()`` - the files in the collection.

Claude decides which searches to run, reads what it needs and writes an
answer that cites passage ids such as ``[P0042]``. The documents never leave
the computer except for the passages Claude asks to see.
"""

import json
import os
import re

from brainlite.agent import AgentResult, AgentStep
from brainlite.answer import Answer, Citation
from brainlite.config import DEFAULT_CLAUDE_MODEL


MAX_TOOL_ROUNDS = 6
CITATION_PATTERN = re.compile(r"\[(P\d{4})\]")
SYSTEM_PROMPT = """You answer questions using ONLY a private document \
collection, which you can reach through the tools. Search before answering; \
run several focused searches when the question has several parts, and read \
a passage in full when a snippet is cut off. Cite every fact with the \
passage id in square brackets, for example [P0012]. If the documents do not \
contain the answer, say so plainly instead of guessing. Answer in at most \
120 words of plain prose."""

TOOLS = [
    {"name": "search_documents",
     "description": "Hybrid keyword + semantic search over the user's "
                    "documents. Returns passage ids, file, page and text.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "properties": {
                          "query": {"type": "string"},
                          "top_k": {"type": "integer", "minimum": 1,
                                    "maximum": 10}},
                      "required": ["query", "top_k"]},
     "strict": True},
    {"name": "read_passage",
     "description": "Return the full text and source of one passage.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "properties": {"passage_id": {"type": "string"}},
                      "required": ["passage_id"]},
     "strict": True},
    {"name": "list_documents",
     "description": "List the files in the collection with passage counts.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "properties": {}, "required": []},
     "strict": True},
]


def claude_available(api_key=None):
    """Return True if the ``anthropic`` package and a key are present."""
    try:
        import anthropic  # noqa: F401  (only checking it is installed)
    except ImportError:
        return False
    return bool(api_key or os.environ.get("ANTHROPIC_API_KEY"))


class ClaudeResearchAgent:
    """A tool-using research agent powered by the Claude API."""

    def __init__(self, engine, api_key=None, model=DEFAULT_CLAUDE_MODEL):
        """Create the agent; raises ImportError if ``anthropic`` is missing.

        Args:
            engine: The :class:`~brainlite.search_engine.SearchEngine`.
            api_key: Optional key; otherwise ``ANTHROPIC_API_KEY`` is used.
            model: Claude model id.
        """
        import anthropic
        self.engine = engine
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key) if api_key \
            else anthropic.Anthropic()
        self.seen_passages = []

    # ----------------------------------------------------------------- tools
    def tool_search_documents(self, query, top_k=5):
        """Tool: run a hybrid search and return compact results."""
        results = self.engine.search(query, min(int(top_k), 10))
        self.seen_passages.extend(results["passage_id"])
        return [{"passage_id": row.passage_id, "file": row.file_name,
                 "page": int(row.page), "text": row.text}
                for row in results.itertuples()]

    def tool_read_passage(self, passage_id):
        """Tool: return one passage in full, or an error message."""
        passage = self.engine.passage_by_id(passage_id)
        if passage is None:
            return {"error": f"No passage with id {passage_id}."}
        self.seen_passages.append(passage_id)
        return {"passage_id": passage_id, "file": passage["file_name"],
                "page": int(passage["page"]), "text": passage["text"]}

    def tool_list_documents(self):
        """Tool: list files and how many passages each has."""
        counts = self.engine.passages["file_name"].value_counts()
        return [{"file": name, "passages": int(count)}
                for name, count in counts.sort_index().items()]

    def run_tool(self, name, arguments):
        """Dispatch one tool call and return ``(text, is_error)``."""
        handlers = {"search_documents": self.tool_search_documents,
                    "read_passage": self.tool_read_passage,
                    "list_documents": self.tool_list_documents}
        if name not in handlers:
            return f"Unknown tool {name}", True
        try:
            return json.dumps(handlers[name](**arguments)), False
        except (TypeError, ValueError) as error:
            return f"Invalid arguments: {error}", True

    # ------------------------------------------------------------------ loop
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
        steps = [AgentStep("plan", f"Asked {self.model} to research the "
                                   "question with the search tools.")]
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
        return self.build_result(question, response, steps)

    def build_result(self, question, response, steps):
        """Turn Claude's final message into an :class:`AgentResult`."""
        text = "".join(block.text for block in response.content
                       if block.type == "text").strip()
        if response.stop_reason == "refusal" or not text:
            text = "Claude did not return an answer for this question."
        cited_ids = list(dict.fromkeys(CITATION_PATTERN.findall(text)))
        citations, numbers = self.citations_for(cited_ids)
        for passage_id, number in numbers.items():
            text = text.replace(f"[{passage_id}]", f"[{number}]")
        steps.append(AgentStep("answer", f"Claude answered citing "
                                         f"{len(citations)} passage(s)."))
        evidence_ids = list(dict.fromkeys(cited_ids + self.seen_passages))
        evidence = self.engine.passages.set_index("passage_id") \
            .loc[[p for p in evidence_ids if self.engine.passage_by_id(p)
                  is not None]].reset_index()
        evidence.insert(0, "rank", range(1, len(evidence) + 1))
        confidence = "high" if citations else "none"
        return AgentResult(question, Answer(text, citations, confidence,
                                            "claude"), evidence, steps)

    def citations_for(self, passage_ids):
        """Build numbered citations for the passage ids Claude cited."""
        citations, numbers = [], {}
        for passage_id in passage_ids:
            passage = self.engine.passage_by_id(passage_id)
            if passage is None:
                continue
            numbers[passage_id] = len(citations) + 1
            citations.append(Citation(
                numbers[passage_id], passage_id, passage["file_name"],
                int(passage["page"]), passage["section"] or ""))
        return citations, numbers
