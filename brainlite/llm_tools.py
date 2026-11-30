"""The parts shared by every AI-model research agent.

Company Brain Lite can optionally let a large language model (LLM) drive
the research loop. Whatever the provider (Google Gemini, Groq, Anthropic
Claude, OpenAI...), the model gets the same three tools, which all call
*our own* search engine:

* ``search_documents(query, top_k)`` - hybrid BM25 + TF-IDF + LSA search;
* ``read_passage(passage_id)`` - the full text of one passage;
* ``list_documents()`` - the files in the collection.

The model decides which searches to run, reads what it needs and writes an
answer that cites passage ids such as ``[P0042]``. This module holds the
tool code and turns the model's final text into an
:class:`~brainlite.agent.AgentResult`, so each provider module only has to
implement the conversation with its own API.
"""

import json
import re

from brainlite.agent import AgentResult, AgentStep
from brainlite.answer import Answer, Citation


MAX_TOOL_ROUNDS = 6
CITATION_PATTERN = re.compile(r"\[(P\d{4})\]")
SYSTEM_PROMPT = """You answer questions using ONLY a private document \
collection, which you can reach through the tools. Search before answering; \
run several focused searches when the question has several parts, and read \
a passage in full when a snippet is cut off. Cite every fact with the \
passage id in square brackets, for example [P0012]. If the documents do not \
contain the answer, say so plainly instead of guessing. Answer in at most \
120 words of plain prose."""

TOOL_SPECS = [
    {"name": "search_documents",
     "description": "Hybrid keyword + semantic search over the user's "
                    "documents. Returns passage ids, file, page and text.",
     "parameters": {"type": "object", "additionalProperties": False,
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "minimum": 1,
                                  "maximum": 10}},
                    "required": ["query", "top_k"]}},
    {"name": "read_passage",
     "description": "Return the full text and source of one passage.",
     "parameters": {"type": "object", "additionalProperties": False,
                    "properties": {"passage_id": {"type": "string"}},
                    "required": ["passage_id"]}},
    {"name": "list_documents",
     "description": "List the files in the collection with passage counts.",
     "parameters": {"type": "object", "additionalProperties": False,
                    "properties": {}, "required": []}},
]


class ToolResearchAgent:
    """Base class: the tools and the answer building, no API calls.

    Sub-classes set ``self.engine``, ``self.model`` and
    ``self.seen_passages`` and implement ``run(question)``.
    """

    label = "AI model"

    # ----------------------------------------------------------------- tools
    def tool_search_documents(self, query, top_k=5):
        """Tool: run a hybrid search and return compact results."""
        results = self.engine.search(query, max(1, min(int(top_k), 10)))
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
            return json.dumps(handlers[name](**(arguments or {}))), False
        except (TypeError, ValueError) as error:
            return f"Invalid arguments: {error}", True

    # ---------------------------------------------------------------- answer
    def plan_step(self):
        """Return the first trace step, naming the model used."""
        return AgentStep("plan", f"Asked {self.model} ({self.label}) to "
                                 "research the question with the search "
                                 "tools.")

    def build_result(self, question, text, steps):
        """Turn the model's final text into an :class:`AgentResult`."""
        text = (text or "").strip() or \
            f"{self.label} did not return an answer for this question."
        cited_ids = list(dict.fromkeys(CITATION_PATTERN.findall(text)))
        citations, numbers = self.citations_for(cited_ids)
        for passage_id, number in numbers.items():
            text = text.replace(f"[{passage_id}]", f"[{number}]")
        steps.append(AgentStep("answer", f"{self.label} answered citing "
                                         f"{len(citations)} passage(s)."))
        confidence = "high" if citations else "none"
        answer = Answer(text, citations, confidence, self.label)
        return AgentResult(question, answer,
                           self.evidence_table(cited_ids), steps)

    def evidence_table(self, cited_ids):
        """Return the cited and the read passages as a ranked table."""
        known = [p for p in dict.fromkeys(cited_ids + self.seen_passages)
                 if self.engine.passage_by_id(p) is not None]
        evidence = self.engine.passages.set_index("passage_id") \
            .loc[known].reset_index()
        evidence.insert(0, "rank", range(1, len(evidence) + 1))
        return evidence

    def citations_for(self, passage_ids):
        """Build numbered citations for the passage ids the model cited."""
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
