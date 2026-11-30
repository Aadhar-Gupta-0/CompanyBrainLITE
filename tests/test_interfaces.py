"""Tests for the CLI, analytics, knowledge graph and the Claude agent loop.

The Claude agent is tested with a fake client, so no network connection or
API key is needed and no money is spent.
"""

from types import SimpleNamespace

from brainlite import analytics, knowledge_graph
from brainlite.cli import main as cli_main
from brainlite.llm_agent import ClaudeResearchAgent

from conftest import SAMPLE_DOCS, SAMPLE_QUESTIONS


def test_cli_search_prints_sources(capsys, tmp_path):
    """``search`` prints ranked sources and can save a CSV."""
    csv_path = tmp_path / "out.csv"
    code = cli_main(["--no-cache", "search", str(SAMPLE_DOCS),
                     "expense receipts", "-k", "2", "--csv", str(csv_path)])
    output = capsys.readouterr().out
    assert code == 0
    assert "employee_handbook.pdf  p. 3" in output
    assert csv_path.exists()


def test_cli_ask_and_eval_run(capsys):
    """``ask`` prints an answer; ``eval`` prints the summary."""
    assert cli_main(["ask", str(SAMPLE_DOCS), "What is the NPS?"]) == 0
    assert cli_main(["eval", str(SAMPLE_DOCS), str(SAMPLE_QUESTIONS)]) == 0
    output = capsys.readouterr().out
    assert "Sources:" in output and "recall@3" in output


def test_cli_reports_missing_folder(capsys):
    """A wrong folder gives a clear error and exit code 2."""
    assert cli_main(["stats", "this/folder/does/not/exist"]) == 2
    assert "Folder not found" in capsys.readouterr().out


def test_analytics_tables_and_figures(sample_brain):
    """Statistics are consistent and every chart can be drawn."""
    passages = sample_brain.passages
    numbers = analytics.overview_numbers(passages, sample_brain.report)
    assert numbers["files indexed"] == 11
    assert analytics.files_by_type(passages)["files"].sum() == 11
    assert len(analytics.top_terms(passages, 5)) == 5
    for plot in (analytics.plot_files_by_type, analytics.plot_top_terms,
                 analytics.plot_passage_lengths,
                 analytics.plot_words_per_file,
                 analytics.plot_term_heatmap):
        assert plot(passages) is not None


def test_entities_and_graph(sample_brain):
    """People are found as whole names and linked to each other."""
    entities = set(knowledge_graph.entity_table(sample_brain.passages)
                   ["entity"])
    assert {"Jonas Weber", "Tomas Ruiz", "Maya Chen"} <= entities
    assert "Ruiz" not in entities
    graph = knowledge_graph.build_graph(sample_brain.passages, 20, 1)
    assert graph.has_edge("Jonas Weber", "Priya Nair")
    payload = knowledge_graph.graph_payload(sample_brain.passages, 20, 1)
    kinds = {node["name"]: node["kind"] for node in payload["nodes"]}
    assert kinds["Maya Chen"] == "person"
    assert kinds["employee_handbook.pdf"] == "document"
    assert {link["type"] for link in payload["links"]} == {"mention",
                                                           "related"}


class FakeMessages:
    """Stand-in for ``client.beta.messages`` that replays fixed replies."""

    def __init__(self, replies):
        """Store the replies to return, one per call."""
        self.replies = list(replies)
        self.calls = []

    def create(self, **request):
        """Record the request and return the next scripted reply."""
        self.calls.append(request)
        return self.replies.pop(0)


def fake_block(**fields):
    """Build an object that looks like an SDK content block."""
    return SimpleNamespace(**fields)


def test_claude_agent_loop_runs_tools_and_cites(sample_brain):
    """Tool call -> our search runs -> final answer citations are mapped."""
    passage_id = sample_brain.search("vacation days").iloc[0]["passage_id"]
    replies = [
        SimpleNamespace(stop_reason="tool_use", content=[fake_block(
            type="tool_use", id="t1", name="search_documents",
            input={"query": "vacation days", "top_k": 3})]),
        SimpleNamespace(stop_reason="end_turn", content=[fake_block(
            type="text", text=f"You get 26 days [{passage_id}].")]),
    ]
    agent = ClaudeResearchAgent.__new__(ClaudeResearchAgent)
    agent.engine, agent.model, agent.seen_passages = \
        sample_brain.engine, "test-model", []
    agent.client = SimpleNamespace(beta=SimpleNamespace(
        messages=FakeMessages(replies)))
    result = agent.run("How many vacation days?")
    assert result.answer.text == "You get 26 days [1]."
    assert result.answer.citations[0].file_name == "employee_handbook.pdf"
    conversation = agent.client.beta.messages.calls[-1]["messages"]
    tool_result = conversation[2]  # user, assistant, tool results, ...
    assert tool_result["content"][0]["tool_use_id"] == "t1"
    assert any(step.action == "tool" for step in result.steps)
