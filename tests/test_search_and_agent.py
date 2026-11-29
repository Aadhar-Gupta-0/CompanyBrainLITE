"""End-to-end tests on the sample collection: search, agent, evaluation."""

import pytest

from brainlite.agent import plan_sub_queries, resolve_references
from brainlite.answer import expected_answer_pattern, is_heading
from brainlite.evaluation import load_questions, summarise

from conftest import SAMPLE_QUESTIONS


def test_search_finds_the_leave_policy(sample_brain):
    """The handbook page about leave is the top result."""
    results = sample_brain.search("How many vacation days do I get?")
    top = results.iloc[0]
    assert (top["file_name"], top["page"]) == ("employee_handbook.pdf", 2)
    assert list(results["rank"]) == list(range(1, len(results) + 1))


def test_search_respects_file_filter(sample_brain):
    """Only the selected file appears in the results."""
    results = sample_brain.search("launch", 10,
                                  file_filter=["notes/glossary.md"])
    assert set(results["file_name"]) <= {"notes/glossary.md"}


def test_search_with_no_known_words_returns_nothing(sample_brain):
    """A question with only stopwords or unknown words finds nothing."""
    assert sample_brain.search("the and of").empty
    assert sample_brain.search("xylophone zebra").empty


def test_recall_target_from_the_proposal_is_met(sample_brain):
    """Proposal goal: the right passage is in the top 3 for >= 75%."""
    per_question, summary = sample_brain.evaluate(SAMPLE_QUESTIONS)
    assert summary["recall@3"] >= 0.75
    assert summary["mrr"] > 0.5
    assert len(per_question) == len(load_questions(SAMPLE_QUESTIONS))


def test_summarise_computes_recall_and_mrr():
    """Ranks 1, 3 and not found give MRR (1 + 1/3 + 0) / 3."""
    import pandas as pd
    summary = summarise(pd.DataFrame({"found_rank": [1, 3, None]}))
    assert summary["recall@1"] == pytest.approx(1 / 3)
    assert summary["recall@3"] == pytest.approx(2 / 3)
    assert summary["mrr"] == pytest.approx((1 + 1 / 3) / 3)


@pytest.mark.parametrize("question, expected", [
    ("What is the leave policy?", ["What is the leave policy"]),
    ("Who owns payments and when is the launch?",
     ["Who owns payments and when is the launch", "Who owns payments",
      "when is the launch"]),
    ("Compare BM25 and TF-IDF", ["Compare BM25 and TF-IDF", "BM25",
                                 "TF-IDF"]),
    ("cats and dogs", ["cats and dogs"]),
])
def test_planner_splits_only_real_sub_questions(question, expected):
    """The planner splits multi-part questions and leaves others alone."""
    assert plan_sub_queries(question) == expected


def test_vague_sub_question_inherits_topic():
    """ "how did we fix it" borrows the words of the previous part."""
    resolved = resolve_references(["Why was the API down",
                                   "how did we fix it"])
    assert resolved[1] == "how did we fix it api"


def test_agent_answers_with_citation(sample_brain):
    """The offline agent quotes the 26 days and cites handbook page 2."""
    result = sample_brain.ask("How many vacation days do I get?")
    assert "26 days" in result.answer.text
    assert result.answer.citations[0].label() == "employee_handbook.pdf, p. 2"
    assert result.answer.confidence in ("medium", "high")
    assert [step.action for step in result.steps][0] == "plan"


def test_agent_answers_both_parts_of_a_question(sample_brain):
    """Both the owner and the launch date appear in the answer."""
    answer = sample_brain.ask(
        "Who owns the payments integration and when is the launch?").answer
    assert "Jonas Weber" in answer.text
    assert "3 October 2026" in answer.text


def test_agent_admits_when_it_does_not_know(sample_brain):
    """An unrelated question gets an honest "not found"."""
    answer = sample_brain.ask("What is the capital of France?").answer
    assert answer.confidence == "none"
    assert answer.citations == []


def test_answer_type_detection():
    """ "When" expects a date, "who" a name."""
    assert expected_answer_pattern("When is launch?").search("3 October")
    assert expected_answer_pattern("Who owns it?").search("Maya Chen")
    assert expected_answer_pattern("What is BM25?") is None


def test_heading_detection():
    """Short title lines and questions are headings; sentences are not."""
    assert is_heading("Root cause")
    assert is_heading("How do refunds work?")
    assert not is_heading("Refunds are paid within 5 business days.")
