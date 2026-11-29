"""An offline research agent that plans, searches, reflects and answers.

A single search is often not enough. Questions can contain two questions
("Who owns payments and when do we launch?"), or use words that do not
appear in the documents. The :class:`ResearchAgent` therefore works in a
loop, like a person doing research:

1. **Plan** - split the question into focused sub-questions.
2. **Search** - run the hybrid search for every sub-question.
3. **Reflect** - measure how much of the sub-question the top passages
   actually cover. If coverage is low, **expand** the query with the most
   characteristic words of the best passages (pseudo-relevance feedback,
   Rocchio 1971) and search again.
4. **Merge** - fuse the evidence of all sub-questions with RRF.
5. **Answer** - write a cited, extractive answer.

Every step is recorded in a trace that the app shows, so the user can see
*why* the agent answered what it answered. No internet connection or API
key is required.
"""

import re
from dataclasses import dataclass, field

import pandas as pd

from brainlite.answer import Answer, ExtractiveAnswerer, coverage
from brainlite.fusion import reciprocal_rank_fusion
from brainlite.text_utils import tokenize, unique_in_order


GOOD_COVERAGE = 0.6
COMPARE_PATTERN = re.compile(
    r"(?:compare|difference between|differences between)\s+(.+?)\s+"
    r"(?:and|with|vs\.?|versus)\s+(.+?)[?.!]*$", re.IGNORECASE)
PRONOUNS = frozenset({"it", "its", "they", "them", "their", "this", "that",
                      "these", "those", "he", "she", "him", "her"})
QUESTION_WORDS = ("who", "what", "when", "where", "why", "how", "which",
                  "is", "are", "do", "does", "can", "should")


@dataclass
class AgentStep:
    """One entry of the agent's visible reasoning trace."""

    action: str
    detail: str


@dataclass
class AgentResult:
    """Everything the agent produced for one question."""

    question: str
    answer: Answer
    evidence: pd.DataFrame
    steps: list = field(default_factory=list)
    sub_queries: list = field(default_factory=list)


def looks_like_question(text):
    """Return True if ``text`` could stand alone as a (sub-)question."""
    words = text.lower().split()
    return bool(words) and (words[0] in QUESTION_WORDS or
                            len(tokenize(text)) >= 2)


def split_on_and(question):
    """Split "A and B" into two parts when both read as real questions.

    "cats and dogs" is *not* split (one side has a single word), but
    "who owns payments and when is the launch" is.
    """
    parts = re.split(r"\s+and\s+(?=(?:" + "|".join(QUESTION_WORDS) +
                     r")\b)", question, flags=re.IGNORECASE)
    if len(parts) > 1 and all(looks_like_question(p) for p in parts):
        return parts
    return [question]


def plan_sub_queries(question):
    """Break a question into the original plus focused sub-questions.

    Handles several questions in one message (split on ``?`` or ``;``),
    comparisons ("compare X and Y") and "A and B" questions.
    """
    question = " ".join(question.split())
    pieces = [p.strip() for p in re.split(r"[?;]\s*", question) if p.strip()]
    sub_queries = []
    for piece in pieces:
        comparison = COMPARE_PATTERN.search(piece)
        if comparison:
            sub_queries.extend(comparison.groups())
        else:
            sub_queries.extend(split_on_and(piece))
    sub_queries = resolve_references(sub_queries)
    cleaned = [s.strip(" ,.!?") for s in [question] + sub_queries
               if tokenize(s)]
    return unique_in_order(cleaned)


def resolve_references(sub_queries):
    """Give vague sub-questions the topic of the sub-question before them.

    In "Why was the API down and how did we fix it?" the second part only
    says "it". When a sub-question contains a pronoun or no content word at
    all, the content words of the previous sub-question are appended:
    "how did we fix it api october".
    """
    resolved = []
    for sub_query in sub_queries:
        words = set(sub_query.lower().split())
        vague = bool(words & PRONOUNS) or not tokenize(sub_query)
        if resolved and vague:
            topic = " ".join(tokenize(resolved[-1], stem=False))
            sub_query = f"{sub_query.strip(' ,.!?')} {topic}"
        resolved.append(sub_query)
    return resolved


class ResearchAgent:
    """A plan -> search -> reflect -> answer loop over a SearchEngine."""

    def __init__(self, engine, max_expansions=1, evidence_size=6):
        """Create the agent.

        Args:
            engine: A :class:`~brainlite.search_engine.SearchEngine`.
            max_expansions: How often one sub-question may be re-searched
                with an expanded query.
            evidence_size: How many passages the final answer may use.
        """
        self.engine = engine
        self.max_expansions = max_expansions
        self.evidence_size = evidence_size
        self.answerer = ExtractiveAnswerer(engine.term_weight)

    def run(self, question, file_filter=None):
        """Answer ``question`` and return an :class:`AgentResult`."""
        steps = []
        sub_queries = plan_sub_queries(question)
        steps.append(AgentStep("plan", self.describe_plan(sub_queries)))
        found = {sub_query: self.investigate(sub_query, steps, file_filter)
                 for sub_query in sub_queries}
        evidence = self.merge_evidence(
            {query: table["passage_id"].tolist()
             for query, table in found.items()})
        steps.append(AgentStep(
            "merge", f"Fused the evidence of {len(found)} search(es) "
                     f"into {len(evidence)} passages."))
        answer = self.write_answer(question, sub_queries, found, evidence)
        steps.append(AgentStep(
            "answer", f"Wrote an extractive answer from "
                      f"{len(answer.citations)} source(s); confidence: "
                      f"{answer.confidence}."))
        return AgentResult(question, answer, evidence, steps, sub_queries)

    def write_answer(self, question, sub_queries, found, evidence):
        """Answer the whole question, part by part when it was split.

        For a focused question the merged evidence is used directly. For a
        split question every sub-question is answered from its own search
        results, so that no part of the question is forgotten.
        """
        if len(sub_queries) == 1:
            return self.answerer.answer(question, evidence)
        parts = [(query, found[query].head(self.evidence_size))
                 for query in sub_queries[1:]]
        return self.answerer.answer_parts(parts, sentences_per_part=2)

    @staticmethod
    def describe_plan(sub_queries):
        """Explain the plan in one sentence for the trace."""
        if len(sub_queries) == 1:
            return "The question is focused; one search should do."
        extra = "; ".join(f"“{q}”" for q in sub_queries[1:])
        return f"Split the question into {len(sub_queries) - 1} " \
               f"sub-question(s): {extra}."

    def query_coverage(self, query, results, top_n=3):
        """How much of ``query`` the top ``top_n`` results cover (0..1)."""
        weights = {t: max(self.engine.term_weight(t), 0.1)
                   for t in set(tokenize(query))}
        tokens = [token for text in results["text"].head(top_n)
                  for token in tokenize(text)]
        return coverage(tokens, weights)

    def expand_query(self, query, results, extra_terms=3):
        """Add the most characteristic words of the best results to a query.

        Returns the expanded query, or ``None`` if nothing new was found.
        """
        rows = self.engine.row_indices(results["passage_id"].head(3))
        known = set(tokenize(query))
        new_terms = [term for term in self.engine.tfidf.top_terms(rows, 12)
                     if term not in known][:extra_terms]
        return f"{query} {' '.join(new_terms)}" if new_terms else None

    def investigate(self, query, steps, file_filter=None):
        """Search one sub-question, expanding the query if coverage is low.

        Returns the best result table found; every action goes to ``steps``.
        """
        results = self.engine.search(query, 8, file_filter=file_filter)
        score = self.query_coverage(query, results)
        steps.append(AgentStep("search", f"“{query}” → "
                               f"{len(results)} passages, coverage "
                               f"{score:.0%}."))
        for _ in range(self.max_expansions):
            if score >= GOOD_COVERAGE or results.empty:
                break
            expanded = self.expand_query(query, results)
            if expanded is None:
                break
            retry = self.engine.search(expanded, 8, file_filter=file_filter)
            retry_score = self.query_coverage(query, retry)
            steps.append(AgentStep("reflect", f"Coverage was low, so "
                                   f"searched again as “{expanded}”"
                                   f" → coverage {retry_score:.0%}."))
            if retry_score > score:
                results, score = retry, retry_score
        return results

    def merge_evidence(self, rankings):
        """Fuse the passage-id rankings of all sub-questions with RRF."""
        fused = reciprocal_rank_fusion(rankings, k=self.engine.settings.rrf_k)
        best_ids = [pid for pid, _ in fused[:self.evidence_size]]
        table = self.engine.passages.set_index("passage_id")
        evidence = table.loc[best_ids].reset_index()
        evidence.insert(0, "rank", range(1, len(evidence) + 1))
        return evidence
