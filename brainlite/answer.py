"""Compose a short written answer from the best passages, fully offline.

This is *extractive* answering: instead of generating new text, we pick the
few sentences from the evidence that cover the question best and quote them
with a numbered citation, e.g. ``Employees get 25 days of leave [1].`` The
answer can therefore never invent a fact that is not in the documents.

Sentence selection uses Maximal Marginal Relevance (MMR): every next
sentence must be relevant *and* different from the ones already chosen, so
the answer does not repeat the same fact from two overlapping passages.
"""

import re
from dataclasses import dataclass, field

from brainlite.text_utils import (split_sentences, strip_question_phrases,
                                  tokenize)


MIN_SENTENCE_TOKENS = 3
MAX_HEADING_WORDS = 12
NO_ANSWER_COVERAGE = 0.2
RELATIVE_CUTOFF = 0.6
RANK_BONUS = 0.15
TYPE_BONUS = 0.2
CONFIDENCE_ORDER = ("none", "low", "medium", "high")
MONTHS = ("january|february|march|april|may|june|july|august|september|"
          "october|november|december")
# Expected answer type per question opening: a sentence that contains the
# expected kind of information (a date for "when", a name for "who", ...)
# is preferred over one that merely repeats the question's words.
ANSWER_TYPES = (
    ("why", re.compile(r"\bbecause\b|\bdue to\b|\bcaus|\breason|root cause|"
                       r"\bso that\b|\bsince\b", re.IGNORECASE)),
    ("when", re.compile("|".join([
        rf"\b({MONTHS})\b",                          # a month name
        r"\b\d{1,2}:\d{2}\b",                        # a clock time
        r"\b(19|20)\d\d\b",                          # a year
        r"\bq[1-4]\b",                               # a quarter
        r"\b(mon|tues|wednes|thurs|fri|satur|sun)day\b"]), re.IGNORECASE)),
    ("who", re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")),
    ("how much", re.compile(r"\d|\beuros?\b|%|percent", re.IGNORECASE)),
    ("how many", re.compile(r"\d")),
    ("how long", re.compile(r"\d+\s*(minute|hour|day|week|month|year)s?",
                            re.IGNORECASE)),
    ("how often", re.compile(r"\bevery\b|\bdaily\b|\bweekly\b|\d",
                             re.IGNORECASE)),
)
NO_ANSWER_TEXT = ("I could not find a passage that answers this. Try other "
                  "words, or check the closest passages below.")


@dataclass
class Citation:
    """A numbered reference to the passage a sentence was taken from."""

    number: int
    passage_id: str
    file_name: str
    page: int
    section: str = ""

    def label(self):
        """Return a human readable location such as ``handbook.pdf, p. 3``."""
        location = f"p. {self.page}" if self.file_name.endswith(".pdf") \
            else (f"§ {self.section}" if self.section else "")
        return f"{self.file_name}, {location}".rstrip(", ")


@dataclass
class Answer:
    """A written answer plus the citations that back it up."""

    text: str
    citations: list = field(default_factory=list)
    confidence: str = "none"
    method: str = "extractive"


def coverage(tokens, query_weights):
    """Share of the question's (IDF-weighted) terms found in ``tokens``."""
    total = sum(query_weights.values())
    if total == 0:
        return 0.0
    present = set(tokens)
    return sum(w for term, w in query_weights.items() if term in present) \
        / total


def jaccard(first, second):
    """Return the Jaccard overlap of two token collections (0..1)."""
    first, second = set(first), set(second)
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def expected_answer_pattern(question):
    """Return a regex for the kind of answer a question asks for, or None.

    For example "When is the launch?" expects a date or time, and "Who owns
    payments?" expects a person's name.
    """
    lowered = question.lower()
    for opening, pattern in ANSWER_TYPES:
        if re.search(rf"\b{opening}\b", lowered):
            return pattern
    return None


def is_heading(line):
    """Return True for a title-like line: short, no full stop, or a question.

    Headings ("Root cause", "How do refunds work?") are not answers, but they
    tell us what the sentences below them are about.
    """
    stripped = line.strip()
    return stripped.endswith("?") or (
        not stripped.endswith((".", "!", ";")) and
        len(stripped.split()) <= MAX_HEADING_WORDS)


def sentences_with_headings(text):
    """Yield ``(sentence, nearest_heading)`` for the answer-worthy sentences.

    Headings themselves and fragments shorter than ``MIN_SENTENCE_TOKENS``
    are not yielded, but the latest heading is passed along as context.
    """
    heading = ""
    for sentence in split_sentences(text):
        if is_heading(sentence):
            heading = sentence
        elif len(tokenize(sentence)) >= MIN_SENTENCE_TOKENS:
            yield sentence, heading


def confidence_label(best_coverage):
    """Translate the best sentence coverage into a word for the user."""
    if best_coverage >= 0.6:
        return "high"
    if best_coverage >= 0.35:
        return "medium"
    return "low" if best_coverage >= NO_ANSWER_COVERAGE else "none"


class ExtractiveAnswerer:
    """Pick and cite the best sentences from a set of evidence passages."""

    def __init__(self, term_weight, max_sentences=3, diversity=0.5):
        """Create an answerer.

        Args:
            term_weight: Function ``token -> importance`` (the engine's IDF).
            max_sentences: Maximum number of sentences in an answer.
            diversity: MMR penalty for repeating an already chosen sentence.
        """
        self.term_weight = term_weight
        self.max_sentences = max_sentences
        self.diversity = diversity

    def query_weights(self, question):
        """Return ``{token: idf}`` for the distinct tokens of a question."""
        tokens = tokenize(strip_question_phrases(question))
        return {token: max(self.term_weight(token), 0.1)
                for token in set(tokens)}

    def candidates(self, question, evidence):
        """Score every sentence of every evidence passage.

        Returns:
            A list of dicts with the sentence, its tokens, its score and the
            evidence row it came from. Higher-ranked passages get a small
            bonus so that ties go to the better passage. A sentence that
            occurs in two overlapping passages is only scored once.
        """
        weights = self.query_weights(question)
        answer_pattern = expected_answer_pattern(question)
        found, seen = [], set()
        for position, (_, row) in enumerate(evidence.iterrows(), start=1):
            for sentence, heading in sentences_with_headings(row["text"]):
                if sentence in seen:  # overlapping passages repeat text
                    continue
                seen.add(sentence)
                context = f"{heading} {sentence}"
                tokens = tokenize(context)
                share = coverage(tokens, weights)
                typed = bool(answer_pattern and share > 0 and
                             answer_pattern.search(context))
                found.append({"sentence": sentence, "tokens": tokens,
                              "score": share + RANK_BONUS / position +
                              TYPE_BONUS * typed,
                              "row": row, "coverage": share})
        return found

    def mmr_score(self, candidate, chosen):
        """Relevance minus a penalty for overlap with chosen sentences."""
        redundancy = max((jaccard(candidate["tokens"], other["tokens"])
                          for other in chosen), default=0.0)
        return candidate["score"] - self.diversity * redundancy

    def select(self, candidates):
        """Choose up to ``max_sentences`` relevant, non-redundant sentences.

        A sentence is only eligible when its score is at least
        ``RELATIVE_CUTOFF`` times the best sentence's score, so weakly
        related sentences never pad out a good answer.
        """
        if not candidates:
            return []
        best_score = max(c["score"] for c in candidates)
        remaining = [c for c in candidates
                     if c["score"] >= RELATIVE_CUTOFF * best_score]
        chosen = []
        while remaining and len(chosen) < self.max_sentences:
            best = max(remaining, key=lambda c: self.mmr_score(c, chosen))
            remaining.remove(best)
            if self.mmr_score(best, chosen) > 0:
                chosen.append(best)
        return chosen

    def answer(self, question, evidence):
        """Return an :class:`Answer` for ``question`` from ``evidence``.

        ``evidence`` is a DataFrame of passages (as returned by
        :meth:`brainlite.search_engine.SearchEngine.search`).
        """
        return self.answer_parts([(question, evidence)], self.max_sentences)

    def answer_parts(self, parts, sentences_per_part=2):
        """Answer several sub-questions and merge them into one answer.

        Args:
            parts: List of ``(sub_question, evidence)`` pairs.
            sentences_per_part: Maximum sentences taken for each part.

        Returns:
            One :class:`Answer`. Its confidence is the *lowest* confidence of
            the parts that could be answered, because a multi-part answer is
            only as reliable as its weakest part.
        """
        chosen, labels = [], []
        for question, evidence in parts:
            pool = self.candidates(question, evidence)
            label = confidence_label(max((c["coverage"] for c in pool),
                                         default=0.0))
            labels.append(label)
            if label == "none":
                continue
            seen = {c["sentence"] for c in chosen}
            chosen.extend(c for c in self.select(pool)[:sentences_per_part]
                          if c["sentence"] not in seen)
        if not chosen:
            return Answer(NO_ANSWER_TEXT, [], "none")
        answered = [label for label in labels if label != "none"]
        return self.compose(chosen, min(answered, key=CONFIDENCE_ORDER.index))

    @staticmethod
    def compose(chosen, confidence):
        """Join chosen sentences, numbering their sources in first-use order.

        Sentences from the same passage share one citation number.
        """
        citations, parts = {}, []
        for candidate in chosen:
            row = candidate["row"]
            if row["passage_id"] not in citations:
                citations[row["passage_id"]] = Citation(
                    len(citations) + 1, row["passage_id"], row["file_name"],
                    int(row["page"]), row.get("section", "") or "")
            number = citations[row["passage_id"]].number
            sentence = candidate["sentence"].rstrip()
            if sentence[-1] not in ".!?":
                sentence += "."
            parts.append(f"{sentence} [{number}]")
        return Answer(" ".join(parts), list(citations.values()), confidence)
