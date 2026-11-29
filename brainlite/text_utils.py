"""Small text-processing helpers shared by every other module.

Everything here is pure Python (only the ``re`` and ``html`` modules), so it
is easy to test and to reason about. The same :func:`tokenize` function is
used when indexing passages and when reading a question; that symmetry is
what makes keyword matching work.
"""

import html
import re


STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because
been before being below between both but by can could did do does doing done
down during each either etc every few for from further get gets got had has
have having he her here hers herself him himself his how i if in into is it
its itself just let like may me might more most much must my myself no nor
not now of off on once only or other our ours ourselves out over own per
please same shall she should since so some such than that the their theirs
them themselves then there these they this those through to too under until
up upon us very via was we were what when where which while who whom whose
why will with within without would yes yet you your yours yourself
yourselves tell know want need one two use used using many
""".split())

WORD_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
ABBREVIATION_END = re.compile(
    r"\b(dr|mr|mrs|ms|prof|st|vs|etc|e\.g|i\.e|no|fig|approx)\.$",
    re.IGNORECASE)
# "How long ...?" asks for a duration; the word "long" itself is not what
# the user is looking for, so these phrases are reduced to "how".
QUESTION_PHRASES = re.compile(r"\bhow\s+(long|much|often|many|far)\b",
                              re.IGNORECASE)

# Suffix rules for the light stemmer: (suffix, replacement, minimum stem).
# Plural rules run first, then at most one verb/adverb rule.
PLURAL_RULES = (("ies", "y", 3), ("sses", "ss", 2), ("s", "", 3))
VERB_RULES = (("ing", "", 4), ("ed", "", 4), ("ly", "", 4))
NEVER_PLURAL_ENDINGS = ("ss", "us", "is")


def _apply_first_rule(word, rules):
    """Apply the first matching (suffix, replacement, min_stem) rule."""
    for suffix, replacement, min_stem in rules:
        stem = word[:-len(suffix)]
        if word.endswith(suffix) and len(stem) >= min_stem:
            return stem + replacement
    return word


def light_stem(word):
    """Reduce a lowercase word to a crude stem so plurals and tenses match.

    This is a deliberately tiny stemmer (much simpler than Porter). It runs
    three steps, each only when enough of the word remains:

    1. plural: ``policies -> policy``, ``meetings -> meeting``;
    2. verb/adverb: ``meeting -> meet``, ``approved -> approv``;
    3. silent final e: ``approve -> approv``, ``leave -> leav``.

    Because every word passes through the same steps, ``meetings``,
    ``meeting`` and ``meet`` all end up as ``meet``. Words such as
    ``class``, ``status`` or ``analysis`` and numbers are left alone.
    """
    if word.isdigit():
        return word
    if not word.endswith(NEVER_PLURAL_ENDINGS):
        word = _apply_first_rule(word, PLURAL_RULES)
    word = _apply_first_rule(word, VERB_RULES)
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def tokenize(text, remove_stopwords=True, stem=True):
    """Split text into normalised search tokens.

    Steps: lowercase, find words with a regular expression (keeping inner
    hyphens and apostrophes, e.g. ``e-mail``), optionally drop stopwords and
    optionally stem. Single characters are always dropped.

    Args:
        text: Any string.
        remove_stopwords: Drop very common words such as "the" or "is".
        stem: Apply :func:`light_stem` to every remaining word.

    Returns:
        A list of tokens in their original order (duplicates kept).
    """
    tokens = []
    for word in WORD_PATTERN.findall(text.lower()):
        word = word.replace("'", "")
        if len(word) < 2 or (remove_stopwords and word in STOPWORDS):
            continue
        tokens.append(light_stem(word) if stem else word)
    return tokens


def unique_in_order(items):
    """Return the items without duplicates, keeping first-seen order."""
    return list(dict.fromkeys(items))


def split_sentences(text):
    """Split a passage into sentences using punctuation and capitals.

    Bullet points and line breaks are treated as sentence boundaries too,
    because notes are often written as lists without full stops.
    """
    pieces = []
    for line in re.split(r"\n+|\s+[-*•]\s+", text):
        line = line.strip(" -*#•\t")
        if line:
            pieces.extend(merge_abbreviations(SENTENCE_BOUNDARY.split(line)))
    return [piece.strip() for piece in pieces if len(piece.strip()) > 2]


def merge_abbreviations(pieces):
    """Re-join pieces that were split after an abbreviation like "Dr."."""
    merged = []
    for piece in pieces:
        if merged and ABBREVIATION_END.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {piece}"
        else:
            merged.append(piece)
    return merged


def strip_question_phrases(question):
    """Reduce "how long/much/often/many/far" to "how" before searching."""
    return QUESTION_PHRASES.sub("how", question)


def normalise_whitespace(text):
    """Collapse runs of spaces/tabs and trim, but keep paragraph breaks."""
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def highlight_terms(text, query, tag="mark"):
    """Return HTML-escaped text with every query word wrapped in a tag.

    A word in the text is highlighted when its stem equals the stem of a
    query word, so the question "policies" also highlights "policy".

    Args:
        text: The passage to display.
        query: The user's question.
        tag: HTML tag used for highlighting (``mark`` gives a yellow marker).
    """
    query_stems = set(tokenize(query))

    def wrap_if_match(match):
        """Wrap one regex match in the tag if it matches a query stem."""
        word = match.group(0)
        if light_stem(word.lower()) in query_stems:
            return f"<{tag}>{word}</{tag}>"
        return word

    escaped = html.escape(text)
    return re.sub(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", wrap_if_match,
                  escaped)


def shorten(text, max_chars=220):
    """Cut text at a word boundary and add an ellipsis if it is too long."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"
