"""The :class:`CompanyBrain` facade: one object for the whole pipeline.

Both user interfaces (the Streamlit app and the command line) only talk to
this class, so neither of them needs to know how loading, caching, ranking
or answering work internally.
"""

import time
from pathlib import Path

from brainlite.agent import AgentStep, ResearchAgent
from brainlite.chunker import build_passages
from brainlite.config import Settings
from brainlite.evaluation import (compare_rankers, evaluate, load_questions,
                                  summarise, sweep_chunk_sizes)
from brainlite.loaders import load_folder
from brainlite.providers import make_llm_agent
from brainlite.search_engine import SearchEngine
from brainlite.storage import PassageCache


class CompanyBrain:
    """A searchable, question-answering index of one folder."""

    def __init__(self, folder, passages, report, settings, build_seconds):
        """Store the parts; use :meth:`open` instead of calling this."""
        self.folder = Path(folder)
        self.passages = passages
        self.report = report
        self.settings = settings
        self.build_seconds = build_seconds
        self.engine = SearchEngine(passages, settings)
        self.agent = ResearchAgent(self.engine)

    @classmethod
    def open(cls, folder, settings=None, use_cache=True):
        """Load (from cache if possible) and index a folder.

        Args:
            folder: Path of the folder with PDF / TXT / Markdown files.
            settings: Optional :class:`~brainlite.config.Settings`.
            use_cache: Re-use parsed passages when the folder is unchanged.

        Raises:
            FileNotFoundError: If ``folder`` does not exist.
        """
        settings = settings or Settings()
        started = time.perf_counter()
        cache = PassageCache(settings.cache_dir)
        signature = settings.index_signature()
        cached = cache.load(folder, signature) if use_cache else None
        if cached is None:
            pages, report = load_folder(folder)
            passages = build_passages(pages, settings.chunk_words,
                                      settings.overlap_words)
            cache.save(folder, signature, passages, report)
        else:
            passages, report = cached
        elapsed = time.perf_counter() - started
        return cls(folder, passages, report, settings, elapsed)

    def search(self, query, top_k=5, rankers=None, file_filter=None):
        """Hybrid search; see :meth:`SearchEngine.search`."""
        rankers = rankers or ("bm25", "tfidf", "lsa")
        return self.engine.search(query, top_k, rankers, file_filter)

    def ask(self, question, use_ai=False, api_key=None, file_filter=None,
            provider=None, model=None):
        """Answer a question with the research agent.

        The offline agent is used unless ``use_ai`` is True *and* an API key
        is available (typed in, or in an environment variable). The key's
        provider (Gemini, Groq, Claude...) is recognised automatically; see
        :mod:`brainlite.providers`. If the AI call fails for any reason (no
        network, invalid key, quota...), the offline agent answers instead
        and the trace says why.
        """
        if not use_ai:
            return self.agent.run(question, file_filter)
        try:
            ai_agent = make_llm_agent(self.engine, api_key, provider, model)
            if ai_agent is not None:
                return ai_agent.run(question)
            reason = "no API key was found"
        except Exception as error:  # network, auth, rate limits, ...
            reason = str(error)[:200] or type(error).__name__
        result = self.agent.run(question, file_filter)
        result.steps.insert(0, AgentStep(
            "fallback", f"The AI model was not used ({reason}); the "
                        "offline agent answered instead."))
        return result

    def file_names(self):
        """Return the sorted list of indexed file names."""
        return sorted(self.passages["file_name"].unique().tolist())

    def evaluate(self, questions_csv):
        """Return ``(per_question_table, summary_dict)`` for a CSV file."""
        per_question = evaluate(self.engine, load_questions(questions_csv))
        return per_question, summarise(per_question)

    def compare_rankers(self, questions_csv):
        """Evaluate BM25, TF-IDF, LSA alone and fused."""
        return compare_rankers(self.engine, load_questions(questions_csv))

    def sweep_chunk_sizes(self, questions_csv, sizes=(60, 120, 200, 300)):
        """Re-index with several passage sizes and evaluate each."""
        pages, _ = load_folder(self.folder)
        return sweep_chunk_sizes(pages, load_questions(questions_csv),
                                 self.settings, sizes)
