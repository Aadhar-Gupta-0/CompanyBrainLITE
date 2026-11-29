"""Company Brain Lite: ask questions to a folder of documents.

The package is organised as a small pipeline:

    loaders  ->  chunker  ->  rankers (BM25, TF-IDF, LSA)  ->  fusion
             ->  search_engine  ->  agent / answer  ->  Streamlit app & CLI

The :class:`~brainlite.brain.CompanyBrain` facade ties all steps together, so
most callers only need::

    from brainlite import CompanyBrain
    brain = CompanyBrain.open("sample_docs")
    results = brain.search("How many vacation days do I get?")
"""

from brainlite.brain import CompanyBrain
from brainlite.config import Settings

__all__ = ["CompanyBrain", "Settings"]
__version__ = "1.0.0"
