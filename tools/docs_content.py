"""Text of ``overview.pdf`` and ``AI_statement.pdf``.

Every entry is a ``(kind, content)`` pair rendered by ``build_docs.py``:
``h1``/``h2`` headings, ``p`` paragraphs (reportlab mini-HTML: <b>, <i>,
<font>), ``bullets``, ``code`` blocks, ``table`` rows, ``shot`` screenshots
(name, caption and an optional width fraction),
``evaluation`` (live numbers) and ``pagebreak``.
"""

INSTALL_COMMANDS = """\
# 1. Open a terminal in the unzipped project folder (the one with app.py)
# 2. Install the libraries (Python 3.10 or newer):
python -m pip install -r requirements.txt

# 3. Start the app; it opens in your browser at http://localhost:8501
python -m streamlit run app.py"""

CLI_COMMANDS = """\
python -m brainlite search sample_docs "How quickly are expenses paid back?"
python -m brainlite search sample_docs "launch date" -k 3 --csv results.csv
python -m brainlite ask sample_docs "Who owns payments and when is the launch?"
python -m brainlite ask sample_docs "Why was the API down?" --trace
python -m brainlite stats sample_docs
python -m brainlite eval sample_docs eval/sample_questions.csv --sweep
python -m brainlite --chunk-words 80 search "C:/path/to/my notes" "exam" """

TEST_COMMANDS = """\
python -m pip install -r requirements-dev.txt
python -m pytest                 # unit + end-to-end tests and doctests
python tools/check_style.py      # PEP 8, docstrings, functions <= 30 lines"""

QUESTION_CSV = """\
question,expected_file,expected_page
How many vacation days do I get per year?,employee_handbook.pdf,2
How long does it take to get a refund?,support/faq_support.txt,"""

PIPELINE_ROWS = [
    ["Step", "Module", "What happens"],
    ["1. Read", "loaders.py", "pypdf reads PDFs page by page; repeated "
     "headers/footers, page numbers and hyphenation are removed; Markdown "
     "is split at headings. Unreadable files are reported, not hidden."],
    ["2. Split", "chunker.py", "Text becomes passages of ~120 words made of "
     "whole sentences, overlapping by ~30 words; stored in a pandas "
     "DataFrame (file, page, section, text)."],
    ["3. Cache", "storage.py", "The table is saved to .brainlite_cache with "
     "a fingerprint of the folder; it is rebuilt only when a file changes."],
    ["4. Rank", "bm25.py, vector_rankers.py", "BM25 (own implementation), "
     "TF-IDF cosine and LSA (truncated SVD) each rank the passages."],
    ["5. Fuse", "fusion.py", "Reciprocal Rank Fusion merges the three lists "
     "into one."],
    ["6. Answer", "agent.py, answer.py", "The research agent plans, "
     "searches, reflects and writes a cited extractive answer."],
    ["7. Show", "app.py, views/, cli.py", "Streamlit pages and a command "
     "line interface."],
]

FILE_ROWS = [
    ["Path", "Contents"],
    ["app.py", "Streamlit entry point: sidebar + page navigation"],
    ["views/", "The five pages: search, ask, insights, graph, evaluation"],
    ["brainlite/", "The engine (one module per pipeline step, see above), "
     "plus brain.py (facade), cli.py, analytics.py, knowledge_graph.py, "
     "evaluation.py, llm_agent.py, ui.py, text_utils.py, config.py"],
    ["sample_docs/", "Fictional test collection: 4 PDFs, 5 Markdown and 2 "
     "text files, plus a scanned PDF and an empty file that are skipped"],
    ["eval/sample_questions.csv", "28 questions with their known answer "
     "location"],
    ["tests/", "pytest test suite"],
    ["tools/", "Developer scripts: style checker, sample-PDF generator, "
     "screenshot taker, this manual's builder"],
    ["overview.pdf, AI_statement.pdf", "This manual and the AI statement"],
]

MANUAL_SECTIONS = [
    ("p", "Every group project ends with the same problem: the information "
          "exists somewhere, in a PDF, a meeting note or a shared folder, but "
          "nobody can find it. Ctrl+F only helps if you remember the exact "
          "word, and only inside one file. <b>Company Brain Lite</b> lets "
          "you point at a folder of PDF, TXT and Markdown files, ask a "
          "question in normal words, and get the passages that answer it "
          "<b>with the file name and page number</b>, plus a short written "
          "answer that quotes them. It runs entirely on your laptop: no "
          "server, no account, no internet connection."),
    ("shot", ("search", "The Search page: every result shows its source, "
                        "highlighted question words and each ranker's own "
                        "position.")),
    ("h1", "1. Quick start (2 minutes)"),
    ("p", "You need Python 3.10 or newer. In a terminal, inside the unzipped "
          "project folder:"),
    ("code", INSTALL_COMMANDS),
    ("p", "The app opens with the included <b>sample collection</b> "
          "(<font face='Courier'>sample_docs/</font>), the documents of a "
          "fictional bike-sharing start-up called Orbitwise. Try the example "
          "buttons on the Search page, or ask the agent <i>\u201cWho owns "
          "the payments integration and when is the launch?\u201d</i>. "
          "Stop the app with Ctrl+C in the terminal."),
    ("h2", "Using your own documents"),
    ("bullets", [
        "In the sidebar, paste the full path of any folder into "
        "<b>Folder path</b> (sub-folders are included), or choose "
        "<b>Upload files</b> and drag files in. The program does not need "
        "to be started inside that folder.",
        "Supported: <b>.pdf</b> (text PDFs), <b>.txt</b> and "
        "<b>.md</b>. Scanned PDFs contain only images and cannot be read "
        "without OCR; they are listed under \u201cfile(s) skipped\u201d "
        "together with the reason, as are empty files.",
        "The first indexing of a folder reads every file; after that the "
        "parsed passages come from a cache and start-up is instant. Editing, "
        "adding or deleting a file is detected automatically. "
        "<b>Indexing settings \u203a Re-index from scratch</b> forces a "
        "rebuild; deleting the <font face='Courier'>.brainlite_cache"
        "</font> folder is always safe.",
    ]),
    ("pagebreak", None),
    ("h1", "2. A tour of the five pages"),
    ("h2", "Search"),
    ("p", "Type a question or keywords. The results are passages, best "
          "first. The badges on the right show where each of the three "
          "rankers placed the passage <i>before</i> they were merged, "
          "which makes it easy to see why a result is there. You can choose "
          "how many results to show, which rankers to combine, and limit "
          "the search to some files. <b>Download results as CSV</b> saves "
          "the table. Tip: a search can be shared as a link, e.g. "
          "<font face='Courier'>http://localhost:8501/?q=parental+leave"
          "</font>."),
    ("h2", "Ask the agent"),
    ("p", "A chat with the research agent. It answers in a few sentences "
          "taken word for word from your documents, each followed by a "
          "citation number; the sources are listed underneath with their "
          "passage id. <b>How the agent worked</b> shows every step it took "
          "and <b>Evidence</b> the passages it read. The confidence badge "
          "says how much of your question the quoted sentences cover; when "
          "nothing relevant exists the agent says so instead of guessing."),
    ("shot", ("ask", "The agent split a two-part question, searched for "
                     "each part and answered both with citations.")),
    ("p", "<b>Optional: Claude.</b> Under <i>Optional: let Claude write the "
          "answer</i> you can switch on a Claude model (off by default). "
          "Claude then runs the research loop itself, using this program's "
          "search engine as its tools, and writes a free-text answer that "
          "cites passage ids. It needs an Anthropic API key (typed into the "
          "page or set as the environment variable ANTHROPIC_API_KEY) and an "
          "internet connection; only the passages Claude asks for are sent. "
          "If anything goes wrong (no key, no network) the offline agent "
          "answers instead and the trace says why."),
    ("h2", "Collection insights"),
    ("p", "Headline numbers, files per type, the largest documents, the "
          "distribution of passage lengths, the most common words and a "
          "heatmap of which common words occur in which file. The "
          "<i>Table</i> tab shows the full passage table."),
    ("shot", ("insights", "Collection insights for the sample collection.",
              0.85)),
    ("h2", "Knowledge graph"),
    ("p", "People and topics (runs of capitalised words) become nodes; two "
          "nodes are linked when they appear in the same passage. Bigger "
          "nodes are mentioned more often, thicker links mean more shared "
          "passages. Below the graph you can pick a name to list every "
          "passage that mentions it, a quick way to answer \u201cwhat is "
          "Tomas working on?\u201d."),
    ("shot", ("graph", "The team clusters on the left, the technical "
                       "topics on the right.")),
    ("h2", "Evaluation"),
    ("p", "Measures how good the search is on questions whose answer "
          "location you know. The table is editable (add rows directly) or "
          "you can upload your own CSV in this format:"),
    ("code", QUESTION_CSV),
    ("p", "Press <b>Run evaluation</b> to get Recall@1/3/5 and MRR, a "
          "colour-coded row per question (green = found first, yellow = top "
          "3, red = lower or missed) and a comparison of each ranker alone "
          "against the fusion. The toggle <i>Also test different passage "
          "sizes</i> re-indexes the collection with four passage sizes."),
    ("shot", ("evaluation", "Evaluation of the 28 sample questions.", 0.6)),
    ("h1", "3. Command line"),
    ("p", "Everything except the charts also works without a browser. The "
          "first argument is always the folder to search:"),
    ("code", CLI_COMMANDS),
    ("h1", "4. How it works"),
    ("table", PIPELINE_ROWS),
    ("h2", "BM25, written from the formula"),
    ("p", "For a question with terms q<sub>i</sub> and a passage D: "
          "<i>score = \u03a3 IDF(q<sub>i</sub>) \u00b7 f \u00b7 (k1+1) / "
          "(f + k1 \u00b7 (1 \u2212 b + b \u00b7 |D| / avgdl))</i>, with "
          "f = how often q<sub>i</sub> occurs in D and IDF = ln((N \u2212 "
          "n + 0.5) / (n + 0.5) + 1). Rare words count more, repeating a "
          "word helps with diminishing returns (k1 = 1.2) and long passages "
          "are slightly penalised (b = 0.75). It uses an inverted index, so "
          "only passages containing a question word are touched. The unit "
          "test <font face='Courier'>test_bm25_matches_hand_calculation"
          "</font> checks a score worked out by hand."),
    ("h2", "Three rankers, one list"),
    ("p", "<b>TF-IDF</b> (scikit-learn) ranks by overall word overlap "
          "(cosine similarity). <b>LSA</b> compresses the TF-IDF matrix with "
          "a truncated SVD so that words used in similar passages end up "
          "close together: a small, fully offline form of search by meaning "
          "(a question about a \u201cvehicle\u201d can find passages about "
          "bikes). Their scores are on different scales, so they are merged "
          "with <b>Reciprocal Rank Fusion</b>: each passage receives "
          "\u03a3 w / (60 + rank) over the rankers. BM25 has weight 1; TF-IDF "
          "and LSA, both derived from the same matrix, get 0.5 each, so "
          "keyword and vector evidence count equally."),
    ("h2", "The research agent"),
    ("bullets", [
        "<b>Plan</b>: split multi-part questions (\u201cA and B\u201d, "
        "\u201ccompare X and Y\u201d, several sentences). A vague part such "
        "as \u201chow did we fix it\u201d borrows the topic of the part "
        "before it.",
        "<b>Search &amp; reflect</b>: run the hybrid search per part and "
        "measure how much of the part the top passages cover; if coverage is "
        "low, expand the query with the most characteristic words of the "
        "best passages (pseudo-relevance feedback) and search again.",
        "<b>Answer</b>: score every sentence of the evidence by how much of "
        "the question it covers, prefer sentences of the expected type (a "
        "date for <i>when</i>, a name for <i>who</i>, a number for <i>how "
        "many</i>), avoid repeats (Maximal Marginal Relevance) and cite "
        "each sentence. Headings are used as context, never as answers.",
    ]),
    ("h1", "5. Results on the sample collection"),
    ("p", "The proposal's target was: the right passage in the top 3 for at "
          "least 75% of the test questions. The tables below are computed "
          "while this manual is built."),
    ("evaluation", None),
    ("p", "<b>Honest reading of these numbers.</b> The questions were written "
          "for a small collection whose content is known, so the scores are "
          "optimistic; on real course notes expect lower values. With only "
          "28 questions, differences of one or two questions between methods "
          "are not meaningful. BM25 alone is strongest at rank 1 here because "
          "the questions share many exact words with the documents; the "
          "vector rankers help most when your wording differs from the "
          "documents. The fusion weights were chosen by reasoning (see "
          "section 4), not tuned on these questions."),
    ("h1", "6. Project structure, tests and code quality"),
    ("table", FILE_ROWS),
    ("code", TEST_COMMANDS),
    ("p", "The test suite covers the stemmer, sentence splitting, chunking, "
          "PDF cleaning, the cache, BM25 (by hand), RRF, the search engine, "
          "the agent, the CLI, the charts and the Claude tool loop (with a "
          "fake client, so no key or network is needed). "
          "<font face='Courier'>tools/check_style.py</font> enforces the "
          "rubric: PEP 8, a docstring on every module, class and function, "
          "and no function longer than 30 lines."),
    ("h1", "7. Limitations and background"),
    ("bullets", [
        "Scanned PDFs are skipped (no OCR). Tables and multi-column layouts "
        "in PDFs may come out in the wrong reading order.",
        "The stemmer and stopword list are English only.",
        "The offline agent quotes sentences; it does not combine facts into "
        "new sentences. Questions whose answer uses completely different "
        "words may be missed (the optional Claude mode handles these "
        "better).",
        "Everything is kept in memory, which is fine for hundreds of files "
        "but not designed for millions of pages.",
    ]),
    ("p", "<b>Background.</b> The idea comes from <i>Company Brain</i>, an "
          "open-source \u201ccompany memory\u201d tool written in TypeScript "
          "that needs a database server, which I help maintain. Company "
          "Brain Lite is a new, from-scratch Python program; no code was "
          "copied from Company Brain. How AI was used is described in "
          "<font face='Courier'>AI_statement.pdf</font>."),
]

AI_STATEMENT = [
    ("p", "<b>Project:</b> Company Brain Lite \u00b7 <b>Student:</b> Aadhar "
          "Gupta"),
    ("h2", "Which AI tools were used"),
    ("p", "Claude Code, Anthropic's coding agent, running the model Claude "
          "Opus 5.5, in November 2026."),
    ("h2", "In which capacity"),
    ("bullets", [
        "<b>Idea, scope and requirements: me.</b> The project idea, the "
        "proposal and the choice of methods (BM25 written by hand, TF-IDF, "
        "rank fusion, Streamlit, the evaluation with known answers and the "
        "stretch goals) come from my proposal and the instructor's "
        "feedback on it.",
        "<b>Code: largely generated by the AI agent</b>, working from my "
        "proposal, the course rubric and my instructions. This includes the "
        "Python package, the Streamlit pages, the command line interface "
        "and the tests.",
        "<b>Sample data:</b> the fictional documents in sample_docs/ and the "
        "28 evaluation questions were written by the AI agent so that the "
        "project can be tested with known answers. They describe an "
        "invented company; any resemblance to real organisations is "
        "unintended.",
        "<b>Documentation:</b> this statement and overview.pdf were drafted "
        "by the AI agent and reviewed by me.",
        "<b>Testing:</b> the AI agent ran the automated tests, the style "
        "checks and the app in a browser while building it.",
    ]),
    ("h2", "Inside the program"),
    ("p", "The program itself works without AI. The optional \u201cUse "
          "Claude\u201d switch on the Ask page (off by default) sends the "
          "question and the passages Claude requests to the Anthropic API, "
          "using the user's own API key."),
    ("h2", "Relation to Company Brain"),
    ("p", "The idea is based on Company Brain, an open-source TypeScript "
          "project I help maintain. No code from Company Brain was copied; "
          "Company Brain Lite is a separate Python program written for this "
          "course."),
    ("h2", "My own contribution and verification"),
    ("p", "<i>[To be completed by the student before submission: describe "
          "what you reviewed, changed, tested yourself and what you "
          "learned.]</i>"),
]
