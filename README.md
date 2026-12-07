# Company Brain Lite

**Ask questions to your own folder of notes and get the exact source back.**

Point Company Brain Lite at a folder of PDF, TXT and Markdown files, ask a
question in normal words, and get the passages that answer it, with the
**file name and page number**, plus a short written answer that quotes them.
Everything runs locally: no server, no account, no internet connection.

![Search page](docs/screenshots/search.png)

## Quick start

```bash
python -m pip install -r requirements.txt   # Python 3.10+
python -m streamlit run app.py              # opens http://localhost:8501
```

Or double-click `run_app.bat` (Windows) / run `./run_app.sh` (macOS/Linux).

The pages are in the bar at the top; the sidebar holds the collection and an **Appearance** switch (Light / Dark). The app starts on the included fictional sample collection in
`sample_docs/`. Paste the path of any other folder in the sidebar, or upload
files, to search your own documents.

## Free AI mode (optional)

Everything works offline without any key. To let an AI model write the
answers, get a free key at <https://aistudio.google.com/apikey> and paste it
on the **Ask the agent** page (or set `GEMINI_API_KEY`). Keys are recognised
by their prefix: `AIza` Gemini (free), `gsk_` Groq (free), `sk-or-`
OpenRouter, `sk-ant-` Claude, `sk-` OpenAI. Any failure falls back to the
offline agent.

## What's inside

| Page | What it does |
| --- | --- |
| **Search** | Hybrid search: BM25 (written from scratch) + TF-IDF + LSA, merged with Reciprocal Rank Fusion. Highlighted matches, per-ranker positions, CSV export. |
| **Ask the agent** | An offline research agent that plans sub-questions, searches, checks coverage, re-searches with query expansion and writes a cited extractive answer. Optional AI mode (off by default) lets a language model drive the same search engine through tool calls — works with a **free Google Gemini key** (or Groq, OpenRouter, Claude, OpenAI; the provider is detected from the key). |
| **Insights** | File types, document sizes, passage lengths, most common words, word/file heatmap (Altair charts that follow the theme). |
| **Knowledge graph** | Interactive canvas map of documents, people and topics: click a node to see its connections. |
| **Evaluation** | Recall@k and MRR on questions with known answers, ranker comparison, passage-size experiment. |

Command line:

```bash
python -m brainlite search sample_docs "How quickly are expenses paid back?"
python -m brainlite ask sample_docs "Who owns payments and when is the launch?" --trace
python -m brainlite ask sample_docs "Why was the API down?" --ai --key AIza...   # free Gemini key
python -m brainlite eval sample_docs eval/sample_questions.csv --sweep
```

## Results on the sample collection

28 test questions with a known answer location: **Recall@3 = 100%,
Recall@1 = 82%, MRR = 0.91** for the fused search. The proposal's target
was Recall@3 ≥ 75%.

A second test on 21 real, messy PDFs (lecture slides, exam guidelines,
study notes; 592 pages) with 21 questions worded differently from the
documents: **Recall@3 = 71%, Recall@1 = 57%, MRR = 0.65**. This test found
and fixed a PDF-cleaning bug. See `overview.pdf` for the full tables and an
honest reading of the numbers.

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest                    # tests + doctests
python tools/check_style.py         # PEP 8, docstrings, functions ≤ 30 lines
python tools/package_submission.py  # build the ZIP and test it unpacked
```

The full manual is [`overview.pdf`](overview.pdf); the use of AI is
described in [`AI_statement.pdf`](AI_statement.pdf).

Company Brain Lite is a from-scratch Python reimagining of the idea behind
*Company Brain*, an open-source TypeScript "company memory" tool.
MIT licensed.
