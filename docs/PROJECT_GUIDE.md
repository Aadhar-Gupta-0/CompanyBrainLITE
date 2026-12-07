# Company Brain Lite — your guide to the whole project

This guide is for you, not for the professor (it is left out of the
submission ZIP). It explains what the project is, how every part works, what
to submit, where the API key goes and how to put it online.

---

## 1. What we built, in one paragraph

Company Brain Lite is a Python program that turns **a folder of documents**
(PDF, TXT, Markdown) into something you can **ask questions to**. You give it
a folder, it reads every file, cuts the text into short passages and builds a
search index. When you ask a question it finds the passages that answer it
and shows them **with the file name and page number**. A small **research
agent** goes one step further: it splits your question into parts, searches
for each part, checks whether what it found really covers the question,
searches again if not, and writes a short answer made of quoted, cited
sentences. Everything works **offline and for free**. Optionally, an AI model
(free Google Gemini, or Groq, Claude, OpenAI…) can write the answer instead.

There are two ways to use it:

* the **web app** (Streamlit): five pages — Search, Ask, Insights, Knowledge
  graph, Evaluation;
* the **command line**: `python -m brainlite search|ask|stats|eval <folder> …`.

---

## 2. What you submit

| Item | What it is | Where |
| --- | --- | --- |
| **The ZIP** | Code + sample documents + both PDFs, ready to unzip and run | `dist/CompanyBrainLite.zip` |
| **overview.pdf** | The user manual: how to install, every page explained, how it works inside, results, limitations | project root (also inside the ZIP) |
| **AI_statement.pdf** | How AI was used (required by the course) | project root (also inside the ZIP) |
| GitHub link (optional) | The professor asked whether he can see the git | `github.com/Aadhar-Gupta-0/CompanyBrainLITE` (private: add him as a collaborator, or make it public) |

**Before you submit, two things only you can do:**

1. Open `tools/docs_content.py`, find the section *“My own contribution and
   verification”* at the very bottom and write, in your own words, what you
   reviewed, tested and learned. Then run `python tools/build_docs.py` to
   rebuild `AI_statement.pdf`.
2. Rebuild and self-test the ZIP: commit your change, then run
   `python tools/package_submission.py`. It packs the last commit, unzips it
   in a temporary folder and runs all tests there (the course says to check
   the ZIP works when unpacked — this does exactly that).

The ZIP already contains the sample documents and the 28 test questions, so
the professor can run everything with the same inputs you used (his request).

---

## 3. How to run it on any computer

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The browser opens at `http://localhost:8501`. Windows users can also
double-click `run_app.bat`. The professor asked whether the program takes the
path of a folder: **yes** — the sidebar has a *Folder path* box (or *Upload*),
and every command-line command takes the folder as its first argument.

---

## 4. Where the API key goes (optional)

**You do not need a key.** Without one, the offline agent answers. With a
free key, an AI model writes the answer instead.

1. Get a free key: <https://aistudio.google.com/apikey> → sign in with Google
   → *Create API key*. It starts with `AIza`.
2. In the app, open the **Ask** page → click **AI model · off** → switch on
   **Use an AI model** → paste the key into **API key**.
3. Ask a question. The label under the question says **Gemini** instead of
   *Offline agent*.

Other options: set it once as an environment variable (`GEMINI_API_KEY`), or
on the command line: `python -m brainlite ask sample_docs "…" --ai --key AIza…`.

The program recognises the company from the first letters of the key:
`AIza` Gemini (free), `gsk_` Groq (free), `sk-or-` OpenRouter (free models),
`sk-ant-` Claude (paid), `sk-` OpenAI (paid). If the key is wrong or the free
quota is used up, a note explains it and the offline agent answers — the app
never breaks.

**Never write your key into a file you commit.** Paste it in the app or use
an environment variable / hosting secret.

---

## 5. How it works inside — the pipeline

Every step lives in its own file in `brainlite/`:

| Step | File | What happens |
| --- | --- | --- |
| 1. Read | `loaders.py` | `pypdf` reads each PDF page; repeated headers/footers, page numbers and hyphenation are removed. Markdown is split at its headings. Unreadable files (scanned PDFs, empty files) are reported with a reason, not hidden. |
| 2. Split | `chunker.py` | Text becomes passages of about 120 words made of whole sentences, overlapping by about 30 words so no sentence is lost at a boundary. Stored in a pandas DataFrame (file, page, section, text). |
| 3. Cache | `storage.py` | The passage table is saved in `.brainlite_cache` with a *fingerprint* of the folder (file names, sizes, dates). Next start-up it is reused unless a file changed. |
| 4. Rank | `bm25.py`, `vector_rankers.py` | Three rankers score every passage: **BM25** (written by hand from the formula), **TF-IDF** cosine similarity and **LSA** (a compressed TF-IDF that also matches related words). |
| 5. Fuse | `fusion.py` | **Reciprocal Rank Fusion** merges the three ranked lists: each passage gets Σ weight / (60 + rank). This avoids comparing scores on different scales. |
| 6. Answer | `agent.py`, `answer.py` | The research agent (below). |
| 7. Show | `app.py`, `views/`, `cli.py` | The web app and the command line. Both only talk to one object, `CompanyBrain` in `brain.py`. |

### The offline research agent (`agent.py`)

1. **Plan** — split multi-part questions (“A and B”, “compare X and Y”,
   several sentences). A vague part like “how did we fix it” borrows the
   topic of the previous part.
2. **Search & reflect** — search each part, then measure *coverage*: how
   many of the question's important words the top passages contain. If
   coverage is low, add the most typical words of the best passages to the
   query (*pseudo-relevance feedback*) and search again.
3. **Merge** — combine the evidence of all searches with rank fusion.
4. **Answer** (`answer.py`) — score every sentence of the evidence by how
   much of the question it covers, prefer the expected kind of sentence (a
   date for *when*, a name for *who*, a number for *how many*), avoid
   repeating itself (*Maximal Marginal Relevance*) and cite every sentence.
   If nothing relevant exists it says so instead of guessing.

Every step is recorded and shown under **How the agent worked**.

### The optional AI mode

`providers.py` looks at the key and picks the provider. The model gets three
**tools** that call our own search engine (`llm_tools.py`):
`search_documents`, `read_passage`, `list_documents`. The model decides what
to search, reads what it needs and writes an answer citing passage ids; we
turn those ids into numbered citations. Gemini, Groq, OpenRouter and OpenAI
all speak the same “OpenAI chat” format, so one small client written with
Python's built-in `urllib` covers all of them (`openai_agent.py`); Claude
uses Anthropic's official library (`llm_agent.py`). Any error → the offline
agent answers.

### Measuring quality (`evaluation.py`)

`eval/sample_questions.csv` lists 28 questions with the file/page where the
answer is. **Recall@k** = share of questions whose right passage is in the
top k results; **MRR** = average of 1 / rank of the first right passage.
Result on the sample collection: Recall@3 = 100% (target was 75%),
Recall@1 = 82%, MRR = 0.91. The Evaluation page also compares each ranker
alone against the fusion, and tries four passage sizes.

---

## 6. How the web app is built

* **Streamlit** turns Python scripts into a web page. `app.py` sets up the
  top navigation, the sidebar (collection + Appearance) and runs the chosen
  page from `views/`. Streamlit re-runs the script on every click, so the
  index is kept in memory with `@st.cache_resource` (`ui.load_brain`).
* **Design**: `.streamlit/config.toml` defines the light and dark theme
  (system fonts — SF Pro on Mac, Segoe UI on Windows — one accent colour,
  hairline borders). `brainlite/style.css` styles the page headers, result
  rows, numbers and the answer. `ui.py` holds the shared building blocks
  (`page_header`, `stat_row`, `result_card`, `render_answer`…).
* **Light / Dark**: Streamlit remembers the theme in the browser. The
  Appearance switch writes that choice for every page and reloads, so
  widgets, tables and charts all switch together.
* **Charts** (`analytics.py`, `views/evaluation.py`) are drawn with
  **Altair**, which takes its colours from the theme.
* **Knowledge graph** (`knowledge_graph.py`, `graph_view.html`,
  `graph_view.py`): Python finds the names (runs of capitalised words; two
  capitalised words such as “Maya Chen” = a person), counts which document
  mentions which name and which names appear together, and sends that as
  JSON to a small canvas script written for this project in the style of the
  cIAo Atlas view: a turning sphere of points for the collection, columns for
  documents, people and topics, metallic lines, click-to-focus and an
  inspector panel. No external library, so it works offline.

---

## 7. Putting it online (hosting)

**Vercel will not work.** Vercel runs short-lived serverless functions and
static sites; Streamlit needs a Python server that stays running and keeps a
live connection (WebSocket) to each browser.

**Use Streamlit Community Cloud — it is free and made for exactly this:**

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. *Create app* → choose the repository `CompanyBrainLITE`, branch `main`,
   main file `app.py`. (A private repository works; Streamlit asks GitHub for
   permission.)
3. Optional, for the AI mode: *Advanced settings → Secrets* and add
   `GEMINI_API_KEY = "AIza…"`. The app copies hosted secrets into the
   environment automatically.
4. *Deploy*. After a minute you get a link like
   `https://companybrainlite.streamlit.app`.

Things to know about the hosted version:

* It runs on Streamlit's computer, so the *Folder path* box only sees the
  sample documents; visitors use **Upload** for their own files.
* If you add your Gemini key as a secret, **everyone with the link uses your
  free quota**. Leave the secret out and let visitors paste their own key, or
  keep the app private (Streamlit lets you restrict viewers by e-mail).
* The free tier puts the app to sleep after some days without visits; the
  first visitor then waits about 30 seconds.

Other hosts that run Python servers also work (Render, Railway, Hugging Face
Spaces with the Streamlit template). The command is always
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

---

## 8. Quality checks (what the rubric looks at)

* `python -m pytest` — 63 automatic tests (reading, splitting, BM25 checked
  against a hand calculation, fusion, search, agent, AI tool loops with fake
  replies, command line, charts, graph).
* `python tools/check_style.py` — PEP 8, a docstring on every function and
  class, no function longer than 30 lines (rubric: Style 25 + Structure 25).
* `python tools/package_submission.py` — builds the ZIP and tests it unpacked.

---

## 9. Questions the professor might ask you

* **Why three rankers?** BM25 is best when your words match the document's
  words; LSA helps when they don't (“vehicle” vs “bike”); fusion gets the
  best of both without tuning score scales.
* **Why passages instead of whole files?** So results point to the exact
  place, and long files don't win just because they are long.
* **What does b do in BM25?** It controls how much long passages are
  penalised (0 = not at all, 1 = fully; we use 0.75).
* **Why is BM25 alone slightly better at rank 1 here?** The test questions
  share many exact words with the documents; vector rankers help most when
  wording differs. With 28 questions, a one-question difference is noise.
* **Is the agent “really” an agent?** It plans, acts (searches), observes
  (coverage), decides to search again, and records every step — a
  plan-act-reflect loop. The AI mode is a tool-using LLM agent driving the
  same search tools.
* **What are the limits?** No OCR for scanned PDFs; English-only stemming;
  the offline agent quotes rather than rewrites; everything is in memory
  (fine for hundreds of files).
