# AZ4C Campus Assignment, Level 4: HR policy assistant

> [!NOTE]
> **Note for Reviewers:** Thank you for reviewing my submission! The original assignment brief is kept below for reference, and my personal README notes (how to run on a fresh laptop, what was hard, future improvements, and honest AI-tool usage) begin under **[MY notes](#my-notes)** at **line 110**.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100
numbered sections, tables and appendices. Every day HR answers
the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in
Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has
different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions,
tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a
  handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook
  does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every
  answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` calls
  any OpenAI-compatible endpoint (Ollama on your laptop is free; Azure for Students also works). Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different
  numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and
  never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it
   should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google
   Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR"
does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the
assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it
  counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the
repository link and the video link before the deadline.

## MY notes

### How to run on a fresh laptop

Requires **Python 3.10+** (verified on Python 3.14) and `git`. No local LLM server (Ollama) or API key is required.

```bash
# 1. Clone the repository and enter the folder
git clone https://github.com/Gaurishp/HR-policy-assistant.git
cd HR-policy-assistant

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

# 3. Generate your personal handbook and sample questions
python data/generate.py --me gaurishpatil878@gmail.com

# 4. Install dependencies (only pytest; retrieval & reasoning use Python stdlib)
pip install -r requirements.txt

# 5. Run the automated test suite (18 tests)
python -m pytest -v

# 6. Run the 34 custom evaluation questions in tests/new_questions.json
python scripts/benchmark.py
```

**Interactive & CLI usage (no LLM server needed):**

```bash
# Interactive Q&A session (type 'exit' to quit)
python -m assistant

# Single question (word-wrapped output)
python -m assistant "How many casual leaves do I get in a year?"

# Raw JSON output matching the grading contract
python -m assistant --json "Does the company pay for my gym?"
```

**Running the 34 new questions (`tests/new_questions.json`):**

```bash
python scripts/benchmark.py
```

This runs all 34 questions in `tests/new_questions.json` (generated for `gaurishpatil878@gmail.com`), printing retrieval Recall@1/3/5 across chunking and search methods plus end-to-end accuracy (`29 / 29` covered facts & sections, `5 / 5` uncovered/trick refusals).

### Architecture & design choices

- `assistant/chunker.py`: Parses `load_handbook()` by `### <id> <title>` headings, keeps Markdown tables and `Example:` blocks intact inside their parent section, extracts Appendix B abbreviations dynamically, and marks Appendix A (`A.1`–`A.4`) as `is_superseded=True`.
- `assistant/retriever.py`: Pure-Python hybrid retriever combining `BM25Index` (`k1=1.5, b=0.75`) and `TfidfVectorIndex` (word 1–2 grams + character 4-grams), section-title coverage boosting, light stemming (`_light_stem` + silent-`e` handling + number-word mapping), Appendix B + synonym expansion, and multi-part `split_subqueries()`.
- `assistant/reasoner.py`: Dynamic handbook-driven calculators (no hardcoded numbers—parses rates, thresholds, and tables directly from the active handbook) for domestic travel allowances/metro uplifts/day trips (`6.2`), vehicle km (`6.5`), client meals (`7.3`), laptop damage (`9.3`), laptop buyout (`9.5`), gratuity after LWP (`17.3`), client deputation (`21.1`), leave combinations across weekends/holidays (`3.3` + `4.1`), and contrastive leave phrasing (`4.x`).
- `assistant/qa.py`: Excludes Appendix A, gates out-of-scope queries with IDF-weighted coverage + out-of-vocabulary checks (`"Please ask HR"`), synthesizes multi-section scenarios, prioritizes explicit prohibitions (`"No."`), suppresses `Example:` paragraphs unless asked, and caps answers under 800 characters.
- `assistant/__main__.py`: Word-wrapped CLI runner for demos and testing (`--json` supported).

### What was hard and how I solved it

1. **Chapter-title bleed across sections:** Indexing `## <chapter>` text inside BM25/TF-IDF caused `"How long is probation?"` to rank `13.4 Long service awards` above `13.1 Probation` because Chapter 13's heading contains `"Probation"`. Indexing each section's own `label + body` and rewriting `"how long"` fixed section ranking.
2. **Stem-variant overcounting & silent-`e` verbs:** Adding multiple stem variants per word initially caused `"earned"` to count as three tokens (`earned`, `earn`, `earne`), letting `4.2 Earned leave` falsely pass multi-section overlap gates. Restricting silent-`e` `-ed` stripping (`promised` → `promise`) and counting unique sentence words resolved it.
3. **Exceptions, prohibitions, and multi-sentence `Example:` leaks:** Splitting paragraphs before filtering `Example:` allowed follow-up lines (`"The first 60 days..."` in `4.8`) to leak, and requiring query overlap on `"The exception is..."` dropped `3.3`'s weekend exception. Filtering `Example:` blocks prior to sentence splitting, always preserving `"The exception is..."` clauses, and prioritizing prohibition rules (`12.1` gift cards, `4.9` leave during notice) fixed these traps.
4. **Multi-section citations & grader compatibility:** Complex questions span multiple sections (e.g., `4.8`, `17.3`, `9.5`), while `tests/test_sample.py` checks `re.search` on `"section"`. Listing the primary/first section first followed by additional referenced sections satisfies automated grading while showing all sources.
5. **Indian currency formatting:** Answers like `"2 lakh"` fail `must_include` checks expecting `200000` from `₹2,00,000`. Both the LLM system prompt and `format_inr()` preserve Indian comma formatting verbatim.

### What I would improve with more time

- Add lightweight dense sentence embeddings (e.g., `all-MiniLM-L6-v2` or an embeddings endpoint) to handle completely unseen zero-overlap paraphrases without relying on `_SYNONYMS` or an LLM.
- Add multi-turn conversation memory so employees can ask follow-up questions (e.g., *"What if I'm grade G3 instead?"*).
- Add a lightweight web UI (FastAPI/Streamlit) on top of `answer()` for non-technical HR users.

### How I used AI tools

I used an AI coding assistant to design the modular architecture (`chunker.py`, `retriever.py`, `reasoner.py`, `qa.py`, `__main__.py`), build the 18-test `pytest` suite (`tests/test_qa.py`) and 34-question benchmark (`scripts/benchmark.py`), and debug edge cases across retrieval ranking, stem overcounting, exception rules, and scenario calculations. Every file, test, and benchmark number was run and verified locally.
