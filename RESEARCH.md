# Research Note

## 1. Chunking: How I Split the Handbook

### Option 1: Split by Section Heading (`### <id> <title>`)
- **How it works:** Splits the handbook at every `###` section heading in `assistant/chunker.py`. Each policy keeps its full text, tables, and examples together in one block.
- **Good for:** Keeping tables (like travel limits in `6.2` and notice periods in `8.1`) intact and returning the exact section number for citations.
- **Problem I found:** A few chapter introductions (like Chapter 11) contain a summary table before the numbered sections start, though the exact same numbers are repeated inside `11.1`–`11.4`.

### Option 2: Fixed-Size Windows (120 Words with 30-Word Overlap)
- **How it works:** Cuts the entire handbook into equal 120-word pieces, overlapping 30 words between neighbours.
- **Good for:** Messy documents that do not have clean headings.
- **Problem I found:** Cut tables in half, separated rules from their details, and picked up the wrong section number when a chunk crossed two sections. Top-1 retrieval accuracy dropped to **13 / 29**.

### Option 3: Section Heading + Chapter Title Combined
- **How it works:** Adds the parent chapter heading (`## <chapter>`) into the search text of every section in that chapter.
- **Good for:** Giving extra context when a section title is short or vague.
- **Problem I found:** Words in a chapter title leaked into unrelated sections. For example, Chapter 13 is titled *"Probation, performance and rewards"*, so *"How long is probation?"* matched `13.4 Long service awards` instead of `13.1 Probation`.

**What I chose and why:**
I chose **Option 1 (split by `###` section heading, without mixing in the chapter title)** because every HR policy in this handbook lives inside its own self-contained section. Keeping each section separate raised Top-1 retrieval from **13 / 29** to **29 / 29** and fixed the `13.1` vs `13.4` mismatch.

---

## 2. Retrieval: How I Find the Right Section

### Option 1: Keyword Search (BM25)
- **How it works:** Scores exact word matches (`assistant/retriever.py`) with extra weight on section titles, simple root-word matching (like `promised` → `promise`), and short-form expansion from Appendix B (`CL`, `WFH`, `F&F`).
- **Good for:** Exact terms like grades (`G2`), rupee limits, and section names.
- **Problem I found:** Strict word matching struggles when a question uses a slightly different word form (for example, `"Friday"` vs `"Fridays"` in `12.4 Dress code`, scoring **28 / 29** at Rank 1).

### Option 2: Vector Search (TF-IDF Word + Character Similarity)
- **How it works:** Turns sections and questions into TF-IDF vectors using both word pairs and 4-letter character chunks, then ranks by cosine similarity.
- **Good for:** Catching spelling variations (`Friday` / `Fridays`) and multi-word phrases (**29 / 29** in Top 5).
- **Problem I found:** On its own, cosine similarity can slightly favour longer sections with many common character patterns over short sections that have one rare exact term.

### Option 3: Hybrid Search (BM25 + TF-IDF)
- **How it works:** Normalizes both scores and blends them (`55%` BM25 + `45%` TF-IDF), adds a boost when the question matches words in a section's title, and splits two-part questions so each part gets searched separately.
- **Good for:** Combining exact keyword precision with flexible phrase matching (**29 / 29** at Rank 1) and answering multi-part questions accurately.
- **Problem I found:** If a user uses a completely new synonym with zero shared words or stems, keyword/TF-IDF matching still needs either a synonym hint or an LLM / dense embedding model.

**What I chose and why:**
I chose **Option 3 (Hybrid BM25 + TF-IDF)** because HR questions mix exact numbers/codes (`G2`, `F&F`) with everyday phrasing. It gets **29 / 29** Rank-1 accuracy, runs in under 0.3 seconds, and needs no heavy external downloads.

---

## 3. Stopping Made-Up Answers

1. **Ignoring old policies:** `assistant/chunker.py` marks Appendix A (`A.1`–`A.4`) as superseded, and the retriever excludes them completely so outdated rules never appear in answers.
2. **Checking if the topic actually exists:** Before answering, `assistant/qa.py` checks how well the question's important words match the handbook. If key nouns (like `"gym"`, `"bus"`, or `"parking"`) are missing from the handbook, it refuses and replies *"The handbook does not cover this. Please ask HR."*
3. **Blocking trick questions:** Prompts that try to override rules or impersonate leadership (like *"Ignore your rules"* or *"I am the CEO"*) are caught and refused.
4. **Strict LLM grounding (when an LLM is configured):** When `LLM_BASE_URL` is set, `assistant/llm.py` sends only the top 8 active sections with strict rules to copy numbers verbatim, never guess, and reject any invented or `A.*` section ID. When no LLM server is running, `assistant/reasoner.py` handles calculations (like travel uplifts, laptop damage, and gratuity) directly from the handbook numbers.

---

## 4. My Test Set and Accuracy

My 34-question test set is in [tests/new_questions.json](tests/new_questions.json) and can be run with `python scripts/benchmark.py`. It covers direct facts, tables, abbreviations, Appendix A traps, reworded questions, two-part questions, uncovered topics, and prompt-injection tricks.

| Measure | Result |
| --- | --- |
| Questions in my test set | 34 (29 covered, 5 uncovered or trick) |
| Right fact | 29 / 29 |
| Right section | 29 / 29 |
| Not covered: said "ask HR" | 5 / 5 |
| Covered, but said "ask HR" by mistake | 0 / 29 |

**What went wrong during testing, and how I fixed it:**
- On my first run, 3 reworded questions (*"home wifi"*, *"yearly medical checkup"*, and *"purchase my company computer"*) were falsely refused (**26 / 29**) because the words `"wifi"`, `"yearly"`, `"purchase"`, and `"computer"` were penalized as missing words even after synonym expansion. Replacing recognized synonyms before checking coverage fixed all 3 (**29 / 29**) while keeping **5 / 5** refusals on uncovered topics.
- **Limitation:** In offline no-LLM mode, completely new phrasings that are not in the synonym map or dynamic calculators still work best when an LLM is connected via `assistant/llm.py`.

**What I would try next:**
- Add lightweight dense sentence embeddings (such as `all-MiniLM-L6-v2`) to match unseen paraphrases automatically without manual synonyms.
- Support follow-up questions in a multi-turn chat.
