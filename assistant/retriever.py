"""Hybrid retriever combining BM25 lexical search and TF-IDF vector similarity."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import SectionChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:&[a-z0-9]+)?")

_STOPWORDS = frozenset({
    "a", "an", "am", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "get", "got", "had", "has",
    "have", "he", "her", "here", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "many", "may", "me", "more", "much", "my", "of", "on", "or",
    "our", "she", "should", "since", "so", "some", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "us",
    "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
})

_SYNONYMS: dict[str, str] = {
    "wifi": "internet",
    "broadband": "internet",
    "remote": "work from home",
    "remotely": "work from home",
    "resign": "notice period leaving",
    "resigning": "notice period leaving",
    "resignation": "notice period leaving",
    "quit": "notice period leaving",
    "ram": "memory laptop",
    "memory": "ram laptop",
    "vacation": "earned leave",
    "pto": "leave",
    "sick": "sick leave medical",
    "ill": "sick leave medical",
    "paycheck": "salary pay",
    "ctc": "salary cost to company",
    "insurance": "health cover insured",
    "insured": "insurance cover",
    "hospital": "health insurance medical",
    "meal": "food allowance meal",
    "dinner": "client meals",
    "cab": "taxi travel",
    "bike": "two-wheeler",
    "car": "car",
    "fired": "disciplinary termination",
    "bonus": "bonus referral joining",
    "appraisal": "performance review",
    "promotion": "performance review internal job",
    "yearly": "annual",
    "checkup": "check up",
    "purchase": "buy buying",
    "computer": "laptop",
    "abroad": "outside india",
    "overseas": "outside india",
    "foreign": "outside india",
    "slack": "chat message",
    "teams": "chat message",
    "pregnant": "maternity pregnancy",
    "pregnancy": "maternity",
    "baby": "maternity paternity birth child",
    "wedding": "marriage",
    "compliance": "mandatory training",
    "courses": "training learning",
    "finish": "complete",
    "early": "before advance",
    "loyalty": "long service awards",
    "transfer": "internal job moves",
    "doctor": "medical certificate health",
    "flu": "sick unwell ill",
    "fever": "sick unwell ill",
    "unwell": "sick ill",
    "goa": "another city",
    "chennai": "another city",
    "hyderabad": "another city",
    "kolkata": "another city",
    "payout": "paid out",
    "owe": "repay",
    "owes": "repay",
    "owing": "repay",
}

_NUMBER_WORDS: dict[str, str] = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "fifteen": "15",
    "thirty": "30",
}


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved handbook section with component and fused scores."""

    chunk: SectionChunk
    score: float
    bm25_score: float
    vector_score: float


def _light_stem(token: str) -> str:
    """Normalize common English suffixes so inflected words align across queries and docs."""
    if len(token) <= 4 or token.isdigit() or "&" in token:
        return token
    for suffix, repl in (
        ("ational", "ate"),
        ("isation", "ise"),
        ("ization", "ize"),
        ("lessness", ""),
        ("fulness", ""),
        ("ments", ""),
        ("ment", ""),
        ("ness", ""),
        ("ings", ""),
        ("ing", ""),
        ("ied", "y"),
        ("ies", "y"),
        ("ed", ""),
        ("es", ""),
        ("ly", ""),
        ("s", ""),
    ):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + repl
    return token


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase content terms, preserving abbreviations like F&F."""
    # Prevent interrogative phrases like "how long" from matching unrelated words like "long service".
    cleaned = re.sub(r"\bhow\s+long\b", "duration period", text.lower())
    tokens = _TOKEN_RE.findall(cleaned)
    return [t for t in tokens if (t not in _STOPWORDS and len(t) > 1) or t.isdigit()]


def tokenize_with_stems(text: str) -> list[str]:
    """Return content tokens plus light stems and digit equivalents for number words."""
    base = tokenize(text)
    out = list(base)
    for tok in base:
        stemmed = _light_stem(tok)
        if stemmed != tok:
            out.append(stemmed)
        # Preserve silent-e base forms for -ed verbs like promised -> promise, damaged -> damage.
        if len(tok) > 4 and tok.endswith("ed") and tok[-3] in "scvgz":
            out.append(tok[:-1])
        if tok in _NUMBER_WORDS:
            out.append(_NUMBER_WORDS[tok])
    return out


def expand_query(query: str, abbreviations: dict[str, str]) -> str:
    """Expand Appendix B abbreviations and common HR synonyms in a query."""
    extras: list[str] = []
    raw_tokens = _TOKEN_RE.findall(query.lower())
    for tok in raw_tokens:
        if tok in abbreviations:
            extras.append(abbreviations[tok])
        if tok in _SYNONYMS:
            extras.append(_SYNONYMS[tok])
    if not extras:
        return query
    return f"{query} {' '.join(extras)}"


def split_subqueries(question: str) -> list[str]:
    """Split two-part questions into sub-queries while preserving single-topic clauses."""
    parts = [
        p.strip()
        for p in re.split(
            r"\?\s+|;\s+|,\s+and\s+|,\s+plus\s+|\s+and\s+also\s+|\s+and\s+(?=(?:how|what|when|where|who|can|could|do|does|is|are|will|would|should)\b)",
            question,
            flags=re.IGNORECASE,
        )
        if p.strip()
    ]
    meaningful = [p for p in parts if len(tokenize(p)) >= 2]
    if len(meaningful) >= 2:
        return meaningful
    return [question]


class BM25Index:
    """Pure-Python BM25Okapi scorer with extra weight on section headers."""

    def __init__(self, chunks: list[SectionChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = []
        for chunk in chunks:
            # Weight the section's own title higher without letting sibling words in chapter headings bleed across sections.
            weighted_text = f"{chunk.label} {chunk.label} {chunk.body}"
            self.docs.append(tokenize_with_stems(weighted_text))

        self.n_docs = len(self.docs)
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in self.docs]
        self.doc_lens = [len(doc) for doc in self.docs]
        self.avg_len = sum(self.doc_lens) / self.n_docs if self.n_docs else 1.0

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        """Compute BM25 scores across all indexed documents."""
        if not self.n_docs or not query_tokens:
            return [0.0] * self.n_docs
        out: list[float] = []
        for counts, doc_len in zip(self.doc_freqs, self.doc_lens):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_len))
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * (tf * (self.k1 + 1.0)) / (tf + norm)
            out.append(score)
        return out


class TfidfVectorIndex:
    """Pure-Python sublinear TF-IDF cosine similarity over word n-grams and char 4-grams."""

    def __init__(self, chunks: list[SectionChunk]) -> None:
        self.n_docs = len(chunks)
        raw_features = [self._extract_features(f"{c.label}\n{c.body}") for c in chunks]

        df: Counter[str] = Counter()
        for feat_counts in raw_features:
            for feat in feat_counts:
                df[feat] += 1

        self.idf: dict[str, float] = {
            feat: math.log((1.0 + self.n_docs) / (1.0 + freq)) + 1.0
            for feat, freq in df.items()
        }
        self.doc_vectors: list[dict[str, float]] = [self._to_unit_vector(fc) for fc in raw_features]

    @staticmethod
    def _extract_features(text: str) -> Counter[str]:
        words = tokenize(text)
        counts: Counter[str] = Counter()
        for w in words:
            counts[f"w:{w}"] += 1.0
        for i in range(len(words) - 1):
            counts[f"b:{words[i]}_{words[i + 1]}"] += 0.8
        for w in words:
            padded = f"<{w}>"
            if len(padded) >= 4:
                for i in range(len(padded) - 3):
                    counts[f"c:{padded[i : i + 4]}"] += 0.35
        return counts

    def _to_unit_vector(self, feat_counts: Counter[str]) -> dict[str, float]:
        vec: dict[str, float] = {}
        sq_sum = 0.0
        for feat, tf in feat_counts.items():
            idf = self.idf.get(feat)
            if idf is None or tf <= 0.0:
                continue
            weight = (1.0 + math.log(tf)) * idf
            vec[feat] = weight
            sq_sum += weight * weight
        if sq_sum == 0.0:
            return {}
        inv_norm = 1.0 / math.sqrt(sq_sum)
        return {k: v * inv_norm for k, v in vec.items()}

    def scores(self, query_text: str) -> list[float]:
        """Compute cosine similarity between the query and each document vector."""
        if not self.n_docs:
            return []
        q_vec = self._to_unit_vector(self._extract_features(query_text))
        if not q_vec:
            return [0.0] * self.n_docs
        sims: list[float] = []
        for d_vec in self.doc_vectors:
            if len(q_vec) <= len(d_vec):
                dot = sum(w * d_vec.get(k, 0.0) for k, w in q_vec.items())
            else:
                dot = sum(w * q_vec.get(k, 0.0) for k, w in d_vec.items())
            sims.append(dot)
        return sims


class HybridRetriever:
    """Retrieves active handbook sections using BM25 + TF-IDF (word + char) fusion."""

    def __init__(
        self,
        chunks: list[SectionChunk],
        abbreviations: dict[str, str] | None = None,
        include_superseded: bool = False,
        bm25_weight: float = 0.55,
    ) -> None:
        self.chunks = [c for c in chunks if include_superseded or not c.is_superseded]
        self.abbreviations = abbreviations or {}
        self.bm25_weight = bm25_weight
        self.vector_weight = 1.0 - bm25_weight

        self._bm25 = BM25Index(self.chunks)
        self._vector = TfidfVectorIndex(self.chunks)

    @staticmethod
    def _normalize(raw: list[float]) -> list[float]:
        if not raw:
            return []
        peak = max(raw)
        if peak <= 0.0:
            return [0.0] * len(raw)
        return [s / peak for s in raw]

    def _score_single(self, query: str, mode: str = "hybrid") -> list[RetrievalResult]:
        expanded = expand_query(query, self.abbreviations)
        q_tokens = set(tokenize_with_stems(expanded))
        raw_q_tokens = set(tokenize_with_stems(query))
        bm25_raw = self._bm25.scores(tokenize_with_stems(expanded))
        vec_raw = self._vector.scores(expanded)

        bm25_norm = self._normalize(bm25_raw)
        vec_norm = self._normalize(vec_raw)

        results: list[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            b_raw = bm25_raw[idx]
            v_raw = vec_raw[idx]
            if mode == "bm25":
                fused = b_raw
            elif mode == "vector":
                fused = v_raw
            else:
                title_tokens = set(tokenize(chunk.title))
                title_boost = 0.0
                if title_tokens and q_tokens:
                    # Reward queries that closely match the section's own title.
                    title_cov = len(title_tokens & raw_q_tokens) / len(title_tokens)
                    if title_cov > 0:
                        title_boost = 0.25 * title_cov
                fused = self.bm25_weight * bm25_norm[idx] + self.vector_weight * vec_norm[idx] + title_boost
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=fused,
                    bm25_score=b_raw,
                    vector_score=v_raw,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def search(self, question: str, top_k: int = 5, mode: str = "hybrid") -> list[RetrievalResult]:
        """Search active handbook sections, handling single and multi-part questions."""
        if not self.chunks or not question.strip():
            return []

        subqueries = split_subqueries(question)
        if len(subqueries) == 1:
            return self._score_single(question, mode=mode)[:top_k]

        per_part_lists = [self._score_single(sub, mode=mode) for sub in subqueries]
        full_list = self._score_single(question, mode=mode)

        merged: list[RetrievalResult] = []
        seen: set[str] = set()
        for part_results in per_part_lists:
            for item in part_results[:1]:
                if item.chunk.section_id not in seen:
                    seen.add(item.chunk.section_id)
                    merged.append(item)

        for item in full_list:
            if len(merged) >= top_k:
                break
            if item.chunk.section_id not in seen:
                seen.add(item.chunk.section_id)
                merged.append(item)
        return merged[:top_k]
