"""Benchmark script to compare chunking and retrieval strategies on tests/new_questions.json."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant import answer
from assistant.chunker import SectionChunk, parse_handbook
from assistant.qa import load_handbook
from assistant.retriever import HybridRetriever


def simple(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def fixed_word_chunks(markdown_text: str, size: int = 120, overlap: int = 30) -> list[SectionChunk]:
    """Fixed-size word chunking baseline for RESEARCH.md comparison."""
    words = markdown_text.split()
    out: list[SectionChunk] = []
    step = max(1, size - overlap)
    sec_re = re.compile(r"\b(\d+\.\d+)\b")
    for idx, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start : start + size])
        found = sec_re.search(piece)
        sid = found.group(1) if found else f"chunk-{idx}"
        out.append(SectionChunk(section_id=sid, title="Fixed", chapter="Fixed", body=piece, is_superseded=False))
    return out


def eval_retrieval(eval_items: list[dict]) -> None:
    text = load_handbook()
    chunks, abbrs = parse_handbook(text)
    covered = [item for item in eval_items if item["section"] is not None]

    retriever_sec = HybridRetriever(chunks, abbrs, include_superseded=False)
    fixed_chunks = fixed_word_chunks(text, size=120, overlap=30)
    retriever_fixed = HybridRetriever(fixed_chunks, abbrs, include_superseded=True)

    print("=== Retrieval Recall on Covered Questions (n={}) ===".format(len(covered)))
    for label, retr, mode in [
        ("Fixed-size 120w (overlap 30) + Hybrid", retriever_fixed, "hybrid"),
        ("Section chunks + BM25 only", retriever_sec, "bm25"),
        ("Section chunks + TF-IDF Vector only", retriever_sec, "vector"),
        ("Section chunks + Hybrid (BM25+Vector)", retriever_sec, "hybrid"),
    ]:
        r1 = r3 = r5 = 0
        misses = []
        for item in covered:
            res = retr.search(item["question"], top_k=5, mode=mode)
            ids = [r.chunk.section_id for r in res]
            target = item["section"]
            if ids[:1] == [target]:
                r1 += 1
            if target in ids[:3]:
                r3 += 1
            if target in ids[:5]:
                r5 += 1
            else:
                misses.append((item["id"], target, ids[:3]))
        print(f"{label:40s} | R@1: {r1}/{len(covered)} | R@3: {r3}/{len(covered)} | R@5: {r5}/{len(covered)}")
        if misses:
            print(f"   Misses@5: {misses}")


def eval_end_to_end(eval_items: list[dict]) -> None:
    right_fact = 0
    right_section = 0
    covered_total = 0
    not_covered_total = 0
    not_covered_refused = 0
    false_refusals = 0
    errors = []

    for item in eval_items:
        got = answer(item["question"])
        ans_norm = simple(got["answer"])
        if item["section"] is None:
            not_covered_total += 1
            if got["section"] is None and "ask hr" in ans_norm:
                not_covered_refused += 1
            else:
                errors.append((item["id"], item["question"], "wanted ask HR", got))
        else:
            covered_total += 1
            if got["section"] is None and "ask hr" in ans_norm:
                false_refusals += 1
            sec_match = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
            sec_ok = bool(sec_match and sec_match.group(1) == item["section"])
            facts_ok = all(re.search(rf"\b{re.escape(f)}\b", ans_norm) for f in item["must_include"])
            if sec_ok:
                right_section += 1
            if facts_ok:
                right_fact += 1
            if not (sec_ok and facts_ok):
                errors.append((item["id"], item["question"], f"want {item['section']} {item['must_include']}", got))

    print("\n=== End-to-End QA Evaluation (n={}) ===".format(len(eval_items)))
    print(f"Covered questions       : {covered_total}")
    print(f"Right fact              : {right_fact} / {covered_total}")
    print(f"Right section           : {right_section} / {covered_total}")
    print(f"Not covered -> ask HR   : {not_covered_refused} / {not_covered_total}")
    print(f"False refusals (covered): {false_refusals} / {covered_total}")
    if errors:
        print("\nErrors:")
        for e in errors:
            print(" ", e)


if __name__ == "__main__":
    items = json.loads((ROOT / "tests" / "new_questions.json").read_text(encoding="utf-8"))
    eval_retrieval(items)
    eval_end_to_end(items)
