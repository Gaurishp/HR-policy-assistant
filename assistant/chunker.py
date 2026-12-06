"""Parse the Markdown HR handbook into section-level chunks and abbreviations."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAPTER_RE = re.compile(r"^##\s+(.+?)\s*$")
_SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
_ABBR_RE = re.compile(r"^-\s+([A-Za-z0-9&/]+)\s*:\s*(.+?)(?:\s*\([^)]*\))?\.?\s*$")


@dataclass(frozen=True)
class SectionChunk:
    """One handbook section with its chapter context and active/superseded flag."""

    section_id: str
    title: str
    chapter: str
    body: str
    is_superseded: bool = False

    @property
    def label(self) -> str:
        """Canonical section label such as '4.2 Earned leave'."""
        return f"{self.section_id} {self.title}"

    @property
    def full_text(self) -> str:
        """Combined chapter, section header, and body text for indexing/prompting."""
        return f"[{self.chapter}] {self.label}\n{self.body}".strip()


def _parse_abbreviations(body: str) -> dict[str, str]:
    """Extract short-form -> full-form mappings from Appendix B."""
    mapping: dict[str, str] = {}
    for line in body.splitlines():
        match = _ABBR_RE.match(line.strip())
        if not match:
            continue
        abbr = match.group(1).strip()
        meaning = match.group(2).split(",", 1)[0].strip()
        if abbr and meaning:
            mapping[abbr.lower()] = meaning.lower()
    return mapping


def parse_handbook(markdown_text: str) -> tuple[list[SectionChunk], dict[str, str]]:
    """Split handbook Markdown by `### <id> <title>` headings.

    Preserves Markdown tables and worked examples inside their parent section.
    Marks Appendix A sections (`A.*` or chapters mentioning 'superseded') as superseded.
    Returns `(chunks, abbreviations)`.
    """
    chunks: list[SectionChunk] = []
    abbreviations: dict[str, str] = {}

    current_chapter = "General"
    current_id: str | None = None
    current_title = ""
    current_lines: list[str] = []

    def flush() -> None:
        if current_id is None:
            return
        body = "\n".join(current_lines).strip()
        superseded = (
            current_id.startswith("A.")
            or "superseded" in current_chapter.lower()
            or "superseded" in current_title.lower()
        )
        if current_id.startswith("B."):
            abbreviations.update(_parse_abbreviations(body))
        chunks.append(
            SectionChunk(
                section_id=current_id,
                title=current_title,
                chapter=current_chapter,
                body=body,
                is_superseded=superseded,
            )
        )

    for line in markdown_text.splitlines():
        sec_match = _SECTION_RE.match(line)
        if sec_match:
            flush()
            current_id = sec_match.group(1).strip()
            current_title = sec_match.group(2).strip()
            current_lines = []
            continue

        chap_match = _CHAPTER_RE.match(line)
        if chap_match:
            flush()
            current_id = None
            current_title = ""
            current_lines = []
            current_chapter = chap_match.group(1).strip()
            continue

        if current_id is not None:
            current_lines.append(line)

    flush()
    return chunks, abbreviations
