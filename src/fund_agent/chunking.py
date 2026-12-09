"""Chunking strategies for fund documents.

Two strategies, so their trade-off can be compared in the evaluation:
- fixed:   equal-size windows of words with overlap. Simple and predictable, but can cut a section in half.
- section: split at document headings first, then cap very long sections. Keeps context
           (a number stays together with the heading that explains it), at the cost of uneven chunk sizes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Headings typical for fund documents (KIID / KID, factsheets). Matched case-insensitively at line start.
KNOWN_HEADINGS = [
    "objectives and investment policy", "objective", "investment policy", "risk and reward profile",
    "risk indicator", "charges", "ongoing charges", "past performance", "performance", "practical information",
    "what is this product", "what are the risks", "what are the costs", "how long should i hold it",
    "fund facts", "portfolio", "top holdings", "sector allocation", "key facts",
]
HEADING_RE = re.compile(r"^\s*(" + "|".join(re.escape(h) for h in KNOWN_HEADINGS) + r")\b.{0,60}$", re.IGNORECASE)


@dataclass
class Chunk:
    section: str
    text: str
    n_words: int


def clean_text(text: str) -> str:
    """Join words broken by a hyphen at line end, drop repeated spaces, keep line breaks (needed for headings)."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def is_heading(line: str) -> bool:
    """A known fund-document heading, or a short line in capitals (e.g. 'RISK AND REWARD PROFILE')."""
    s = line.strip()
    # Headings are short labels: no numbers, no full stop. This keeps body lines such as
    # "Ongoing charges 0.20%." in the text even though they start with a heading word.
    if not s or len(s) > 80 or len(s.split()) > 8 or any(c.isdigit() for c in s) or s.endswith("."):
        return False
    if HEADING_RE.match(s):
        return True
    letters = [c for c in s if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters) and len(s.split()) <= 8


def fixed_chunks(text: str, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Windows of `size` words; each starts `size - overlap` words after the previous one."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    out, step = [], size - overlap
    for start in range(0, max(len(words), 1), step):
        part = words[start:start + size]
        if part:
            out.append(Chunk(section="", text=" ".join(part), n_words=len(part)))
        if start + size >= len(words):
            break
    return out


def section_chunks(text: str, max_words: int = 300, overlap: int = 40) -> list[Chunk]:
    """Split at headings; each chunk starts with its heading so the context travels with the text.
    Sections longer than `max_words` are split again with fixed windows."""
    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for line in text.splitlines():
        if is_heading(line):
            sections.append((line.strip().rstrip(":"), []))
        else:
            sections[-1][1].append(line)
    out = []
    for heading, lines in sections:
        body = " ".join(" ".join(lines).split())
        if not body:
            continue
        pieces = fixed_chunks(body, max_words, overlap) if len(body.split()) > max_words else [
            Chunk("", body, len(body.split()))]
        for p in pieces:
            txt = f"{heading}: {p.text}"
            out.append(Chunk(section=heading, text=txt, n_words=len(txt.split())))
    return out


STRATEGIES = {"fixed": fixed_chunks, "section": section_chunks}
