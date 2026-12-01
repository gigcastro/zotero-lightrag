"""A paper's numbered reference list, read from its PDF with pdftotext.

LightRAG's chunks rarely keep the bibliography, so a name such as "Reference [8]"
or "Paper [93]" cannot be resolved from the graph: this reads the entry from the
Zotero attachment instead.

    python tools/graph-repair/bibliography.py paper.pdf 8 93
"""

from __future__ import annotations

import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

# The last "References" / "Bibliography" heading starts the list.
# IEEE papers set it in small capitals, which pdftotext prints as "R EFERENCES".
HEADING_RE = re.compile(
    r"(?im)^\s*(?:[IVX]+\.\s*|\d+\.?\s*)?(?:r\s?eferences|b\s?ibliography|literature cited|works cited)\s*$"
)
# "[8] C. Forster, ..." or "8. Forster C, ..." at the start of a line.
ENTRY_RE = re.compile(r"(?m)^\s*(?:\[(?P<b>\d{1,3})\]|(?P<d>\d{1,3})\.)\s+(?=\S)")
ENTRY_TEXT = 320


def pdf_text(pdf: Path, layout: bool = False) -> str:
    command = ["pdftotext", "-enc", "UTF-8", *(["-layout"] if layout else []), str(pdf), "-"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    return result.stdout if result.returncode == 0 else ""


@lru_cache(maxsize=64)
def references(pdf: str) -> dict[str, str]:
    """Number -> entry text (shortened). Empty when no numbered list is found.

    Reading order first, which keeps two-column IEEE lists apart; then the
    physical layout, for lists (MDPI) whose numbers pdftotext otherwise
    prints in a block of their own before the entries."""
    best: dict[str, str] = {}
    for layout in (False, True):
        found = _parse(pdf_text(Path(pdf), layout))
        if len(found) > len(best):
            best = found
    return best


def _parse(text: str) -> dict[str, str]:
    headings = list(HEADING_RE.finditer(text))
    if not headings:
        return {}
    tail = text[headings[-1].end():]
    entries: dict[str, str] = {}
    marks = list(ENTRY_RE.finditer(tail))
    expected = 1
    for i, m in enumerate(marks):
        num = int(m["b"] or m["d"])
        # Keep the list in order: a numbered line in the middle of an entry
        # (a page number, "12. Workshop") must not start a new one. Allow a
        # small gap for an entry pdftotext garbled.
        if not expected <= num <= expected + 2:
            continue
        end = next((n.start() for n in marks[i + 1:] if num < int(n["b"] or n["d"]) <= num + 3), len(tail))
        entry = " ".join(tail[m.end():end].split())
        if len(entry) >= 15:  # an empty number from a block of numbers is not an entry
            entries[str(num)] = entry[:ENTRY_TEXT]
            expected = num + 1
    return entries


def numbers_in(name: str) -> list[str]:
    """Citation numbers in an entity name: "Reference [8, Lemma V.3]" -> ["8"]."""
    found = []
    for group in re.findall(r"\[([0-9,\s–-]+)", name) or re.findall(r"\b(?:refs?|references?)\.?\s*(\d+)", name, re.I):
        for part in re.split(r"[,\s]+", group.strip()):
            if "–" in part or "-" in part:
                a, b = re.split(r"[–-]", part)[:2]
                if a.isdigit() and b.isdigit() and int(b) - int(a) < 10:
                    found += [str(n) for n in range(int(a), int(b) + 1)]
            elif part.isdigit():
                found.append(part)
    return found


if __name__ == "__main__":
    refs = references(sys.argv[1])
    print(f"{len(refs)} entries")
    for n in sys.argv[2:]:
        print(f"[{n}] {refs.get(n, '(not found)')}")
