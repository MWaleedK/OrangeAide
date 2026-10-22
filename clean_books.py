#!/usr/bin/env python3
"""Clean Project Gutenberg .txt books for language-model training.

Usage:
    python clean_books.py INPUT_DIR OUTPUT_DIR

Reads every .txt file in INPUT_DIR and writes a cleaned copy to OUTPUT_DIR.
The original files are never modified. A report at the end shows how much
text each rule removed, so you can see exactly what happened.
"""

import re
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------- settings
ASCII_PUNCTUATION = True  # False keeps curly quotes / em dashes as they are
DROP_NUMBER_HEAVY = True  # drop indexes, lists of figures, tables
NUMBER_HEAVY_RATIO = 0.15  # fraction of digits that marks a paragraph as such
NUMBER_HEAVY_MIN_LENGTH = 300
FRONT_WINDOW = 10  # how many opening paragraphs are checked
BACK_WINDOW = 60  # how many closing paragraphs are checked
MAX_BRACKET_LENGTH = 6000  # safety limit for [Illustration ...] removal

# ---------------------------------------------------------------- patterns
START_RE = re.compile(
    r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.{0,300}?\*\*\*",
    re.IGNORECASE | re.DOTALL,
)
END_RE = re.compile(
    r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", re.IGNORECASE
)
BRACKET_START_RE = re.compile(
    r"\[(?:Illustration|Transcriber|Note|Pg|Page|Footnote)", re.IGNORECASE
)
PAGE_BRACE_RE = re.compile(r"\{(?:\d+|pg)\}", re.IGNORECASE)
FOOTNOTE_ANCHOR_RE = re.compile(r"\[\d{1,3}\]")
DIVIDER_RE = re.compile(r"^[ \t\-_=*~.]{3,}$", re.MULTILINE)
BOX_LINE_RE = re.compile(r"^[ \t]*[+|][-=+| \t]*[+|]?[ \t]*$", re.MULTILINE)
ITALIC_RE = re.compile(r"_([^_]{1,300})_")
PAGE_NUMBER_RE = re.compile(r"^\d{1,4}$")
CONVERSION_JUNK_RE = re.compile(r"^(?:=>\s*)+$")

FRONT_DROP_RE = re.compile(
    r"^(?:Produced by|E-?text prepared by|Transcribed by|This e-?text|"
    r"Note: Project Gutenberg|Volumes? .{0,80}Project Gutenberg)"
    r"|Online Distributed Proofread|^\+[-=]{5,}",
    re.IGNORECASE,
)
NOTE_HEADING_RE = re.compile(
    r"^\W*(?:\(?e-?text\s+)?transcriber'?s?\s+notes?\W*$", re.IGNORECASE
)
NOTE_WORDS_RE = re.compile(
    r"corrected|typographical|original|spelling|hyphenation|italic|inconsistent|"
    r"underscore|preserved|transcriber|errors|punctuation|footnote|appended|"
    r"accentuation|printer",
    re.IGNORECASE,
)
BACK_CUT_RE = re.compile(
    r"^\W*(?:transcriber'?s?\s+notes?|typographical errors corrected|"
    r"end of (?:the )?project gutenberg)",
    re.IGNORECASE,
)
INDEX_HEADING_RE = re.compile(r"^\W*INDEX\W*$")
GUTENBERG_NOTE_RE = re.compile(
    r"Project Gutenberg|Distributed Proofread", re.IGNORECASE
)
NOTE_START_RE = re.compile(r"^\W*transcriber'?s?\s+notes?\b", re.IGNORECASE)

PUNCTUATION_MAP = {
    "\u201c": '"',
    "\u201d": '"',  # curly double quotes
    "\u2018": "'",
    "\u2019": "'",  # curly single quotes / apostrophe
    "\u2014": "--",
    "\u2013": "-",  # em dash, en dash
    "\u2026": "...",
    "\u00a0": " ",  # ellipsis, non-breaking space
}


# ------------------------------------------------------------------ helpers
def strip_gutenberg(text: str):
    note = []
    start = START_RE.search(text)
    if start:
        text = text[start.end() :]
    else:
        note.append("no START marker")

    end = END_RE.search(text)
    if end:
        text = text[: end.start()]
    else:
        note.append("no END marker")
    return text, ", ".join(note)


def remove_bracketed_tags(text: str) -> str:
    """Remove [Illustration ...] style tags, including nested brackets."""
    pieces, position = [], 0
    for match in BRACKET_START_RE.finditer(text):
        if match.start() < position:
            continue
        depth, end = 0, None
        limit = min(len(text), match.start() + MAX_BRACKET_LENGTH)
        for i in range(match.start(), limit):
            if text[i] == "[":
                depth += 1
            elif text[i] == "]":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            end = match.end()
        pieces.append(text[position : match.start()])
        pieces.append(" ")
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


def estimate_wrap_width(text: str) -> int:
    lengths = sorted(len(l.strip()) for l in text.split("\n") if l.strip())
    return lengths[int(0.9 * (len(lengths) - 1))] if lengths else 72


def is_verse(lines, wrap_width: int) -> bool:
    if len(lines) < 3:
        return False
    body = [len(line) for line in lines[:-1]]
    return sum(body) / len(body) < 0.7 * wrap_width


def digit_ratio(text: str) -> float:
    return sum(c.isdigit() for c in text) / max(1, len(text))


def drop_front_matter(paragraphs, stats):
    """Remove 'Produced by' lines and transcriber notes at the start."""
    kept, i = [], 0
    limit = min(FRONT_WINDOW, len(paragraphs))
    while i < len(paragraphs):
        p = paragraphs[i]
        in_window = i < limit

        if in_window and FRONT_DROP_RE.search(p):
            stats["front: produced-by / box / html-note"] += len(p)
            i += 1
            continue

        if (
            in_window
            and NOTE_START_RE.match(p)
            and not NOTE_HEADING_RE.match(p)
            and len(p) < 800
        ):
            stats["front: transcriber note"] += len(p)
            i += 1
            continue

        if in_window and NOTE_HEADING_RE.match(p):
            stats["front: transcriber note"] += len(p)
            i += 1
            taken = 0
            while (
                i < len(paragraphs)
                and taken < 6
                and NOTE_WORDS_RE.search(paragraphs[i])
                and len(paragraphs[i]) < 1500
            ):
                stats["front: transcriber note"] += len(paragraphs[i])
                i += 1
                taken += 1
            continue

        if in_window and p.startswith("[") and "]" not in p:
            # multi-paragraph bracketed note: [Every attempt ... ]
            j, dropped = i, 0
            while j < min(len(paragraphs), i + 4) and "]" not in paragraphs[j]:
                dropped += len(paragraphs[j])
                j += 1
            if (
                j < len(paragraphs)
                and "]" in paragraphs[j]
                and NOTE_WORDS_RE.search(" ".join(paragraphs[i : j + 1]))
            ):
                dropped += len(paragraphs[j])
                stats["front: transcriber note"] += dropped
                i = j + 1
                continue

        kept.append(p)
        i += 1
    return kept


def drop_back_matter(paragraphs, stats):
    n = len(paragraphs)
    cut = None
    for i in range(max(0, n - BACK_WINDOW), n):
        if BACK_CUT_RE.match(paragraphs[i]):
            cut = i
            break
    if cut is not None:
        stats["back: transcriber notes / end-of-gutenberg"] += sum(
            len(p) for p in paragraphs[cut:]
        )
        paragraphs = paragraphs[:cut]

    n = len(paragraphs)
    for i in range(int(n * 0.85), n):
        if INDEX_HEADING_RE.match(paragraphs[i]):
            stats["back: index"] += sum(len(p) for p in paragraphs[i:])
            return paragraphs[:i]
    return paragraphs


# ------------------------------------------------------------------ cleaning
def clean_text(raw: str, stats: Counter):
    text = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\f", "\n")

    text, note = strip_gutenberg(text)

    text = remove_bracketed_tags(text)
    text = PAGE_BRACE_RE.sub(" ", text)
    text = FOOTNOTE_ANCHOR_RE.sub("", text)
    text = DIVIDER_RE.sub("", text)

    # Gutenberg books are wrapped at roughly 60-80 characters. The floor of 70
    # stops a book that is almost all verse from fooling the estimate.
    wrap_width = max(estimate_wrap_width(text), 70)

    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue

        verse = is_verse(lines, wrap_width)
        lines = [re.sub(r"[ \t]+", " ", l) for l in lines]
        paragraph = ("\n" if verse else " ").join(lines)
        paragraph = ITALIC_RE.sub(r"\1", paragraph).replace("_", "")

        if ASCII_PUNCTUATION:
            for source, replacement in PUNCTUATION_MAP.items():
                paragraph = paragraph.replace(source, replacement)

        paragraph = paragraph.strip()

        if (
            not paragraph
            or PAGE_NUMBER_RE.match(paragraph)
            or CONVERSION_JUNK_RE.match(paragraph)
        ):
            continue

        paragraphs.append(paragraph)

    paragraphs = drop_front_matter(paragraphs, stats)
    paragraphs = drop_back_matter(paragraphs, stats)

    kept = []
    for p in paragraphs:
        if len(p) < 2500 and GUTENBERG_NOTE_RE.search(p):
            stats["notes mentioning Project Gutenberg"] += len(p)
        elif p.count("|") >= 4 or p.count("{") >= 4:
            stats["tables (| and { } cells)"] += len(p)
        else:
            kept.append(p)
    paragraphs = kept

    if DROP_NUMBER_HEAVY:
        kept = []
        for p in paragraphs:
            if (
                len(p) >= NUMBER_HEAVY_MIN_LENGTH
                and digit_ratio(p) >= NUMBER_HEAVY_RATIO
            ):
                stats["number-heavy (index / figure list / table)"] += len(p)
            else:
                kept.append(p)
        paragraphs = kept

    # Box borders such as "+-----+" can survive inside verse blocks.
    paragraphs = [BOX_LINE_RE.sub("", p).strip() for p in paragraphs]
    paragraphs = [p for p in paragraphs if p]

    return "\n\n".join(paragraphs) + "\n", note


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 1

    source, target = Path(sys.argv[1]), Path(sys.argv[2])

    if not source.is_dir():
        print(f"Input folder not found: {source}")
        return 1
    if source.resolve() == target.resolve():
        print("Output folder must be different from the input folder.")
        return 1

    files = sorted(source.glob("*.txt"))
    if not files:
        print(f"No .txt files in {source}")
        return 1

    target.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    total_before = total_after = 0

    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned, note = clean_text(raw, stats)
        (target / path.name).write_text(cleaned, encoding="utf-8", newline="\n")

        total_before += len(raw)
        total_after += len(cleaned)
        flag = f"   <-- {note}" if note else ""
        print(f"{path.name:70s} {len(raw):>10,} -> {len(cleaned):>10,}{flag}")

    print()
    print(
        f"{len(files)} files: {total_before:,} -> {total_after:,} characters "
        f"({100 * total_after / total_before:.0f}% kept)"
    )
    print("\nExtra text removed by the special rules (characters):")
    for rule, amount in stats.most_common():
        print(f"  {amount:>10,}  {rule}")
    print(f"\nCleaned copies written to: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Usage
# python clean_books.py raw_data data
