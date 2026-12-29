"""Build the training corpus from five Sherlock Holmes books.

Downloads the plain-text editions from Project Gutenberg, removes the
header, footer and front matter, and normalizes the text to a small
ASCII character set. The prepared files are committed, so this script
is only needed to rebuild them.

Usage: python -m attention_lab.prepare_data
"""

import re
import unicodedata
from pathlib import Path
from urllib import request

DATA = Path(__file__).resolve().parent.parent / "data"

# (ebook number, title, year, text that opens the body of the book)
TRAIN_BOOKS = [
    (1661, "The Adventures of Sherlock Holmes", 1892, "I. A SCANDAL IN BOHEMIA"),
    (834, "The Memoirs of Sherlock Holmes", 1894, "\nI. Silver Blaze"),
    (108, "The Return of Sherlock Holmes", 1905, "THE ADVENTURE OF THE EMPTY HOUSE"),
    (2350, "His Last Bow", 1917, None),
]
VAL_BOOKS = [
    (2852, "The Hound of the Baskervilles", 1902, None),
]

REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2014": " - ", "\u2013": " - ", "--": " - ",
    "\u00e6": "ae", "\u0153": "oe", "\u00c6": "Ae", "\u0152": "Oe",
    "\u00a3": "", "&": "and", "_": "", "[": "(", "]": ")",
}
ALLOWED = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,;:!?'\"-()"
)


def fetch(number):
    raw = DATA / "raw" / f"{number}.txt"
    if not raw.exists():
        raw.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt"
        req = request.Request(url, headers={"User-Agent": "attention-lab"})
        with request.urlopen(req, timeout=60) as resp:
            raw.write_bytes(resp.read())
    return raw.read_text(encoding="utf-8-sig").replace("\r\n", "\n")


def body(text, start):
    """Return the book text without the distributor's header and footer."""
    begin = re.search(r"\*\*\* ?START OF.*\*\*\*", text).end()
    end = re.search(r"\*\*\* ?END OF.*\*\*\*", text).start()
    text = text[begin:end]
    if start is None:
        # Skip the table of contents: it ends at the first run of 3+ blank lines after it.
        contents = text.index("Contents")
        gap = re.search(r"\S\s*\n(?:[ \t]*\n){3,}", text[contents + 20:])
        text = text[contents + 20 + gap.end():]
    else:
        text = text[text.index(start):]
    text = re.sub(r"\[Illustration[^\]]*\]", "", text)
    return re.sub(r"\s*THE END\s*$", "", text)


def normalize(text):
    for old, new in REPLACEMENTS.items():
        text = text.replace(old, new)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if c in ALLOWED)
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        line = " ".join(block.split())
        line = re.sub(r" -( -)+", " -", line)
        line = re.sub(r""" - (["'])(?=\s|$)""", r" -\1", line)
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs) + "\n"


def build(books):
    return "".join(normalize(body(fetch(n), start)) for n, _, _, start in books)


def main():
    for name, books in (("train", TRAIN_BOOKS), ("val", VAL_BOOKS)):
        text = build(books)
        assert "gutenberg" not in text.lower()
        (DATA / f"{name}.txt").write_text(text, encoding="ascii")
        print(f"{name}: {len(text):,} characters")


if __name__ == "__main__":
    main()
