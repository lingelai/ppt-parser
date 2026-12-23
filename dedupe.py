"""Remove repeated and boilerplate text from OCR output and model descriptions.

Native text, tables, charts, notes and speech are never altered.
"""
import re

from utils import clean_text, tokens

_META = re.compile(r"^\W*(primary_language|is_rotation_valid|rotation_correction|is_table|is_diagram)\b\s*:?.*$", re.I)
_FENCE = re.compile(r"^\s*(```.*|---+|~~~.*)\s*$")
_EMPTY = re.compile(r"""^\W*(dimensions\ and\ values|components|relationships|details|overview|description)\W*
    (\s*(none|no\ |not\ ).*)?$ | ^\W*(there\ (is|are)\ )?no\ [\w\s,\-]*(visible|shown|present)\b.*$
    | ^\W*none(\ visible|\ shown)?\W*$""", re.I | re.X)


def clean_ocr(raw):
    """olmOCR output -> (plain text, is_diagram_or_table)."""
    visual = bool(re.search(r"(?im)^\s*is_(diagram|table)\s*:\s*true", raw))
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", raw)
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", text)
    text = re.sub(r"</tr>|<br\s*/?>", "\n", text)
    text = re.sub(r"</?(table|thead|tbody|tr|td|th)[^>]*>", "", text)
    lines = [l for l in text.split("\n") if not (_META.match(l) or _FENCE.match(l))]
    return clean_text("\n".join(lines)), visual


def _key(line):
    return set(tokens(line)), set(re.findall(r"\d+(?:\.\d+)?", line))


class Seen:
    """Remembers lines already in the record."""

    def __init__(self, *texts):
        self.lines = []
        for t in texts:
            self.add(t)

    def add(self, text):
        for line in (text or "").split("\n"):
            key = _key(line)
            if key[0]:
                self.lines.append(key)

    def covers(self, line):
        """True if one earlier line already says this (same numbers, 80% of the words)."""
        variants = [line, line.split(":", 1)[1]] if ":" in line else [line]
        for v in variants:
            words, nums = _key(v)
            if words and any(nums <= n and len(words & w) >= 0.8 * len(words) for w, n in self.lines):
                return True
        return False


def dedupe_ocr(text, seen):
    """Drop OCR lines repeating native text. Short lines inside the block are kept, because a repeated
    heading (e.g. a column title) carries structure."""
    out, leading = [], True
    for line in text.split("\n"):
        line = line.strip()
        if not tokens(line):
            continue
        if seen.covers(line) and (leading or len(tokens(line)) >= 5):
            continue
        leading = False
        out.append(line)
    seen.add("\n".join(out))
    return "\n".join(out)


def dedupe_description(text, seen):
    """Sentence-level removal of anything the record already contains, plus empty boilerplate."""
    out = []
    for line in clean_text(text).split("\n"):
        line = re.sub(r"(?i)^\W*(description|details|overview|components|relationships)\s*:\s*", "", line.strip())
        line = line.replace("**", "").strip()
        if not line or _META.match(line) or _FENCE.match(line) or _EMPTY.match(line):
            continue
        bullet = "- " if line.startswith(("- ", "• ")) else ""
        kept = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", line.lstrip("-• ")):
            if tokens(sentence) and not _EMPTY.match(sentence) and not seen.covers(sentence):
                kept.append(sentence)
                seen.add(sentence)
        if kept:
            out.append(bullet + " ".join(kept))
    return "\n".join(out)
