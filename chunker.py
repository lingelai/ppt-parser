"""Semantic, slide-aware chunking of grouped slide blocks into the six-field records."""
import re
from dataclasses import dataclass

from utils import record_id


@dataclass
class Block:
    slide: int
    kind: str          # text | image | table | chart | video | audio
    text: str
    media: tuple = ()
    repeat: str = ""   # line(s) repeated when the block is split (table header, caption)


def slide_range(numbers):
    lo, hi = min(numbers), max(numbers)
    return str(lo) if lo == hi else f"{lo}-{hi}"


def split_text(text, limit, repeat=""):
    """Split at line, then sentence, then word boundaries. Nothing is dropped."""
    if len(text) <= limit:
        return [text]
    room = max(200, limit - len(repeat) - 1)
    units = []
    for line in text.split("\n"):
        if len(line) <= room:
            units.append((line, "\n"))
            continue
        for sentence in re.split(r"(?<=[.!?;])\s+", line):
            while len(sentence) > room:
                cut = sentence.rfind(" ", 0, room)
                cut = cut if cut > 0 else room
                units.append((sentence[:cut], " "))
                sentence = sentence[cut:].lstrip()
            units.append((sentence, " "))
    parts, buf = [], ""
    for unit, sep in units:
        if buf and len(buf) + len(unit) + 1 > room:
            parts.append(buf.rstrip())
            buf = ""
        buf += unit + sep
    if buf.strip():
        parts.append(buf.rstrip())
    if repeat:
        parts = [p if i == 0 or p.startswith(repeat) else f"{repeat}\n{p}" for i, p in enumerate(parts)]
    return parts


def classify(blocks):
    size = {}
    for b in blocks:
        size[b.kind] = size.get(b.kind, 0) + len(b.text)
    kind, top = max(size.items(), key=lambda kv: kv[1])
    share = top / sum(size.values())
    if kind != "text":
        return kind if share >= 0.65 else "mixed"
    return "text" if share >= 0.8 else "mixed"


def pack(blocks, limit_target, limit_max):
    """Keep whole slides together when possible, otherwise split between blocks."""
    by_slide = {}
    for b in blocks:
        pieces = split_text(b.text, limit_max, b.repeat)
        by_slide.setdefault(b.slide, []).extend(
            Block(b.slide, b.kind, p, b.media, b.repeat) for p in pieces)
    chunks, cur, size = [], [], 0
    for items in by_slide.values():
        total = sum(len(b.text) + 2 for b in items)
        if cur and size + total > limit_target:
            chunks.append(cur)
            cur, size = [], 0
        for b in items:
            if cur and size + len(b.text) + 2 > (limit_max if total <= limit_max else limit_target):
                chunks.append(cur)
                cur, size = [], 0
            cur.append(b)
            size += len(b.text) + 2
    if cur:
        chunks.append(cur)
    return chunks


def build_records(groups, source_file, file_hash, cfg):
    """groups = list of (title, [Block])."""
    records, seen = [], {}
    for title, blocks in groups:
        if not blocks:
            continue
        reserve = 300 if cfg.context_header else 0
        for chunk in pack(blocks, cfg.target_chars - reserve, cfg.max_chars - reserve):
            numbers = [b.slide for b in chunk]
            rng = slide_range(numbers)
            parts, current = [], None
            if cfg.context_header:
                head = f"Presentation: {source_file.rsplit('.', 1)[0]} | Slide{'s' if '-' in rng else ''} {rng}"
                parts.append(head + (f" | Topic: {title[:150]}" if title else ""))
            for b in chunk:
                if "-" in rng and b.slide != current:
                    parts.append(f"[Slide {b.slide}]")
                    current = b.slide
                if b.text.strip():
                    parts.append(b.text)
            ctype = classify(chunk)
            media = list(dict.fromkeys(m for b in chunk for m in b.media))
            index = seen.get(rng, 0)
            seen[rng] = index + 1
            records.append({
                "source_file": source_file,
                "file_hash": file_hash,
                "slide_number": rng,
                "content_type": ctype,
                "content": "\n\n".join(parts)[:30000],
                "media_name": ",".join(media),
                "record_id": record_id(file_hash, rng, ctype, index),
            })
    return records
