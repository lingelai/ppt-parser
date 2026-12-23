"""Small shared helpers: hashing, IDs, names, text utilities."""
import hashlib
import json
import logging
import re
import uuid
from collections import Counter
from pathlib import Path

log = logging.getLogger("ppt_parser")
FIELDS = ("source_file", "file_hash", "slide_number", "content_type",
          "content", "media_name", "record_id")
CONTENT_TYPES = {"text", "image", "table", "chart", "video", "audio", "mixed"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_id(file_hash, slide_range, content_type, chunk_index):
    key = f"{file_hash}|{slide_range}|{content_type}|{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def safe_name(name):
    name = Path(str(name).replace("\\", "/")).name
    name = re.sub(r"[^\w .()-]", "_", name).strip(" .")
    return name or "file"


def clean_text(text):
    text = (text or "").replace("\x0b", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def tokens(text):
    stop = {"the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "are",
            "with", "this", "that", "it", "as", "at", "by", "be", "slide"}
    return [t for t in re.findall(r"[^\W_]+", (text or "").lower()) if t not in stop]


def cosine(a, b):
    ca, cb = Counter(tokens(a)), Counter(tokens(b))
    if not ca or not cb:
        return 0.0
    dot = sum(v * cb[k] for k, v in ca.items())
    return dot / ((sum(v * v for v in ca.values()) * sum(v * v for v in cb.values())) ** 0.5)


def new_lines_only(text, known):
    """Lines of `text` whose words are not already present in `known`."""
    have = Counter(tokens(known))
    out = []
    for line in clean_text(text).split("\n"):
        t = Counter(tokens(line))
        if t and any(have[k] < v for k, v in t.items()):
            out.append(line.strip())
            have |= t
    return "\n".join(out)


def write_outputs(records, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "parsed_data.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(folder / "parsed_data.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def validate(records):
    for r in records:
        assert tuple(r.keys()) == FIELDS, f"bad fields: {list(r)}"
        assert all(isinstance(v, str) for v in r.values()), "all values must be strings"
        assert r["content_type"] in CONTENT_TYPES
        assert 0 < len(r["content"]) <= 30000
        uuid.UUID(r["record_id"])
    assert len({r["record_id"] for r in records}) == len(records), "duplicate record_id"
