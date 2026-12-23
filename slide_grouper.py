"""Group consecutive slides that continue one topic."""
import re

from utils import cosine

GENERIC = {"overview", "introduction", "agenda", "summary", "contents", "details", "notes", "conclusion",
           "example", "examples", "information", "description", "features", "thank you", "index", ""}
MARKER = re.compile(r"""(\(?\b(part|pt)\s*[.\-]?\s*(\d+|[ivx]+)\b\)?) | (\(?\b(continued|contd|cont)\b\.?'?d?\)?)
                        | (\(\s*\d+\s*(/|of)?\s*\d*\s*\)) | (\b\d+\s*(/|of)\s*\d+\s*$)""", re.I | re.X)
# Titles that differ by one of these describe different variants, not one topic.
VARIANTS = [{"single", "double", "triple"}, {"left", "right"}, {"top", "bottom"}, {"inside", "outside"},
            {"open", "close"}, {"inner", "outer"}, {"male", "female"}, {"before", "after"}]


def normalize(title):
    """Return (base_title, had_continuation_marker)."""
    title = (title or "").strip()
    base = MARKER.sub(" ", title)
    had = base != title
    base = " ".join(re.sub(r"[^\w\s./]", " ", base.lower()).split()).strip(". ")
    return base, had


def different_variant(a, b):
    na, nb = re.findall(r"\d+(?:\.\d+)?", a), re.findall(r"\d+(?:\.\d+)?", b)
    if na and nb and sorted(na) != sorted(nb):
        return True
    wa, wb = set(a.split()), set(b.split())
    return any(wa & g and wb & g and (wa & g) != (wb & g) for g in VARIANTS)


def related(prev, cur, cfg):
    """prev / cur = dict(title=..., text=...)."""
    a, _ = normalize(prev["title"])
    b, cont = normalize(cur["title"])
    if cont and (not b or b == a):
        return True
    if a and b and different_variant(a, b):
        return False
    content = cosine(prev["text"], cur["text"])
    if a and a == b:
        return content >= cfg.generic_threshold if a in GENERIC else True
    if not a or not b or a in GENERIC or b in GENERIC:
        return content >= min(0.95, cfg.group_threshold + 0.15)
    return 0.6 * cosine(a, b) + 0.4 * content >= cfg.group_threshold


def group(slides, cfg):
    """slides = list of dicts with number, title, text. Returns list of lists (consecutive only)."""
    groups = []
    for s in slides:
        last = groups[-1] if groups else None
        if (cfg.group_slides and last and s["number"] == last[-1]["number"] + 1
                and len(last) < cfg.max_group_slides and related(last[-1], s, cfg)):
            last.append(s)
        else:
            groups.append([s])
    return groups
