"""Native PowerPoint extraction with python-pptx + Open XML inspection. No AI here."""
import re
from dataclasses import dataclass, field

from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

from utils import clean_text, log

VIDEO_EXT = {"mp4", "mov", "avi", "wmv", "m4v", "mpg", "mpeg", "mkv", "webm", "asf"}
AUDIO_EXT = {"mp3", "wav", "m4a", "wma", "aac", "ogg", "flac", "aiff", "aif", "mid"}


@dataclass
class Media:
    kind: str            # image | video | audio
    name: str            # original filename inside the PPTX (image8.png)
    blob: bytes
    area: float = 0.0    # fraction of slide covered
    pos: tuple = (0, 0)
    crop: tuple = (0, 0, 0, 0)
    alt: str = ""


@dataclass
class Slide:
    number: int
    title: str = ""
    native_title: bool = False
    hidden: bool = False
    texts: list = field(default_factory=list)      # reading-order text blocks
    tables: list = field(default_factory=list)     # list of rows
    charts: list = field(default_factory=list)     # text
    relations: list = field(default_factory=list)  # "A -> B"
    media: list = field(default_factory=list)
    notes: str = ""
    drawn_shapes: int = 0
    connectors: int = 0
    failed: int = 0
    warnings: list = field(default_factory=list)


def _paragraphs(tf, bullets_default):
    lines = []
    for p in tf.paragraphs:
        parts = []
        for el in p._p:
            if el.tag in (qn("a:r"), qn("a:fld")):
                parts.append("".join(t.text or "" for t in el.iter(qn("a:t"))))
            elif el.tag == qn("a:br"):
                parts.append("\n")
        text = clean_text("".join(parts))
        if not text:
            continue
        pPr = p._p.pPr
        no_bullet = pPr is not None and pPr.find(qn("a:buNone")) is not None
        explicit = pPr is not None and (pPr.find(qn("a:buChar")) is not None
                                        or pPr.find(qn("a:buAutoNum")) is not None)
        bullet = not no_bullet and (explicit or bullets_default or p.level > 0)
        lines.append("  " * p.level + ("- " if bullet else "") + text)
    return "\n".join(lines)


def _chart_text(chart):
    out = [f"Chart type: {str(chart.chart_type).split()[0].replace('_', ' ').title()}"]
    if chart.has_title and chart.chart_title.has_text_frame:
        out.insert(0, f"Chart title: {clean_text(chart.chart_title.text_frame.text)}")
    for attr, label in (("category_axis", "Category axis"), ("value_axis", "Value axis")):
        try:
            axis = getattr(chart, attr)
            if axis.has_title:
                out.append(f"{label}: {clean_text(axis.axis_title.text_frame.text)}")
        except (ValueError, NotImplementedError, AttributeError):
            pass
    for plot in chart.plots:
        try:
            cats = [str(c) for c in plot.categories]
        except Exception:
            cats = []
        for s in plot.series:
            vals = list(s.values)
            if cats and len(cats) == len(vals):
                pairs = ", ".join(f"{c} = {v:g}" if v is not None else f"{c} = n/a"
                                  for c, v in zip(cats, vals))
            else:
                pairs = ", ".join("n/a" if v is None else f"{v:g}" for v in vals)
            out.append(f"Series {s.name}: {pairs}")
    return "\n".join(out)


def _part(slide_part, rid, slide):
    try:
        rel = slide_part.rels[rid]
        if rel.is_external:
            slide.warnings.append(f"slide {slide.number}: linked (not embedded) file "
                                  f"{rel.target_ref} cannot be extracted")
            slide.failed += 1
            return None
        return rel.target_part
    except KeyError:
        return None


def _add_media(slide, slide_part, rid, kind_hint, **kw):
    part = _part(slide_part, rid, slide)
    if part is None:
        return
    name = str(part.partname).rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower()
    kind = kind_hint
    if kind_hint != "image":
        kind = "audio" if ext in AUDIO_EXT else "video" if ext in VIDEO_EXT else kind_hint
    if not any(m.name == name for m in slide.media):
        slide.media.append(Media(kind, name, part.blob, **kw))


def _smartart(shape, slide_part, slide):
    for rel_ids in shape._element.iter(qn("dgm:relIds")):
        part = _part(slide_part, rel_ids.get(qn("r:dm")), slide)
        if part is None:
            continue
        root = etree.fromstring(part.blob)
        lines = []
        for pt in root.iter(qn("dgm:pt")):
            t = clean_text("".join(x.text or "" for x in pt.iter(qn("a:t"))))
            if t:
                lines.append("- " + t)
        if lines:
            slide.texts.append("SmartArt diagram items:\n" + "\n".join(lines))
        return True
    return False


class _Walker:
    def __init__(self, slide, sl, width, height):
        self.slide, self.sl, self.w, self.h = slide, sl, width, height
        self.items, self.names, self.links = [], {}, []

    def walk(self, shapes):
        for shape in shapes:
            try:
                self.one(shape)
            except Exception as e:  # one bad object must not kill the deck
                self.slide.failed += 1
                self.slide.warnings.append(f"slide {self.slide.number}: could not read "
                                           f"'{shape.name}': {e}")

    def one(self, shape):
        s, el, part = self.slide, shape._element, self.sl.part
        if el.tag == qn("p:grpSp"):
            self.walk(shape.shapes)
            return
        top, left = shape.top or 0, shape.left or 0
        area = ((shape.width or 0) * (shape.height or 0)) / (self.w * self.h)
        label = ""
        nv = el.find(".//" + qn("p:cNvPr"))
        alt = (nv.get("descr") or "") if nv is not None else ""

        # video / audio (their poster picture is not treated as content)
        av = [(tag, n) for tag in ("a:videoFile", "a:audioFile", "a:wavAudioFile", "a:quickTimeFile")
              for n in el.iter(qn(tag))]
        if av:
            embeds = [n.get(qn("r:embed")) for n in el.iter(
                "{http://schemas.microsoft.com/office/powerpoint/2010/main}media")]
            tag, node = av[0]
            rid = next((r for r in embeds if r), None) or node.get(qn("r:link")) or node.get(qn("r:embed"))
            _add_media(s, part, rid, "video" if tag in ("a:videoFile", "a:quickTimeFile") else "audio",
                       pos=(top, left), area=area)
            return

        if getattr(shape, "has_table", False) and shape.has_table:
            rows = [[clean_text(c.text).replace("\n", " ") if not c.is_spanned else ""
                     for c in r.cells] for r in shape.table.rows]
            s.tables.append(rows)
            label = "table"
        elif getattr(shape, "has_chart", False) and shape.has_chart:
            s.charts.append(_chart_text(shape.chart))
            label = "chart"
        elif el.tag == qn("p:graphicFrame"):
            if not _smartart(shape, part, s):
                s.failed += 1
                s.warnings.append(f"slide {s.number}: embedded object '{shape.name}' is not parsed "
                                  "natively (its preview is analysed if rendering works)")
                s.drawn_shapes += 3
        elif el.tag == qn("p:cxnSp"):
            s.connectors += 1
            st, end = el.find(".//" + qn("a:stCxn")), el.find(".//" + qn("a:endCxn"))
            if st is not None and end is not None:
                head, tail = el.find(".//" + qn("a:headEnd")), el.find(".//" + qn("a:tailEnd"))
                has = lambda n: n is not None and n.get("type", "none") != "none"
                self.links.append((st.get("id"), end.get("id"), has(head), has(tail)))

        is_title = False
        if shape.is_placeholder:
            ph = str(shape.placeholder_format.type)
            if "DATE" in ph or "SLIDE_NUMBER" in ph or "FOOTER" in ph:
                return
            is_title = ph.startswith(("TITLE", "CENTER_TITLE", "VERTICAL_TITLE"))
        if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
            body = shape.is_placeholder and any(k in str(shape.placeholder_format.type)
                                                for k in ("BODY", "OBJECT"))
            text = _paragraphs(shape.text_frame, body)
            if text:
                label = text.split("\n")[0].lstrip("- ")
                if is_title and not s.title:
                    s.title, s.native_title = " ".join(text.split()), True
                else:
                    size = max((r.font.size.pt for p in shape.text_frame.paragraphs
                                for r in p.runs if r.font.size), default=0)
                    self.items.append((top, left, text, size))

        # pictures and picture fills (including fills of shapes and table cells)
        rids = [b.get(qn("r:embed")) for b in el.iter(qn("a:blip")) if b.get(qn("r:embed"))]
        crop = (0, 0, 0, 0)
        if el.tag == qn("p:pic"):
            crop = (shape.crop_left, shape.crop_top, shape.crop_right, shape.crop_bottom)
        for rid in rids:
            _add_media(s, part, rid, "image", area=area, pos=(top, left), crop=crop, alt=alt)
        if rids:
            label = label or alt or "picture"
        elif shape.shape_type in (MSO_SHAPE_TYPE.AUTO_SHAPE, MSO_SHAPE_TYPE.FREEFORM):
            s.drawn_shapes += 1
        if nv is not None:
            self.names[nv.get("id")] = label or shape.name


def _join_stacked(items):
    """Three or more one-word text boxes in a row (Glass / Thickness / Analyzer) are one label."""
    out, run = [], []

    def flush():
        if len(run) >= 3:
            out.append((run[0][0], run[0][1], " ".join(i[2] for i in run), max(i[3] for i in run)))
        else:
            out.extend(run)
        run.clear()

    for item in items:
        for i, line in enumerate(item[2].split("\n")):
            piece = (item[0], item[1], line, item[3])
            if re.fullmatch(r"[^\W\d_]+", line.strip()):
                run.append(piece)
            else:
                flush()
                out.append(piece) if i == 0 or not out or out[-1][:2] != piece[:2] else out.__setitem__(
                    -1, (piece[0], piece[1], out[-1][2] + "\n" + line, piece[3]))
    flush()
    return out


def extract(path):
    """Return a list of Slide objects for one .pptx file."""
    prs = Presentation(str(path))
    width, height = prs.slide_width, prs.slide_height
    slides = []
    for number, sl in enumerate(prs.slides, 1):
        s = Slide(number, hidden=sl._element.get("show") == "0")
        try:
            w = _Walker(s, sl, width, height)
            w.walk(sl.shapes)
            items = sorted(w.items, key=lambda i: (round(i[0] / (height * 0.04)), i[1]))
            items = _join_stacked(items)
            if not s.title:  # promote a short, large or top-most text box to title
                cands = [i for i in items if i[0] < height * 0.3 and len(i[2]) <= 90
                         and "\n" not in i[2] and not i[2].lstrip().startswith("-")]
                if cands:
                    best = max(cands, key=lambda i: (i[3], -i[0]))
                    s.title = best[2].strip()
                    items.remove(best)
            s.texts = [i[2] for i in items] + s.texts
            for a, b, head, tail in w.links:
                src, dst = w.names.get(a, "shape"), w.names.get(b, "shape")
                if head and not tail:
                    src, dst, head, tail = dst, src, tail, head
                arrow = "<->" if head and tail else "->" if tail else "--"
                s.relations.append(f"{src} {arrow} {dst}")
            bg = sl._element.find(qn("p:cSld") + "/" + qn("p:bg"))
            if bg is not None:
                for blip in bg.iter(qn("a:blip")):
                    _add_media(s, sl.part, blip.get(qn("r:embed")), "image", area=1.0)
            if sl.has_notes_slide and sl.notes_slide.notes_text_frame is not None:
                s.notes = clean_text(sl.notes_slide.notes_text_frame.text)
        except Exception as e:
            log.exception("slide %s failed", number)
            s.warnings.append(f"slide {number}: extraction failed: {e}")
            s.failed += 1
        slides.append(s)
    return slides
