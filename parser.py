"""Pipeline orchestration. Used identically by the CLI (folder) and Streamlit (upload).

Phases run across all files so each model is loaded once:
  1 extract -> 2 OCR (olmOCR) -> 3 explain visuals (Qwen3-VL) -> 4 speech (Whisper) -> 5 group, chunk, write
"""
import argparse
import json
import logging
import re
from pathlib import Path

import media_extractor as mx
import pptx_extractor
import slide_grouper
import video_analyzer as va
from audio_analyzer import Transcriber
from chunker import Block, build_records
from config import Config
from dedupe import Seen, dedupe_description, dedupe_ocr
from image_analyzer import VisionEngine
from utils import log, new_lines_only, safe_name, sha256_file, validate, write_outputs


class Deck:
    def __init__(self, path, cfg):
        self.path = Path(path)
        self.name = self.path.name
        self.hash = sha256_file(path)
        folder = Path(cfg.output_dir) / safe_name(self.path.stem)
        marker = folder / "processing_report.json"
        if marker.exists() and json.loads(marker.read_text())["original_filename"] != self.name:
            folder = folder.with_name(f"{folder.name}_{self.hash[:8]}")
        self.dir = mx.prepare_dir(folder)
        self.slides = pptx_extractor.extract(path)
        self.warnings = [w for s in self.slides for w in s.warnings]
        self.paths = {}
        for s in self.slides:
            for m in s.media:
                self.paths[m.name] = mx.save_media(self.dir, m)
        self.renders = {}
        if cfg.render_slides:
            self.renders, warn = mx.render_slides(path, self.slides, self.dir / "previews", cfg.render_dpi)
            if warn:
                self.warnings.append(warn)
        self.ocr = {}        # image name / "slideN" -> (text, extra)
        self.explain = {}    # slide number -> [(names, text)]
        self.video = {}      # video name -> dict
        self.speech = {}     # media name -> transcript
        self.records = []
        self.report = {}


class PPTParser:
    def __init__(self, cfg=None):
        self.cfg = cfg or Config()

    def parse_folder(self, folder=None, progress=None):
        folder = Path(folder or self.cfg.input_dir)
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() == ".pptx" and not p.name.startswith("~$"))
        if not files:
            raise FileNotFoundError(f"No .pptx files found in {folder}")
        return self.parse_files(files, progress)

    def parse_files(self, paths, progress=None):
        say = progress or (lambda msg, frac=None: log.info(msg))
        cfg = self.cfg
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        engine = VisionEngine(cfg, Path(cfg.output_dir) / ".cache")
        stt = Transcriber(cfg)
        decks, failures, seen = [], {}, {}
        for i, path in enumerate(paths):
            say(f"Extracting {Path(path).name}", 0.15 * i / len(paths))
            try:
                digest = sha256_file(path)
                if digest in seen:
                    failures[Path(path).name] = f"duplicate of {seen[digest]}, skipped"
                    continue
                seen[digest] = Path(path).name
                decks.append(Deck(path, cfg))
            except Exception as e:
                log.exception("cannot open %s", path)
                failures[Path(path).name] = f"could not be processed: {e}"
        try:
            for d in decks:
                self._plan(d)
            say("Reading text in images (OCR)", 0.2)
            for d in decks:
                self._run_ocr(d, engine, say)
            say("Understanding images, diagrams and video", 0.5)
            for d in decks:
                self._run_vision(d, engine, say)
            engine.unload()
            say("Transcribing audio", 0.85)
            for d in decks:
                self._run_speech(d, stt)
            stt.unload()
            say("Grouping and chunking", 0.95)
            for d in decks:
                self._finish(d, engine)
        finally:
            engine.unload()
        records = [r for d in decks for r in d.records]
        validate(records)
        write_outputs(records, cfg.output_dir)      # combined file for all decks
        say("Done", 1.0)
        return {"records": records, "reports": [d.report for d in decks], "failures": failures,
                "output_dir": str(cfg.output_dir), "folders": [str(d.dir) for d in decks]}

    # ---------------- phases ----------------
    def _plan(self, d):
        """Decide which pictures carry information and which slides need a visual explanation."""
        usage = {}
        for s in d.slides:
            for m in s.media:
                usage[m.name] = usage.get(m.name, 0) + 1
        d.plan, d.skipped, first = {}, 0, {}
        for s in d.slides:
            images, repeats = [], []
            for m in s.media:
                if m.kind != "image":
                    continue
                logo = usage[m.name] >= self.cfg.decorative_repeat and m.area < 0.08
                if logo or m.area < self.cfg.min_image_area:
                    d.skipped += 1
                elif m.name in first:
                    repeats.append((m, first[m.name]))
                else:
                    first[m.name] = s.number
                    images.append(m)
            images.sort(key=lambda m: (-m.area, m.pos))
            vector = s.number in d.renders and (s.connectors > 0 or s.drawn_shapes >= 3)
            d.plan[s.number] = (images, repeats, vector)

    def _run_ocr(self, d, engine, say):
        for s in d.slides:
            images, _, vector = d.plan[s.number]
            for m in images:
                img = mx.open_image(d.paths[m.name], m.crop)
                if img is None:
                    d.warnings.append(f"slide {s.number}: {m.name} could not be decoded")
                    continue
                if min(img.size) < 40:
                    continue
                say(f"OCR {d.name} slide {s.number}: {m.name}")
                try:
                    d.ocr[m.name] = engine.ocr(img)
                except Exception as e:
                    log.exception("OCR failed")
                    d.warnings.append(f"slide {s.number}: OCR failed for {m.name}: {e}")

    def _context(self, d, s):
        parts = [s.title, *s.texts, *s.charts, *s.relations]
        parts += [" | ".join(r) for t in s.tables for r in t]
        # only pictures analysed on this slide: a logo read elsewhere must not leak into this one
        parts += [t for m in d.plan[s.number][0] for t in d.ocr.get(m.name, ())]
        return "\n".join(p for p in parts if p)

    def _deck_context(self, d, s):
        topic = next((x.title for x in d.slides if x.title), "")
        near = list(dict.fromkeys(" ".join([x.title, *x.texts])[:80] for x in d.slides
                                  if 0 < s.number - x.number <= 3 and (x.title or x.texts)))
        if not (topic or near):
            return ""
        return (f"Use this only to identify the subject, not as facts about this slide. Presentation: {topic}. "
                f"Earlier slides: {'; '.join(near)}.")

    def _run_vision(self, d, engine, say):
        n = max(2, self.cfg.max_images_per_call)
        for s in d.slides:
            images, _, vector = d.plan[s.number]
            d.explain[s.number] = []
            loaded = [(m, mx.open_image(d.paths[m.name], m.crop)) for m in images]
            loaded = [(m, i) for m, i in loaded if i is not None and min(i.size) >= 40]
            if not loaded and not vector:
                pass
            else:
                single = len(loaded) == 1 and loaded[0][0].area >= 0.5 and not vector
                render = None
                if not single and s.number in d.renders:
                    render = mx.open_image(d.renders[s.number])
                size = n - 1 if render else n
                batches = [loaded[i:i + size] for i in range(0, len(loaded), size)] or [[]]
                for k, batch in enumerate(batches):
                    pics = ([render] if render and k == 0 else []) + [i for _, i in batch]
                    names = [m.name for m, _ in batch]
                    say(f"Explaining {d.name} slide {s.number}")
                    try:
                        text = engine.explain(pics, names, self._context(d, s), bool(render and k == 0),
                                              self._deck_context(d, s))
                        if text:
                            d.explain[s.number].append((names, text))
                    except Exception as e:
                        log.exception("vision failed")
                        d.warnings.append(f"slide {s.number}: visual explanation failed: {e}")
            for m in s.media:
                if m.kind == "video" and self.cfg.process_video and m.name not in d.video:
                    self._video(d, s, m, engine, say)

    def _video(self, d, s, m, engine, say):
        path = d.paths[m.name]
        info = va.probe(path)
        info["segments"] = []
        d.video[m.name] = info
        if not info["has_video"]:
            d.warnings.append(f"slide {s.number}: {m.name} has no readable video stream")
            return
        for start, end in va.segments(path, info["duration"], self.cfg):
            span = f"{va.timestamp(start)}-{va.timestamp(end)}"
            say(f"Video {m.name} {span}")
            try:
                frames = va.sample_frames(path, start, end, self.cfg.frames_per_segment, d.dir / "previews")
                if not frames:
                    continue
                text = engine.describe_frames([f for _, f in frames], [va.timestamp(t) for t, _ in frames],
                                              span, self._context(d, s))
                screen = ""
                if engine.ocr_backend == "tesseract" or engine.vision_backend == "none":
                    screen = new_lines_only("\n".join(engine.ocr(f)[0] for _, f in frames), "")
                info["segments"].append((span, text, screen))
            except Exception as e:
                log.exception("video failed")
                d.warnings.append(f"slide {s.number}: {m.name} {span} failed: {e}")

    def _run_speech(self, d, stt):
        d.audio_streams = 0
        done = set()
        for s in d.slides:
            for m in s.media:
                if m.kind == "image" or m.name in done:
                    continue
                done.add(m.name)
                if m.kind == "video":
                    info = d.video.get(m.name) or va.probe(d.paths[m.name])
                    if not info["has_audio"]:
                        continue
                d.audio_streams += 1
                if not self.cfg.transcribe_audio:
                    continue
                try:
                    d.speech[m.name] = stt.transcribe(d.paths[m.name])
                except Exception as e:
                    log.exception("transcription failed")
                    d.warnings.append(f"slide {s.number}: transcription failed for {m.name}: {e}")

    # ---------------- assembly ----------------
    def _blocks(self, d, s):
        blocks = []
        add = lambda kind, text, media=(), repeat="": text.strip() and blocks.append(
            Block(s.number, kind, text.strip(), tuple(media), repeat))
        images, repeats, vector = d.plan[s.number]
        seen = Seen(s.title, *s.texts)
        add("text", "\n".join(s.texts))
        for rows in s.tables:
            lines = [" | ".join(r) for r in rows]
            add("table", "Table:\n" + "\n".join(lines), repeat="Table:\n" + lines[0] if lines else "")
            seen.add("\n".join(lines))
        for c in s.charts:
            add("chart", c)
            seen.add(c)
        if s.relations:
            add("image", "Connections drawn on the slide:\n" + "\n".join(s.relations))
        # exact text first (OCR), then only what the description adds to it
        described = []
        for m in images:
            main, extra = d.ocr.get(m.name, ("", ""))
            text = dedupe_ocr("\n".join(x for x in (main, extra) if x), seen)
            if text:
                add("image", f"Text in image:\n{text}", [m.name], "Text in image:")
                described.append(m.name)
        for names, text in d.explain.get(s.number, []):
            body = re.sub(r"(?im)^\W*TITLE\W*:.*\n?", "", text)
            body = dedupe_description(body, seen)
            if body:
                add("image", f"Description:\n{body}", names, "Description:")
                described += names
            elif names:      # nothing new to say: keep the media link on an earlier block
                for b in blocks[-1:]:
                    b.media = tuple(dict.fromkeys([*b.media, *names]))
                described += names
        for m in images:
            if m.alt and len(m.alt.split()) > 2 and not seen.covers(m.alt) and not re.search(r"\.(png|jpe?g)$", m.alt, re.I):
                add("image", f"Alt text: {m.alt}", [m.name])
                described.append(m.name)
        for m in images:
            if m.name not in described:
                add("image", "Picture without readable text or description.", [m.name])
        for m, where in repeats:
            add("image", f"Same picture as on slide {where}.", [m.name])
        for m in s.media:
            if m.kind == "video":
                info, speech = d.video.get(m.name), d.speech.get(m.name, "")
                head = f"Video {m.name}"
                if info and info["has_video"]:
                    head += (f" (duration {va.timestamp(info['duration'])}, {info['width']}x{info['height']}, "
                             f"{'with' if info['has_audio'] else 'no'} audio)")
                add("video", head, [m.name])
                for span, text, screen in (info or {}).get("segments", []):
                    body = "\n".join(x for x in (text, f"On-screen text: {screen}" if screen else "") if x)
                    if body:
                        add("video", f"[{span}] {body}", [m.name], f"[{span}]")
                if speech:
                    add("audio", f"Speech in {m.name}:\n{speech}", [m.name], f"Speech in {m.name}:")
            elif m.kind == "audio":
                speech = d.speech.get(m.name, "")
                label = f"Audio {m.name}:"
                add("audio", f"{label}\n{speech or '(no transcript available)'}", [m.name], label)
        if s.notes:
            add("text", "Speaker notes:\n" + s.notes, repeat="Speaker notes:")
        if not blocks and s.number in d.renders and vector:
            add("image", "Graphical slide without extractable text.")
        return blocks

    def _assemble(self, group):
        """Return (topic, blocks). The title is written once: in the header, or on the slide if it differs."""
        topic, blocks, texts = group[0]["title"], [], set()
        for item in group:
            own = [b for b in item["blocks"] if not (b.kind == "text" and b.text in texts)]
            texts |= {b.text for b in own if b.kind == "text"}
            title = item["title"]
            in_header = (self.cfg.context_header and len(title) <= 150
                         and slide_grouper.normalize(title)[0] == slide_grouper.normalize(topic)[0])
            if title and not in_header:
                own.insert(0, Block(item["number"], "text", f"Title: {title}"))
            if not own and title:       # title-only slide: the header carries it
                own = [Block(item["number"], "text", title if not self.cfg.context_header else " ")]
            blocks += own
        return topic, blocks

    def _finish(self, d, engine):
        per_slide = []
        for s in d.slides:
            if not s.title:      # title drawn inside a picture: take it from the visual analysis
                for _, text in d.explain.get(s.number, []):
                    found = re.search(r"(?im)^\**TITLE\**\s*:\**[ \t]*(.+)$", text)
                    if found and len(found.group(1)) < 150 and found.group(1).strip(" .-*<>").lower() not in ("", "none", "empty"):
                        s.title = found.group(1).strip(" *")
                        break
            blocks = self._blocks(d, s)
            body = "\n".join(b.text for b in blocks if b.kind in ("text", "table", "chart", "image"))
            per_slide.append({"number": s.number, "title": s.title, "text": body, "blocks": blocks})
        groups = slide_grouper.group(per_slide, self.cfg)
        d.records = build_records([self._assemble(g) for g in groups], d.name, d.hash, self.cfg)
        kinds = {m.name: m.kind for s in d.slides for m in s.media}
        empty = [x["number"] for x in per_slide if not x["blocks"] and not x["title"]]
        warnings = engine.warnings + d.warnings
        if empty:
            warnings.append(f"slides with no extractable content: {empty}")
        hidden = [s.number for s in d.slides if s.hidden]
        if hidden:
            warnings.append(f"hidden slides were included: {hidden}")
        d.report = {
            "original_filename": d.name, "file_hash": d.hash, "total_slides": len(d.slides),
            "successfully_processed_slides": sum(not any("extraction failed" in w for w in s.warnings) for s in d.slides),
            "generated_records": len(d.records),
            "extracted_images": sum(k == "image" for k in kinds.values()),
            "extracted_videos": sum(k == "video" for k in kinds.values()),
            "audio_streams": d.audio_streams,
            "skipped_decorative_images": d.skipped,
            "failed_or_unsupported_objects": sum(s.failed for s in d.slides),
            "warnings": list(dict.fromkeys(warnings)),
            "models": {"ocr": engine.ocr_backend if engine.ocr_backend != "vlm" else self.cfg.ocr_model,
                       "vision": "none" if engine.vision_backend == "none" else self.cfg.vision_model},
        }
        write_outputs(d.records, d.dir)
        (d.dir / "processing_report.json").write_text(json.dumps(d.report, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Parse every .pptx in a folder into ingestion records")
    ap.add_argument("folder", nargs="?", default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--vision-model", default=None)
    ap.add_argument("--no-models", action="store_true", help="native extraction + tesseract only")
    a = ap.parse_args()
    cfg = Config()
    if a.output:
        cfg.output_dir = a.output
    if a.vision_model:
        cfg.vision_model = a.vision_model
    if a.no_models:
        cfg.ocr_backend, cfg.vision_backend, cfg.transcribe_audio = "tesseract", "none", False
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = PPTParser(cfg).parse_folder(a.folder)
    print(f"{len(result['records'])} records written to {result['output_dir']}")
    for name, why in result["failures"].items():
        print(f"  {name}: {why}")


if __name__ == "__main__":
    main()
