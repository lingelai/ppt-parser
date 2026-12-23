"""Streamlit interface: upload or folder -> parse -> view -> download."""
import json
import tempfile
import time
from pathlib import Path

import streamlit as st

from config import Config
from media_extractor import zip_folder
from parser import PPTParser
from utils import safe_name

st.set_page_config(page_title="PPT Parser", layout="wide")
st.title("PowerPoint parser for RAG ingestion")
base = Config()

with st.sidebar:
    st.header("Settings")
    quality = st.selectbox("Vision model", ["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"])
    ocr_model = st.selectbox("OCR model", ["allenai/olmOCR-2-7B-1025", "allenai/olmOCR-7B-0725", "reducto/RolmOCR"])
    use_models = st.checkbox("Use GPU models (OCR + image understanding)", True)
    tiles = st.checkbox("Zoomed OCR pass for small labels (slower)", base.ocr_tiles)
    audio = st.checkbox("Transcribe audio (Whisper)", True)
    grouping = st.checkbox("Group related slides", True)
    threshold = st.slider("Grouping threshold", 0.2, 0.95, base.group_threshold)
    target = st.number_input("Target chunk size (characters)", 500, 30000, base.target_chars, 500)

mode = st.radio("Input", ["Upload files", "Folder path"], horizontal=True)
if mode == "Upload files":
    uploads = st.file_uploader("PowerPoint files", type=["pptx"], accept_multiple_files=True)
    folder = None
else:
    folder = st.text_input("Folder containing .pptx files", base.input_dir)
    uploads = None

if st.button("Parse", type="primary", disabled=not (uploads or folder)):
    out = Path(base.output_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    cfg = Config(
        output_dir=str(out), vision_model=quality, ocr_model=ocr_model, ocr_tiles=tiles,
        ocr_backend="auto" if use_models else "tesseract", vision_backend="auto" if use_models else "none",
        transcribe_audio=audio, group_slides=grouping, group_threshold=threshold,
        target_chars=int(target), max_chars=max(int(target), base.max_chars))
    # model-response cache is shared between runs, so re-parsing is fast and reproducible
    out.mkdir(parents=True, exist_ok=True)
    shared = Path(base.output_dir) / ".cache"
    shared.mkdir(parents=True, exist_ok=True)
    (out / ".cache").symlink_to(shared.resolve(), target_is_directory=True)
    bar, note = st.progress(0.0), st.empty()

    def progress(msg, frac=None):
        note.info(msg)
        if frac is not None:
            bar.progress(min(1.0, frac))

    try:
        parser = PPTParser(cfg)
        if uploads:
            with tempfile.TemporaryDirectory() as tmp:
                paths = []
                for i, up in enumerate(uploads):
                    sub = Path(tmp) / str(i)
                    sub.mkdir()
                    paths.append(sub / safe_name(up.name))
                    paths[-1].write_bytes(up.getvalue())
                result = parser.parse_files(paths, progress)
        else:
            result = parser.parse_folder(folder, progress)
        result["zip"] = zip_folder(out)
        st.session_state["result"] = result
    except Exception as e:
        st.exception(e)

result = st.session_state.get("result")
if result:
    records = result["records"]
    for name, why in result["failures"].items():
        st.error(f"{name}: {why}")
    for rep in result["reports"]:
        st.success(f"{rep['original_filename']}: {rep['total_slides']} slides → {rep['generated_records']} records")
        for w in rep["warnings"]:
            st.warning(w)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download JSON", json.dumps(records, ensure_ascii=False, indent=2), "parsed_data.json")
    c2.download_button("Download JSONL", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                       "parsed_data.jsonl")
    c3.download_button("Download everything (ZIP with media)", result["zip"], "parsed_output.zip")
    for r in records:
        with st.expander(f"{r['source_file']} · slide {r['slide_number']} · {r['content_type']}"):
            st.text(r["content"])
            names = [n for n in r["media_name"].split(",") if n]
            for rep_dir, rep in zip(result["folders"], result["reports"]):
                if rep["file_hash"] != r["file_hash"]:
                    continue
                for n in names:
                    for p in Path(rep_dir).glob(f"*/{n}"):
                        if p.parent.name == "images" and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif"):
                            st.image(str(p), caption=n, width=420)
                        elif p.parent.name == "videos":
                            st.video(str(p))
                        elif p.parent.name == "audio":
                            st.audio(str(p))
            st.json(r)
