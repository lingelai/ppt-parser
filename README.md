# Multimodal PowerPoint parser for RAG ingestion

Turns `.pptx` files into records with exactly six fields: `source_file, file_hash, slide_number,
content_type, content, media_name, record_id`. No RAG, vector database, embeddings or external APIs.

## Pipeline

1. **Native extraction** (python-pptx + Open XML): text, bullets, tables, charts, SmartArt, connectors, notes, media.
2. **Slide render** (LibreOffice): a picture of the whole slide, so arrows and leader lines can be understood.
3. **OCR** with `olmOCR-2-7B-1025`, plus a zoomed 2x2 pass for small dimension labels.
4. **Explanation** of drawings, photos and video frames with `Qwen3-VL` (olmOCR is a transcription model).
5. **Speech** with `whisper-large-v3-turbo`.
6. **Grouping, chunking**, deterministic UUID5 IDs, JSON/JSONL, media folder, processing report.

Models are loaded one at a time, 4-bit on GPUs under 22 GB.

## Google Colab

1. Upload `PPT_Parser_Colab.ipynb` to Colab (File > Upload notebook).
2. Runtime > Change runtime type > **T4 GPU**.
3. Run the cells in order and open the printed link (it works only in your signed-in browser).

The first run downloads roughly 35 GB of model weights, so expect a long wait. Colab's disk is
temporary: download your ZIP, or set the output folder to Google Drive.

## Local install

```bash
sudo apt-get install libreoffice-impress poppler-utils ffmpeg tesseract-ocr
pip install torch   # pick the build for your GPU
pip install -r requirements.txt
streamlit run app.py
```

## Folder batch

```bash
python parser.py /path/to/folder --output processed
python batch_example.py /path/to/folder
python parser.py /path/to/folder --no-models   # CPU only: native text + Tesseract
```

## Output

```
processed/
  parsed_data.json, parsed_data.jsonl        # all files in the run
  <presentation>/
    parsed_data.json, parsed_data.jsonl, processing_report.json
    images/ videos/ audio/ previews/
```

`media_name` holds the file names stored inside the PPTX (`image8.png`, `media1.mp4`). These repeat
across presentations, so look media up by presentation folder (or `file_hash` from the report) plus name.

## Configuration

Everything is in `config.py`. Most useful:

- `target_chars` (3500): keep below your embedding model's token limit (EmbeddingGemma: 2048 tokens).
- `group_threshold` (0.55): raise it if unrelated slides get merged.
- `vision_model`: `Qwen/Qwen3-VL-4B-Instruct` is faster.

Model answers are cached in `<output>/.cache`, so re-parsing an unchanged file gives identical records.
Without that cache, IDs stay the same for identical settings but GPU-generated wording can differ slightly.

## Tests

`python tests/test_parser.py` covers schema, stable IDs, grouping, large decks, tables, charts,
connectors, video with and without audio, standalone audio and modified files. The visual path uses
a stand-in for the models, so model accuracy is **not** tested.

## Limitations

- Vision models can misread small numbers or misattribute labels. Check drawings with critical dimensions against `previews/`.
- On GPU, on-screen text in video is read by Qwen3-VL from sampled frames; text shown between samples is missed.
- OLE objects and linked (not embedded) media are reported, not parsed.
- LibreOffice rendering can differ slightly from PowerPoint.

## Sample output

`sample_output/` was produced with `--no-models` on a test deck (no GPU). Slide 1 is raw Tesseract OCR
and is noisy; it shows the format, not the quality of the GPU models.
