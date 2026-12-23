"""All tunable settings. Edit here, pass overrides to Config(), or use the Streamlit sidebar."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # Folders
    input_dir: str = "input_pptx"
    output_dir: str = "processed"

    # Models (all public Hugging Face repos, no API key). Inference is local.
    ocr_backend: str = "auto"                 # auto | vlm | tesseract | none
    ocr_model: str = "allenai/olmOCR-2-7B-1025"
    ocr_processor: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    vision_backend: str = "auto"              # auto | vlm | none
    vision_model: str = "Qwen/Qwen3-VL-8B-Instruct"   # lighter: Qwen/Qwen3-VL-4B-Instruct
    vision_processor: str = ""                # empty = same repo as vision_model
    quantization: str = "auto"                # auto | 4bit | 8bit | none

    # Image analysis
    ocr_image_side: int = 1288                # longest side olmOCR expects
    ocr_tiles: bool = True                    # zoomed pass, only for large or unread drawings
    vision_image_side: int = 1600
    max_images_per_call: int = 4
    min_image_area: float = 0.008             # fraction of slide; smaller = icon
    decorative_repeat: int = 3                # same small image on >= N slides = logo
    max_new_tokens_ocr: int = 2048
    max_new_tokens_vision: int = 600
    render_slides: bool = True
    render_dpi: int = 150

    # Video / audio
    process_video: bool = True
    transcribe_audio: bool = True
    whisper_model: str = "openai/whisper-large-v3-turbo"
    segment_seconds: int = 30
    frames_per_segment: int = 4
    scene_threshold: float = 0.45             # 0..1, lower = more scene cuts

    # Grouping and chunking
    group_slides: bool = True
    group_threshold: float = 0.55             # similarity needed when titles differ
    generic_threshold: float = 0.25           # content similarity for "Overview" etc.
    max_group_slides: int = 8
    target_chars: int = 3500                  # keep near your embedder's token limit
    max_chars: int = 6000                     # never above 30000
    context_header: bool = True               # prefix "Presentation | Slide | Topic"

    def __post_init__(self):
        self.max_chars = max(500, min(int(self.max_chars), 30000))
        self.target_chars = max(300, min(int(self.target_chars), self.max_chars))

    def to_dict(self):
        return asdict(self)
