"""Optional speech transcription with a local Hugging Face Whisper model."""
import subprocess

from utils import clean_text, log
from video_analyzer import timestamp


class Transcriber:
    def __init__(self, cfg):
        self.cfg, self.pipe = cfg, None

    def transcribe(self, path):
        """Return timestamped transcript, '' if silent/no speech. Raises if it cannot run."""
        import numpy as np
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                              "-f", "f32le", "-"], capture_output=True, timeout=1800, check=True).stdout
        audio = np.frombuffer(raw, dtype=np.float32).copy()
        if audio.size < 8000 or float(np.sqrt(np.mean(audio ** 2))) < 0.003:
            return ""  # Whisper invents text on silence, so do not call it
        if self.pipe is None:
            import torch
            from transformers import pipeline
            gpu = torch.cuda.is_available()
            log.info("loading %s", self.cfg.whisper_model)
            self.pipe = pipeline("automatic-speech-recognition", model=self.cfg.whisper_model,
                                 dtype=torch.float16 if gpu else torch.float32, device=0 if gpu else -1,
                                 chunk_length_s=30)
        result = self.pipe({"raw": audio, "sampling_rate": 16000}, return_timestamps=True)
        lines = []
        for c in result.get("chunks") or [{"timestamp": (0, None), "text": result["text"]}]:
            text = clean_text(c["text"])
            if text:
                lines.append(f"[{timestamp(c['timestamp'][0] or 0)}] {text}")
        return "\n".join(lines)

    def unload(self):
        self.pipe = None
