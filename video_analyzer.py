"""Video metadata (ffprobe), scene-aware segmentation and frame sampling (OpenCV)."""
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image

from utils import log


def timestamp(sec):
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def probe(path):
    info = {"duration": 0.0, "width": 0, "height": 0, "has_audio": False, "has_video": False}
    if not shutil.which("ffprobe"):
        return info
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json",
                              str(path)], capture_output=True, text=True, check=True, timeout=120).stdout
        data = json.loads(out)
        info["duration"] = float(data.get("format", {}).get("duration", 0) or 0)
        for s in data.get("streams", []):
            if s.get("codec_type") == "video":
                info.update(width=s.get("width", 0), height=s.get("height", 0), has_video=True)
            elif s.get("codec_type") == "audio":
                info["has_audio"] = True
    except Exception as e:
        log.warning("ffprobe failed for %s: %s", Path(path).name, e)
    return info


def segments(path, duration, cfg):
    """[(start, end)] cut at scene changes; no segment longer than cfg.segment_seconds."""
    if duration <= 0:
        return []
    cuts = [0.0]
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        step, prev, i = max(1, int(fps)), None, 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    hsv = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
                    cv2.normalize(hist, hist)
                    t = i / fps
                    if prev is not None and cv2.compareHist(prev, hist, cv2.HISTCMP_BHATTACHARYYA) \
                            > cfg.scene_threshold and t - cuts[-1] >= 5:
                        cuts.append(t)
                    prev = hist
            i += 1
        cap.release()
    except Exception as e:
        log.warning("scene detection skipped: %s", e)
    cuts.append(duration)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        n = max(1, int(-(-(b - a) // cfg.segment_seconds)))
        out += [(a + (b - a) * k / n, a + (b - a) * (k + 1) / n) for k in range(n)]
    return out


def sample_frames(path, start, end, count, out_dir):
    """Return [(seconds, PIL image)] and keep the frames on disk."""
    frames = []
    for k in range(count):
        t = start + (end - start) * (k + 0.5) / count
        dst = Path(out_dir) / f"{Path(path).stem}_t{int(t * 1000):08d}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                        "-q:v", "3", str(dst)], capture_output=True, timeout=120)
        if dst.exists():
            img = Image.open(dst)
            img.load()
            frames.append((t, img.convert("RGB")))
    return frames
