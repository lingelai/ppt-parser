"""Save original media, render slide previews, convert formats, build ZIPs."""
import io
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

from utils import log

SUBDIRS = {"image": "images", "video": "videos", "audio": "audio"}


def prepare_dir(root):
    root = Path(root)
    for sub in ("images", "videos", "audio", "previews"):
        shutil.rmtree(root / sub, ignore_errors=True)   # only our own folders
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def save_media(root, media):
    path = Path(root) / SUBDIRS[media.kind] / media.name  # PPTX part names are unique
    path.write_bytes(media.blob)
    return path


def _soffice(src, fmt, out):
    exe = shutil.which("soffice") or shutil.which("libreoffice")
    if not exe:
        return False
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([exe, f"-env:UserInstallation=file://{profile}", "--headless",
                        "--convert-to", fmt, "--outdir", str(out), str(src)],
                       capture_output=True, timeout=600, check=True)
    return True


def open_image(path, crop=(0, 0, 0, 0)):
    """PIL image ready for a model. EMF/WMF/SVG are converted; the original file is kept."""
    path = Path(path)
    try:
        if path.suffix.lower() in (".emf", ".wmf", ".svg"):
            with tempfile.TemporaryDirectory() as tmp:
                if not _soffice(path, "png", tmp):
                    return None
                img = Image.open(Path(tmp) / (path.stem + ".png"))
                img.load()
        else:
            img = Image.open(io.BytesIO(path.read_bytes()))
            img.load()
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
            bg = Image.new("RGB", img.size, "white")
            bg.paste(img, mask=img.split()[-1])
            img = bg
        img = img.convert("RGB")
        l, t, r, b = crop
        if any(v > 0.005 for v in crop):
            W, H = img.size
            box = (int(max(l, 0) * W), int(max(t, 0) * H), int(W - max(r, 0) * W), int(H - max(b, 0) * H))
            if box[2] - box[0] > 10 and box[3] - box[1] > 10:
                img = img.crop(box)
        return img
    except Exception as e:
        log.warning("cannot open image %s: %s", path.name, e)
        return None


def render_slides(pptx_path, slides, out_dir, dpi=150):
    """PPTX -> PDF -> PNG. Returns ({slide_number: path}, warning or None)."""
    if not (shutil.which("pdftoppm") and (shutil.which("soffice") or shutil.which("libreoffice"))):
        return {}, "slide rendering skipped: install libreoffice and poppler-utils"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "deck.pptx"
            shutil.copy(pptx_path, src)
            _soffice(src, "pdf", tmp)
            subprocess.run(["pdftoppm", "-png", "-r", str(dpi), str(Path(tmp) / "deck.pdf"),
                            str(Path(tmp) / "page")], capture_output=True, check=True, timeout=900)
            pages = sorted(Path(tmp).glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
            if len(pages) == len(slides):
                numbers = [s.number for s in slides]
            elif len(pages) == sum(not s.hidden for s in slides):
                numbers = [s.number for s in slides if not s.hidden]
            else:
                return {}, f"slide rendering produced {len(pages)} pages for {len(slides)} slides; ignored"
            result = {}
            for n, page in zip(numbers, pages):
                dst = Path(out_dir) / f"slide_{n}.png"
                shutil.copy(page, dst)
                result[n] = dst
            return result, None
    except Exception as e:
        return {}, f"slide rendering failed: {e}"


def zip_folder(folder):
    buf = io.BytesIO()
    folder = Path(folder)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and ".cache" not in p.parts:
                z.write(p, p.relative_to(folder))
    return buf.getvalue()
