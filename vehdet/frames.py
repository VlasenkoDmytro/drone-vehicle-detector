"""Огляд відео, витягування кадрів, contact sheets."""
import json
import shutil
import subprocess
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

META_KEYS = ("focal", "fov", "lens", "make", "model", "software", "altitude",
             "location", "encoder", "creation", "handler", "camera", "drone", "dji")


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {"video": Path(path).stem,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(fps, 2), "frames": n,
            "duration_s": round(n / fps, 2) if fps > 0 else 0}
    cap.release()
    return info


def probe_metadata(path, keys=META_KEYS):
    """Шукає в метаданих відео поля про камеру (ffprobe / exiftool, якщо встановлені)."""
    out = {"ffprobe": shutil.which("ffprobe"), "exiftool": shutil.which("exiftool")}
    if out["ffprobe"]:
        raw = subprocess.run([out["ffprobe"], "-v", "quiet", "-print_format", "json",
                              "-show_format", "-show_streams", str(path)],
                             capture_output=True, text=True).stdout
        info = json.loads(raw)
        tags = dict(info.get("format", {}).get("tags", {}))
        for st in info.get("streams", []):
            tags.update({f"stream{st['index']}.{k}": v for k, v in st.get("tags", {}).items()})
        out["tags"] = tags
        out["hits"] = {k: v for k, v in tags.items()
                       if any(w in (k + str(v)).lower() for w in keys)}
    if out["exiftool"]:
        raw = subprocess.run([out["exiftool"], "-a", "-G1", "-s", str(path)],
                             capture_output=True, text=True).stdout
        out["exif_hits"] = [l for l in raw.splitlines() if any(w in l.lower() for w in keys)]
    return out


def extract_frames(video_path, out_dir, interval_s):
    """Зберігає кадр кожні interval_s секунд у повній якості:
    out_dir/<відео>/<відео>_<час>s.jpg. Повертає кількість збережених кадрів."""
    video_path = Path(video_path)
    name = video_path.stem
    sub = Path(out_dir) / name
    sub.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps
    saved = 0
    # 0, interval, 2*interval, ... поки не вийдемо за тривалість відео
    for k in range(int(duration // interval_s) + 1):
        t = k * interval_s
        idx = round(t * fps)
        if idx >= n_frames:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        # float у назві, щоб працював і дробовий інтервал (0.5, 0.2 тощо) без колізій
        cv2.imwrite(str(sub / f"{name}_{t:07.2f}s.jpg"), frame)
        saved += 1
    cap.release()
    return saved


def contact_sheet(frame_paths, out_path, thumb=(320, 200), cols=3):
    """Прев'ю кадрів сіткою з підписами."""
    frame_paths = list(frame_paths)
    rows = (len(frame_paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb[0], rows * (thumb[1] + 25)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, p in enumerate(frame_paths):
        img = Image.open(p).convert("RGB")
        img.thumbnail(thumb)
        x, y = (i % cols) * thumb[0], (i // cols) * (thumb[1] + 25)
        sheet.paste(img, (x, y))
        draw.text((x + 5, y + thumb[1]), Path(p).name, fill="black")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path
