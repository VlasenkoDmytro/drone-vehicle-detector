"""Відстань до авто за розміром бокса (pinhole-модель).

size_px = f_px * L / D,  f_px = (довга сторона кадру / 2) / tan(FOV / 2)

Припущення (див. README): FOV по довгій стороні 76°, довжина авто 4.6 м,
відстань = по лінії огляду (slant range). Змінюються тут, в одному місці.
"""
import math
from pathlib import Path

import cv2
import pandas as pd
from PIL import Image

CAR_LEN_M = 4.6
FOV_LONG_DEG = 76.0
BANDS = ("0-200", "200-400", ">400")
VIDEO_DIR = Path("data/videos")

# роздільність (W, H) кожного відео; заповнюється автоматично з VIDEO_DIR
VIDEOS: dict[str, tuple[int, int]] = {}


def video_size(path):
    cap = cv2.VideoCapture(str(path))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return size


def load_video_sizes(video_dir=None, pattern="*.mp4"):
    """Читає роздільність усіх відео з папки в VIDEOS."""
    for p in sorted(Path(video_dir or VIDEO_DIR).glob(pattern)):
        VIDEOS[p.stem] = video_size(p)
    return VIDEOS


FRAME_DIRS = (Path("data/frames"), Path("data/frames_eval"))


def frame_size(video):
    """Роздільність відео: з файлу відео, а якщо його немає, то з будь-якого витягнутого кадру."""
    if video not in VIDEOS:
        load_video_sizes()
    if video not in VIDEOS:
        for d in FRAME_DIRS:
            jpg = next((d / video).glob("*.jpg"), None) if (d / video).is_dir() else None
            if jpg:
                VIDEOS[video] = Image.open(jpg).size
                break
    if video not in VIDEOS:
        raise KeyError(f"Немає роздільності для {video}: немає ні відео в {VIDEO_DIR}, "
                       f"ні кадрів у {[str(d) for d in FRAME_DIRS]}; "
                       f"вкажіть вручну distance.VIDEOS['{video}'] = (W, H)")
    return VIDEOS[video]


def focal_px(video, fov_deg=None):
    W, H = frame_size(video)
    fov = FOV_LONG_DEG if fov_deg is None else fov_deg
    return (max(W, H) / 2) / math.tan(math.radians(fov) / 2)


def size_px_at(video, dist_m, fov_deg=None):
    """Розмір max(w, h) бокса авто на заданій відстані."""
    return focal_px(video, fov_deg) * CAR_LEN_M / dist_m


def dist_from_size(video, size_px, fov_deg=None):
    """Відстань за розміром бокса max(w, h)."""
    return focal_px(video, fov_deg) * CAR_LEN_M / max(size_px, 1e-6)


def band_name(d):
    return "0-200" if d < 200 else "200-400" if d < 400 else ">400"


def band_of(video, size_px, fov_deg=None):
    return band_name(dist_from_size(video, size_px, fov_deg))


def threshold_table(fovs=(65, 76, 85), videos=None):
    """Розмір авто в px на 200 і 400 м для кожного відео й FOV."""
    rows = []
    for fov in fovs:
        for v in videos or list(VIDEOS or load_video_sizes()):
            rows.append({"FOV": fov, "video": v,
                         "f_px": round(focal_px(v, fov)),
                         "size@200m": round(size_px_at(v, 200, fov), 1),
                         "size@400m": round(size_px_at(v, 400, fov), 1)})
    return pd.DataFrame(rows)


def add_distance(df, fov_deg=None):
    """Додає до таблиці боксів (video, w, h) колонки size_px, dist_m, band."""
    df = df.copy()
    df["size_px"] = df[["w", "h"]].max(axis=1)
    df["dist_m"] = [dist_from_size(v, s, fov_deg) for v, s in zip(df.video, df.size_px)]
    df["band"] = df.dist_m.apply(band_name)
    return df


def fov_sensitivity(df, fovs=(65, 76, 85)):
    """Скільки боксів потрапляє в кожну смугу при різних FOV."""
    rows = []
    for fov in fovs:
        c = add_distance(df, fov).band.value_counts()
        rows.append({"FOV": fov, **{k: int(c.get(k, 0)) for k in BANDS}})
    return pd.DataFrame(rows)
