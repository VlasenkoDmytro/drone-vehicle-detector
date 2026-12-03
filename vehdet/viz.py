"""Візуалізації для перевірки розмітки (усі функції повертають BGR-зображення)."""
from pathlib import Path

import cv2
from IPython.display import display
from PIL import Image

from . import distance

SRC_COLORS = {"both": (0, 200, 0), "yolo_only": (0, 0, 255), "dino_only": (0, 255, 255)}  # BGR
BAND_COLORS = {"0-200": (0, 200, 0), "200-400": (0, 140, 255), ">400": (160, 160, 160)}  # BGR
SRC_LETTER = {"both": "B", "yolo_only": "Y", "dino_only": "D"}


def show(img_bgr):
    display(Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))


def load_view(path, crop=None, max_side=1800):
    """Кадр (або його частина crop=(x1, y1, x2, y2)) зі зміною розміру до max_side.
    Повертає (зображення, (ox, oy), масштаб) для перерахунку координат боксів."""
    img = cv2.imread(str(path))
    ox, oy = 0, 0
    if crop:
        x1, y1, x2, y2 = crop
        img, ox, oy = img[y1:y2, x1:x2], x1, y1
    s = max_side / max(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s,
                     interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
    return img, (ox, oy), s


def _to_view(xyxy, origin, s):
    (ox, oy), (x1, y1, x2, y2) = origin, xyxy
    return (int((x1 - ox) * s), int((y1 - oy) * s)), (int((x2 - ox) * s), int((y2 - oy) * s))


def _visible(p1, p2, img):
    return not (p2[0] < 0 or p2[1] < 0 or p1[0] > img.shape[1] or p1[1] > img.shape[0])


def title_bar(img, text, scale=0.8):
    cv2.rectangle(img, (0, 0), (img.shape[1], 36), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
    return img


def draw_merged(frame_path, merged, title="", crop=None, max_side=1600, label_disputed=True):
    """Бокси злиття за джерелом: зелений both, червоний yolo_only, жовтий dino_only.
    Для спірних боксів підписує conf."""
    img, origin, s = load_view(frame_path, crop, max_side)
    counts = {k: 0 for k in SRC_COLORS}
    for b in merged:
        counts[b["source"]] += 1
        p1, p2 = _to_view(b["xyxy"], origin, s)
        if not _visible(p1, p2, img):
            continue
        col = SRC_COLORS[b["source"]]
        cv2.rectangle(img, p1, p2, col, 2)
        if label_disputed and b["source"] != "both":
            conf = b["conf_dino"] if b["source"] == "dino_only" else b["conf_yolo"]
            cv2.putText(img, f"{SRC_LETTER[b['source']]}{conf:.2f}", (p1[0], max(p1[1] - 4, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    counts_txt = " ".join(f"{k}={v}" for k, v in counts.items())
    return title_bar(img, f"{title} | {counts_txt}" if title else counts_txt), counts


def draw_distances(boxes, frame_path, video, fov_deg=None, crop=None, max_side=1800):
    """Над кожним боксом оцінена відстань і літера джерела (B / Y / D).
    Колір = смуга: зелений 0-200 м, помаранчевий 200-400 м, сірий понад 400 м."""
    img, origin, s = load_view(frame_path, crop, max_side)
    counts = {k: 0 for k in BAND_COLORS}
    for b in boxes.itertuples():
        d = distance.dist_from_size(video, max(b.w, b.h), fov_deg)
        band = distance.band_name(d)
        p1, p2 = _to_view((b.x1, b.y1, b.x2, b.y2), origin, s)
        if not _visible(p1, p2, img):
            continue
        counts[band] += 1
        col = BAND_COLORS[band]
        cv2.rectangle(img, p1, p2, col, 2)
        letter = SRC_LETTER.get(getattr(b, "source", ""), "")
        cv2.putText(img, f"{letter} {d:.0f}m".strip(), (p1[0], max(p1[1] - 4, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    fov = distance.FOV_LONG_DEG if fov_deg is None else fov_deg
    title = (f"{Path(frame_path).stem} | FOV={fov:.0f} f_px={distance.focal_px(video, fov):.0f} | "
             + "  ".join(f"{k}: {v}" for k, v in counts.items()))
    return title_bar(img, title, 0.75), counts
