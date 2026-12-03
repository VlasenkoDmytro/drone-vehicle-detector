"""Датасет тайлів для навчання детектора.

Кадри не стискаємо (див. «Бюджет пікселів» у README): ріжемо тайли tile x tile з повної
роздільності. Розбиття train / val по відео, щоб val був справді відкладеним.
"""
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from . import distance
from .tiling import tile_grid


def read_yolo_txt(path, W, H):
    """YOLO txt (нормалізовані cx, cy, w, h) -> масив xyxy у пікселях."""
    boxes = []
    for line in Path(path).read_text().splitlines():
        _, cx, cy, w, h = map(float, line.split())
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return np.array(boxes, dtype=float).reshape(-1, 4)


def build_tiles(labels_dir="data/labels", frames_dir="data/frames", out_dir="data/tiles",
                val_videos=("train_B",), tile=640, overlap=0.2, min_vis=0.4, neg_keep=0.3,
                seed=0):
    """Перебудовує out_dir: images/{train,val}, labels/{train,val}, vehicle.yaml.

    min_vis:  бокс потрапляє в тайл, якщо в ньому видно >= цієї частки площі бокса
    neg_keep: частка порожніх тайлів, які лишаємо (фон, щоб модель вчилась не бачити зайвого)
    Повертає (шлях до vehicle.yaml, таблиця боксів у тайлах зі смугами)."""
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = np.random.default_rng(seed)
    stats = []
    for txt in sorted(Path(labels_dir).rglob("*.txt")):
        video, frame = txt.parent.name, txt.stem
        split = "val" if video in val_videos else "train"
        img = cv2.imread(str(Path(frames_dir) / video / f"{frame}.jpg"))
        H, W = img.shape[:2]
        boxes = read_yolo_txt(txt, W, H)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        for x0, y0 in tile_grid(W, H, tile, overlap):
            cut = boxes.copy()
            cut[:, [0, 2]] = cut[:, [0, 2]].clip(x0, x0 + tile) - x0
            cut[:, [1, 3]] = cut[:, [1, 3]].clip(y0, y0 + tile) - y0
            vis = (cut[:, 2] - cut[:, 0]) * (cut[:, 3] - cut[:, 1]) / np.maximum(areas, 1e-6)
            cut, src = cut[vis >= min_vis], boxes[vis >= min_vis]
            if len(cut) == 0 and rng.random() > neg_keep:
                continue
            name = f"{frame}_{x0}_{y0}"
            (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
            (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"),
                        img[y0:y0 + tile, x0:x0 + tile], [cv2.IMWRITE_JPEG_QUALITY, 95])
            with open(out_dir / "labels" / split / f"{name}.txt", "w") as f:
                for x1, y1, x2, y2 in cut:
                    f.write(f"0 {(x1 + x2) / 2 / tile:.6f} {(y1 + y2) / 2 / tile:.6f} "
                            f"{(x2 - x1) / tile:.6f} {(y2 - y1) / tile:.6f}\n")
            for b in src:   # смуга за розміром бокса в повному кадрі
                band = distance.band_of(video, max(b[2] - b[0], b[3] - b[1]))
                stats.append({"split": split, "video": video, "tile": name, "band": band})
            if len(cut) == 0:
                stats.append({"split": split, "video": video, "tile": name, "band": "порожній"})

    data_yaml = out_dir / "vehicle.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(out_dir.resolve()), "train": "images/train", "val": "images/val",
        "names": {0: "vehicle"}}, allow_unicode=True))
    return data_yaml, pd.DataFrame(stats)
