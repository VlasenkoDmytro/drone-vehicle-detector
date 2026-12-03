"""Зіставлення й злиття боксів YOLO і Grounding DINO."""
import json
from pathlib import Path

import pandas as pd


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(yolo_boxes, dino_boxes, thr):
    """Greedy-зіставлення 1 до 1 за спаданням IoU.
    Порядок результату: спершу both, потім yolo_only, потім dino_only.
    Для both геометрія береться з YOLO (точніша на дрібних авто)."""
    pairs = sorted(((iou(y["xyxy"], d["xyxy"]), i, j)
                    for i, y in enumerate(yolo_boxes)
                    for j, d in enumerate(dino_boxes)), reverse=True)
    used_y, used_d, merged = set(), set(), []
    for score, i, j in pairs:
        if score < thr:
            break
        if i in used_y or j in used_d:
            continue
        used_y.add(i)
        used_d.add(j)
        merged.append({"source": "both", "xyxy": yolo_boxes[i]["xyxy"],
                       "conf_yolo": yolo_boxes[i]["conf"], "conf_dino": dino_boxes[j]["conf"],
                       "iou": score})
    for i, y in enumerate(yolo_boxes):
        if i not in used_y:
            merged.append({"source": "yolo_only", "xyxy": y["xyxy"],
                           "conf_yolo": y["conf"], "conf_dino": None, "iou": None})
    for j, d in enumerate(dino_boxes):
        if j not in used_d:
            merged.append({"source": "dino_only", "xyxy": d["xyxy"],
                           "conf_yolo": None, "conf_dino": d["conf"], "iou": None})
    return merged


def load_boxes(path):
    return json.loads(Path(path).read_text())["boxes"]


def frame_pairs(yolo_dir, dino_dir):
    """(відео, кадр, бокси YOLO, бокси DINO) для кадрів, де є обидві розмітки."""
    for yp in sorted(Path(yolo_dir).rglob("*.json")):
        dp = Path(dino_dir) / yp.parent.name / yp.name
        if dp.exists():
            yield yp.parent.name, yp.stem, load_boxes(yp), load_boxes(dp)


def merge_frame(yolo_dir, dino_dir, video, stem, dino_min_conf, iou_thr):
    yb = load_boxes(Path(yolo_dir) / video / f"{stem}.json")
    db = [b for b in load_boxes(Path(dino_dir) / video / f"{stem}.json")
          if b["conf"] >= dino_min_conf]
    return match(yb, db, iou_thr)


def merge_dirs(yolo_dir, dino_dir, merged_dir, csv_path, dino_min_conf=0.25, iou_thr=0.4):
    """Зводить усі кадри: merged_dir/<відео>/<кадр>.json + одна таблиця csv_path.
    box_idx = порядок бокса в злитті кадру (both, yolo_only, dino_only)."""
    rows = []
    for video, stem, yb, db in frame_pairs(yolo_dir, dino_dir):
        merged = match(yb, [b for b in db if b["conf"] >= dino_min_conf], iou_thr)
        out = Path(merged_dir) / video / f"{stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"dino_min_conf": dino_min_conf, "iou_thr": iou_thr,
                                   "boxes": merged}))
        for i, b in enumerate(merged):
            x1, y1, x2, y2 = b["xyxy"]
            rows.append({"video": video, "frame": stem, "box_idx": i, "source": b["source"],
                         "conf_yolo": b["conf_yolo"], "conf_dino": b["conf_dino"],
                         "iou": b["iou"], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                         "w": x2 - x1, "h": y2 - y1,
                         "size": ((x2 - x1) * (y2 - y1)) ** 0.5})
    df = pd.DataFrame(rows)
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def threshold_grid(yolo_dir, dino_dir, conf_list=(0.25, 0.30, 0.35, 0.40, 0.50), iou_thr=0.4):
    """Скільки боксів both / yolo_only / dino_only при різних порогах conf для DINO."""
    pairs = [(yb, db) for _, _, yb, db in frame_pairs(yolo_dir, dino_dir)]
    rows = []
    for thr in conf_list:
        tot = {"both": 0, "yolo_only": 0, "dino_only": 0}
        for yb, db in pairs:
            for m in match(yb, [b for b in db if b["conf"] >= thr], iou_thr):
                tot[m["source"]] += 1
        rows.append({"dino_min_conf": thr, **tot})
    return pd.DataFrame(rows)
