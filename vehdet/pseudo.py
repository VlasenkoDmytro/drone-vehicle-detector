"""Псевдорозмітка двома незалежними моделями: YOLO11x + SAHI і Grounding DINO.

Обидві функції пропускають кадри, для яких результат уже є (DINO: лише якщо
параметри збігаються), тож їх можна безпечно перезапускати після додавання кадрів.
"""
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm

from .tiling import tile_grid

VEHICLE_CLASSES = {2, 3, 5, 7}   # COCO: car, motorcycle, bus, truck


def default_device(cuda="cuda:0"):
    return cuda if torch.cuda.is_available() else "cpu"


# ---------------- YOLO11x + SAHI ----------------

def run_yolo_sahi(image_paths, json_dir, txt_dir=None, model_path="yolo11x.pt",
                  conf=0.15, slice_size=1280, overlap=0.2, classes=VEHICLE_CLASSES, device=None):
    """Тайловий інференс YOLO через SAHI. Пише json_dir/<відео>/<кадр>.json
    (cls, conf, xyxy) і, якщо задано txt_dir, YOLO txt з одним класом."""
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    image_paths = sorted(image_paths)
    todo = [p for p in image_paths
            if not (Path(json_dir) / p.parent.name / f"{p.stem}.json").exists()
            or (txt_dir and not (Path(txt_dir) / p.parent.name / f"{p.stem}.txt").exists())]
    print(f"Кадрів: {len(image_paths)}, рахуємо: {len(todo)}")
    if not todo:
        return

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=str(model_path),
        confidence_threshold=conf, device=device or default_device())

    for image_path in tqdm(todo, desc="YOLO+SAHI"):
        video = image_path.parent.name
        result = get_sliced_prediction(
            image=str(image_path), detection_model=model,
            slice_height=slice_size, slice_width=slice_size,
            overlap_height_ratio=overlap, overlap_width_ratio=overlap,
            postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
            postprocess_match_threshold=0.5, verbose=0)
        preds = [p for p in result.object_prediction_list if int(p.category.id) in classes]
        width, height = Image.open(image_path).size

        boxes = []
        for p in preds:
            x1, y1, x2, y2 = p.bbox.to_xyxy()
            boxes.append({"cls": int(p.category.id), "conf": float(p.score.value),
                          "xyxy": [float(x1), float(y1), float(x2), float(y2)]})

        if txt_dir:
            txt_path = Path(txt_dir) / video / f"{image_path.stem}.txt"
            txt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(txt_path, "w", encoding="utf-8") as f:
                for b in boxes:
                    x1, y1, x2, y2 = b["xyxy"]
                    f.write(f"0 {((x1 + x2) / 2) / width:.6f} {((y1 + y2) / 2) / height:.6f} "
                            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n")

        json_path = Path(json_dir) / video / f"{image_path.stem}.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps({
            "model": "yolo11x+sahi",
            "meta": {"conf": conf, "slice": slice_size, "overlap": overlap},
            "boxes": boxes,
        }))
    print("YOLO done.")


# ---------------- Grounding DINO ----------------

_DINO_CACHE = {}


def _load_dino(model_id, device):
    key = (model_id, device)
    if key not in _DINO_CACHE:
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        _DINO_CACHE[key] = (processor, model)
    return _DINO_CACHE[key]


@torch.no_grad()
def _dino_batch(processor, model, device, tiles, prompt, box_thr, text_thr):
    inputs = processor(images=tiles, text=[prompt] * len(tiles),
                       return_tensors="pt", padding=True).to(device)
    outputs = model(**inputs)
    sizes = [t.size[::-1] for t in tiles]  # (h, w)
    try:
        return processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=box_thr, text_threshold=text_thr,
            target_sizes=sizes)
    except TypeError:  # старіші версії transformers
        return processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=box_thr, text_threshold=text_thr,
            target_sizes=sizes)


def merge_ios(boxes, thr):
    """Greedy-злиття за IOS (intersection / менша площа), лишаємо вищий conf."""
    boxes = sorted(boxes, key=lambda b: -b["conf"])
    kept = []
    for b in boxes:
        ax1, ay1, ax2, ay2 = b["xyxy"]
        area_a = (ax2 - ax1) * (ay2 - ay1)
        dup = False
        for k in kept:
            bx1, by1, bx2, by2 = k["xyxy"]
            iw = max(0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0, min(ay2, by2) - max(ay1, by1))
            area_b = (bx2 - bx1) * (by2 - by1)
            if iw * ih / max(min(area_a, area_b), 1e-9) > thr:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def run_dino(image_paths, out_dir, model_id="IDEA-Research/grounding-dino-tiny",
             prompt="car . truck . bus . van .", box_thr=0.25, text_thr=0.2,
             tile=640, overlap=0.2, batch=8, merge_thr=0.6, max_box_frac=0.6, device=None):
    """Grounding DINO на тайлах. Пише out_dir/<відео>/<кадр>.json (label, conf, xyxy).
    Кадр пропускається, лише якщо JSON уже пораховано з тими самими параметрами.
    merge_thr: злиття дублів з перекриття тайлів (IOS).
    max_box_frac: відкидаємо "груповані" бокси, більші за цю частку тайла."""
    meta = {"prompt": prompt, "box_thr": box_thr, "text_thr": text_thr,
            "tile": tile, "overlap": overlap}
    image_paths = sorted(image_paths)

    def done(p):
        out = Path(out_dir) / p.parent.name / f"{p.stem}.json"
        if not out.exists():
            return False
        old = json.loads(out.read_text()).get("meta", {})
        return all(old.get(k) == v for k, v in meta.items())

    todo = [p for p in image_paths if not done(p)]
    print(f"Кадрів: {len(image_paths)}, рахуємо: {len(todo)}")
    if not todo:
        return

    device = device or default_device("cuda")
    processor, model = _load_dino(model_id, device)
    for image_path in tqdm(todo, desc="Grounding DINO"):
        image = Image.open(image_path).convert("RGB")
        W, H = image.size
        origins = tile_grid(W, H, tile, overlap)
        tiles = [image.crop((x0, y0, x0 + tile, y0 + tile)) for x0, y0 in origins]

        boxes = []
        for i in range(0, len(tiles), batch):
            results = _dino_batch(processor, model, device, tiles[i:i + batch],
                                  prompt, box_thr, text_thr)
            for (x0, y0), r in zip(origins[i:i + batch], results):
                labels = r.get("text_labels", r.get("labels"))
                for score, box, label in zip(r["scores"], r["boxes"], labels):
                    x1, y1, x2, y2 = box.tolist()
                    if (x2 - x1) > max_box_frac * tile or (y2 - y1) > max_box_frac * tile:
                        continue
                    boxes.append({"label": str(label), "conf": float(score),
                                  "xyxy": [x1 + x0, y1 + y0, x2 + x0, y2 + y0]})

        out = Path(out_dir) / image_path.parent.name / f"{image_path.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"model": model_id, "meta": meta,
                                   "boxes": merge_ios(boxes, merge_thr)}))
    print("DINO done.")
