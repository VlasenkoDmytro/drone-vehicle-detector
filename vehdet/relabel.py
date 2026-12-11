"""Переразмітка val поверх попередньої версії (експеримент «розмітка з використанням треків»).

Попередня розмітка (data/labels/<video>/*.txt) не змінюється: правки пишуться окремим JSON,
а нова версія збирається з попередньої + правок (export).

Формат правок (ключ — кадр; індекси боксів — номер рядка в txt попередньої версії):
{
  "meta": {"video": "train_B", "base": "data/labels"},
  "frames": {
    "train_B_0003.00s": {
      "add":    [{"box": [x1, y1, x2, y2], "origin": "manual"}],   # пропущене авто
      "fix":    {"5": [x1, y1, x2, y2]},                            # нова рамка бокса 5
      "drop":   [3],                                                # бокс 3 — не авто
      "dup":    [6],                                                # бокс 6 — дублікат іншого бокса
      "doubt":  [7],                                                # бокс 7 — сумнівний (зона ігнорування)
      "doubt_add": [{"box": [...], "origin": "manual"}],            # нова сумнівна зона
      "keep":   [4],                                                # бокс 4 підтверджено як авто
                                                                    # (лише для пам'яті рішень, на GT не впливає)
      "auto":   [{"action": "drop", "idx": 3}],                    # рішення, застосовані автоматично з
                                                                    # пам'яті (уже враховані в drop / doubt)
      "seen": [0, 1, 2]                                             # переглянуті тайли
    }
  }
}
Сумнівні об'єкти — зони ігнорування, як в eval (evaluate.apply_ignore): детекції в них
не рахуються ні як влучання, ні як хибні спрацювання.
"""
import json
from pathlib import Path

from . import distance


def grid_tiles(W, H, cols, rows, overlap=64):
    """Тайли (x1, y1, x2, y2) сітки cols x rows з перекриттям overlap px."""
    tw, th = W / cols, H / rows
    out = []
    for r in range(rows):
        for c in range(cols):
            out.append((max(0, int(c * tw - overlap)), max(0, int(r * th - overlap)),
                        min(W, int((c + 1) * tw + overlap)), min(H, int((r + 1) * th + overlap))))
    return out


def load_base(labels_dir, video, frame):
    """Бокси попередньої версії кадру в пікселях, у порядку рядків txt."""
    W, H = distance.frame_size(video)
    txt = Path(labels_dir) / video / f"{frame}.txt"
    boxes = []
    if txt.exists():
        for line in txt.read_text().split("\n"):
            if line.strip():
                _, cx, cy, w, h = map(float, line.split())
                boxes.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return boxes


def load_edits(path, video, base="data/labels"):
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"meta": {"video": video, "base": base}, "frames": {}}


def save_edits(edits, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(edits, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def frame_edits(edits, frame):
    fe = edits["frames"].setdefault(frame, {})
    for k, v in (("add", []), ("fix", {}), ("drop", []), ("dup", []), ("doubt", []), ("doubt_add", []), ("keep", []),
                 ("auto", []), ("seen", [])):
        fe.setdefault(k, v)
    return fe


def apply(base_boxes, fe):
    """Попередні бокси + правки кадру -> (бокси нової версії, зони ігнорування)."""
    boxes, ignore = [], []
    for i, b in enumerate(base_boxes):
        if i in fe.get("drop", []) or i in fe.get("dup", []):
            continue
        b = fe.get("fix", {}).get(str(i), b)
        (ignore if i in fe.get("doubt", []) else boxes).append(list(b))
    boxes += [a["box"] for a in fe.get("add", [])]
    ignore += [a["box"] for a in fe.get("doubt_add", [])]
    return boxes, ignore


def export(edits_path, out_dir, frames, labels_dir="data/labels"):
    """Нова версія: out_dir/<video>/<frame>.txt (YOLO) і out_dir/ignore.json
    ({frame: [[x1, y1, x2, y2], ...]}, як data/review/eval/ignore_eval.json).
    Повертає підсумок правок."""
    edits = load_edits(edits_path, None)
    video = edits["meta"]["video"]
    W, H = distance.frame_size(video)
    out = Path(out_dir) / video
    out.mkdir(parents=True, exist_ok=True)
    ignore_all, stats = {}, dict(base=0, add=0, fix=0, drop=0, dup=0, doubt=0, doubt_add=0, final=0)
    for frame in frames:
        base = load_base(labels_dir, video, frame)
        fe = edits["frames"].get(frame, {})
        boxes, ignore = apply(base, fe)
        lines = [f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
                 for x1, y1, x2, y2 in boxes]
        (out / f"{frame}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        if ignore:
            ignore_all[frame] = ignore
        stats["base"] += len(base)
        stats["final"] += len(boxes)
        for k in ("add", "fix", "drop", "dup", "doubt", "doubt_add"):
            stats[k] += len(fe.get(k, []))
    (Path(out_dir) / "ignore.json").write_text(json.dumps(ignore_all, indent=1))
    return stats
