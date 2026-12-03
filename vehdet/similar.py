"""Підказки для перевірки: рішення переносяться на схожі кропи (kNN за косинусною подібністю).

Кожен спірний бокс описується ембедингом кропа з контекстом (бекбон YOLO, ultralytics embed()).
Для нового бокса шукаємо k найсхожіших уже перевірених боксів з ІНШИХ кадрів; якщо вони
досить схожі (cos >= min_sim) і майже всі «не авто», пропонуємо «не авто».
Опційно сусіди беруться лише зі схожою оціненою відстанню (size_tol: у скільки разів може
відрізнятись відстань / розмір бокса).

Перевірка на 66 перевірених кадрах (leave-one-frame-out, yolo11x, k=5, cos >= 0.5;
частка «авто» серед 5 сусідів < p_drop):
    p_drop 0.2: ховається 21% спірних боксів, серед них 9% авто  (втрачено ~3% авто)
    p_drop 0.3: ховається 25%, серед них 12% авто                (втрачено ~5% авто)  <- обрано
    p_drop 0.4: ховається 31%, серед них 19% авто                (втрачено ~10% авто)
У віджеті показуються лише бокси, які вважаємо авто, тож бокси з підказкою відкидаються
без перегляду: пропустити кілька авто прийнятно заради швидкості перевірки.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

KEY_COLS = ["frame", "box_idx", "x1", "y1", "x2", "y2"]


def crop_for_embed(img, b, context=2.0, size=128):
    """Квадратний кроп навколо бокса (сторона = max(w, h) * context), без рамки, BGR."""
    H, W = img.shape[:2]
    cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
    s = int(round(max(b.x2 - b.x1, b.y2 - b.y1, 16) * context))
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    canvas = np.zeros((s, s, 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)


def _key(b):
    return f"{b.frame}|{int(b.box_idx)}|{b.x1:.1f},{b.y1:.1f},{b.x2:.1f},{b.y2:.1f}"


class CropIndex:
    """Ембединги кропів з кешем на диску (перераховуються лише нові або змінені бокси)."""

    def __init__(self, boxes, frames_dir="data/frames", cache="data/review/boxes/embeddings.npz",
                 model="yolo11x.pt", context=2.0, size=128, batch=64):
        self.frames_dir, self.cache = Path(frames_dir), Path(cache)
        self.model, self.context, self.size, self.batch = model, context, size, batch
        self.boxes = boxes.reset_index(drop=True)
        self.keys = [_key(b) for b in self.boxes.itertuples()]
        self._load_or_compute()

    def _params(self):
        return f"{self.model}|ctx={self.context}|size={self.size}"

    def _load_or_compute(self):
        feats = {}
        if self.cache.exists():
            z = np.load(self.cache, allow_pickle=False)
            if str(z["params"]) == self._params():
                feats = dict(zip(z["keys"].tolist(), z["feats"]))
        todo = [i for i, k in enumerate(self.keys) if k not in feats]
        if todo:
            from ultralytics import YOLO
            from tqdm.auto import tqdm
            mdl = YOLO(self.model)
            sub = self.boxes.iloc[todo]
            pbar = tqdm(total=len(todo), desc=f"ембединги кропів ({self.model})")
            for frame, g in sub.groupby("frame", sort=False):
                img = cv2.imread(str(self.frames_dir / g.video.iloc[0] / f"{frame}.jpg"))
                crops = [crop_for_embed(img, b, self.context, self.size) for b in g.itertuples()]
                embs = []
                for j in range(0, len(crops), self.batch):
                    embs += [e.cpu().numpy() for e in
                             mdl.embed(crops[j:j + self.batch], imgsz=self.size, verbose=False)]
                for b, e in zip(g.itertuples(), embs):
                    feats[_key(b)] = e.astype(np.float32)
                pbar.update(len(g))
            pbar.close()
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.cache, keys=np.array(list(feats)), feats=np.stack(list(feats.values())),
                     params=np.array(self._params()))
        X = np.stack([feats[k] for k in self.keys])
        X = X - X.mean(0)
        self.X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)
        self.pos = {(f, int(i)): n for n, (f, i) in enumerate(zip(self.boxes.frame, self.boxes.box_idx))}
        self.logsize = np.log(np.maximum(self.boxes[["w", "h"]].max(axis=1).values, 1.0))

    def suggest(self, query, labels, k=5, min_sim=0.5, p_drop=0.2, size_tol=None):
        """Підказки для боксів query (DataFrame з frame, box_idx).

        labels: {(frame, box_idx): True = авто / False = не авто} для вже перевірених боксів.
        Повертає DataFrame: frame, box_idx, p_car (зважена частка «авто» серед сусідів),
        top_sim (схожість найближчого), n_nb, hint ("drop" або "")."""
        lab_idx = [self.pos[key] for key in labels if key in self.pos]
        lab_y = np.array([labels[(self.boxes.frame[n], int(self.boxes.box_idx[n]))] for n in lab_idx],
                         dtype=float)
        lab_frame = self.boxes.frame.values[lab_idx]
        rows = []
        for f, i in zip(query.frame, query.box_idx):
            n = self.pos.get((f, int(i)))
            rec = {"frame": f, "box_idx": int(i), "p_car": np.nan, "top_sim": np.nan,
                   "n_nb": 0, "hint": ""}
            if n is None or not lab_idx:
                rows.append(rec)
                continue
            sims = self.X[lab_idx] @ self.X[n]
            ok = lab_frame != f                                  # лише інші кадри
            if size_tol:
                ok &= np.abs(self.logsize[lab_idx] - self.logsize[n]) <= np.log(size_tol)
            cand = np.where(ok)[0]
            if len(cand):
                top = cand[np.argsort(-sims[cand])[:k]]
                w = np.clip(sims[top], 0, None)
                p = float((w * lab_y[top]).sum() / w.sum()) if w.sum() > 0 else np.nan
                rec.update(p_car=p, top_sim=float(sims[top[0]]), n_nb=len(top))
                if sims[top[0]] >= min_sim and p < p_drop:
                    rec["hint"] = "drop"
            rows.append(rec)
        return pd.DataFrame(rows)


def labels_from_decisions(decisions):
    """decisions.json -> {(frame, box_idx): True/False} для спірних боксів, які переглянули."""
    out = {}
    for frame, rv in decisions.items():
        for i in rv.get("keep", []):
            out[(frame, int(i))] = True
        for i in rv.get("drop", []):
            out[(frame, int(i))] = False
    return out


def evaluate(index, decisions, **kw):
    """Якість підказок на вже перевірених кадрах: кожен кадр по черзі ховаємо й підказуємо
    за рештою (сусіди з того самого кадру й так виключені в suggest)."""
    labels = labels_from_decisions(decisions)
    q = pd.DataFrame([{"frame": f, "box_idx": i} for f, i in labels])
    s = index.suggest(q, labels, **kw)
    s["car"] = [labels[(f, i)] for f, i in zip(s.frame, s.box_idx)]
    hinted = s[s.hint == "drop"]
    return {"боксів": len(s), "частка авто": round(s.car.mean(), 3),
            "підказок 'не авто'": len(hinted),
            "з них справді не авто": round(1 - hinted.car.mean(), 3) if len(hinted) else None}


def suspicious_kept(videos, snapshot_csv="data/review/boxes/snapshot.csv",
                    labels_csv="data/review/labels_final.csv",
                    decisions_json="data/review/boxes/decisions.json",
                    cache="data/review/boxes/embeddings.npz", k=5, p_car_max=0.3):
    """Прийняті бокси, схожі на відкинуті: k найсхожіших уже вирішених кропів з ІНШИХ кадрів
    здебільшого «не авто» (зважена частка авто < p_car_max). Так шукаються систематичні
    помилки, які пропустила перша перевірка (напр. "both" приймались без перегляду).
    Повертає DataFrame video, frame, box_idx, origin, w, h, p_car, top_sim (за p_car)."""
    import json
    snap = pd.read_csv(snapshot_csv)
    snap["w"], snap["h"] = snap.x2 - snap.x1, snap.y2 - snap.y1
    fin = pd.read_csv(labels_csv)
    q = fin[fin.video.isin(videos) & (fin.origin != "manual")][["video", "frame", "box_idx", "origin", "w", "h"]]
    labels = labels_from_decisions(json.loads(Path(decisions_json).read_text(encoding="utf-8")))
    s = CropIndex(snap, cache=cache).suggest(q, labels, k=k, min_sim=0.0, p_drop=p_car_max)
    r = q.merge(s.drop(columns=["hint", "n_nb"]), on=["frame", "box_idx"])
    return r[r.p_car < p_car_max].sort_values(["frame", "box_idx"]).reset_index(drop=True)
