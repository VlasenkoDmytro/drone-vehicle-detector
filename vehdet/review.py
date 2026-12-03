"""Перевірка й виправлення псевдорозмітки (розділ 7 ноутбука).

ReviewSession:
    summary()   черга перевірки: прапорці, пріоритет, порядок кадрів
    sheets()    листи кропів спірних боксів
    overview()  кадр з координатною сіткою (пошук пропущених авто, координати для fix / add)
    widget()    клікабельні кропи: «авто» <-> «не авто», рішення в decisions.json;
                hints=... пропонує «не авто» за схожими вже перевіреними кропами (similar.py)
    export()    YOLO txt + labels_final.csv + підрахунок правок

Рішення прив'язані до box_idx (порядок бокса в злитті кадру). snapshot.csv фіксує
бокси кожного кадру на момент перевірки; якщо в перевіреному кадрі бокси змінились,
експорт зупиняється.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image

from . import distance

SNAP_COLS = ["video", "frame", "box_idx", "source", "x1", "y1", "x2", "y2"]
SRC_COLORS = {       # RGB
    "both": (0, 200, 0),
    "yolo_only": (255, 0, 0),
    "dino_only": (255, 200, 0),
    "added": (255, 0, 255),
    "fixed": (0, 120, 255),
    "dropped": (150, 150, 150),
}
LETTER = {"both": "B", "yolo_only": "Y", "dino_only": "D"}
LABEL_H = 18


def video_of(frame):
    return frame.rsplit("_", 1)[0]          # "train_A_0000.00s" -> "train_A"


def box_conf(b):
    return b.conf_yolo if pd.notna(b.conf_yolo) else b.conf_dino


def same_boxes(a, b, frame):
    return (a[a.frame == frame].reset_index(drop=True)
            .equals(b[b.frame == frame].reset_index(drop=True)))


def resolve_frame(boxes, rv):
    """Застосовує рішення до боксів одного кадру. Повертає (final, dropped, undecided).

    rv: {"drop": [...], "keep": [...] або "rest", "fix": {idx: xyxy}, "add": [xyxy, ...]}
    Бокси both приймаються за замовчуванням; спірні без рішення -> undecided."""
    drop, keep, fix = rv.get("drop", []), rv.get("keep", []), rv.get("fix", {})
    if drop == "rest" and keep == "rest":
        raise ValueError('"rest" можна вказати тільки в одному з полів keep / drop')
    drop_set = set() if drop == "rest" else set(drop)
    keep_set = set() if keep == "rest" else set(keep)
    known = set(boxes.box_idx)
    for i in drop_set | keep_set | set(fix):
        if i not in known:
            raise ValueError(f"box_idx {i} немає в цьому кадрі")
    if drop_set & keep_set:
        raise ValueError(f"box_idx {sorted(drop_set & keep_set)} одночасно в keep і drop")

    final, dropped, undecided = [], [], []
    for b in boxes.itertuples():
        i = b.box_idx
        if i in drop_set:
            is_keep = False
        elif i in keep_set or b.source == "both":
            is_keep = True
        elif keep == "rest":
            is_keep = True
        elif drop == "rest":
            is_keep = False
        else:
            undecided.append(i)
            continue
        rec = {"box_idx": i, "source": b.source, "fixed": i in fix,
               "xyxy": tuple(float(v) for v in fix.get(i, (b.x1, b.y1, b.x2, b.y2)))}
        if is_keep:
            final.append(rec)
        elif i in fix:
            raise ValueError(f"box_idx {i} одночасно в drop і fix")
        else:
            dropped.append(rec)
    for xyxy in rv.get("add", []):
        final.append({"box_idx": None, "source": "added", "fixed": False,
                      "xyxy": tuple(float(v) for v in xyxy)})
    return final, dropped, undecided


def load_manual(path):
    """MANUAL з JSON-файлу ({frame: {"add": [...], "fix": {idx: xyxy}}}); ключі fix -> int."""
    path = Path(path)
    if not path.exists():
        return {}
    manual = json.loads(path.read_text(encoding="utf-8"))
    for rv in manual.values():
        if "fix" in rv:
            rv["fix"] = {int(k): v for k, v in rv["fix"].items()}
    return manual


class ReviewSession:
    """Пріоритет перевірки (що підозріліше, те раніше). Прапорці:
        N  ближче near_m: бокс завеликий для легковика (вантажівка, автобус, бокс на групу авто)
        F  далі far_m: крихітний бокс (шум або справді далеке авто)
        S  витягнута форма (max/min > max_aspect), не схожа на одне авто
        U  conf ближче до порогу моделі, ніж uncert (модель сама не впевнена)
    prio = w_anomaly * #(N, F, S) + w_uncert * U + w_band * [200-400 м] + (1 - conf)
    """

    def __init__(self, merged_csv="data/pseudo/merged_boxes.csv", frames_dir="data/frames",
                 review_dir="data/review/boxes", show_sources=("yolo_only", "dino_only"),
                 revisit_reviewed=False, near_m=40, far_m=600, max_aspect=3.5, uncert=0.05,
                 thresholds=None, weights=(3, 2, 1), context=3.0, cell=160, cols=8,
                 crop_order="conf"):
        self.merged_csv = Path(merged_csv)
        self.frames_dir = Path(frames_dir)
        self.review_dir = Path(review_dir)
        self.review_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot = self.review_dir / "snapshot.csv"
        self.decisions_json = self.review_dir / "decisions.json"
        self.show_sources = tuple(show_sources)
        self.revisit = revisit_reviewed
        self.near_m, self.far_m, self.max_aspect, self.uncert = near_m, far_m, max_aspect, uncert
        self.thresholds = thresholds or {"conf_yolo": 0.15, "conf_dino": 0.25}
        self.w_anomaly, self.w_uncert, self.w_band = weights
        self.context, self.cell, self.cols = context, cell, cols
        self.crop_order = crop_order      # порядок кропів у кадрі: "conf" (менший conf першим) або "prio"
        self.manual = {}

        self.df = pd.read_csv(self.merged_csv)
        self.reviewed = set(self.load_decisions())
        self._add_priority()
        self._build_queue()
        self._update_snapshot()

    # ---------- дані ----------

    def load_decisions(self):
        if self.decisions_json.exists():
            return json.loads(self.decisions_json.read_text(encoding="utf-8"))
        return {}

    def build_review(self, manual=None):
        """decisions.json (keep / drop з кліків) + manual (fix / add) -> рішення по кадрах."""
        if manual is not None:
            self.manual = manual
        dec = self.load_decisions()
        review = {}
        for frame in set(dec) | set(self.manual):
            rv = {"keep": dec.get(frame, {}).get("keep", []),
                  "drop": dec.get(frame, {}).get("drop", [])}
            rv.update(self.manual.get(frame, {}))
            review[frame] = rv
        return review

    def _flags(self, b):
        d = distance.dist_from_size(b.video, max(b.w, b.h))
        flags = ""
        if d < self.near_m:
            flags += "N"
        if d > self.far_m:
            flags += "F"
        if max(b.w, b.h) / max(min(b.w, b.h), 1.0) > self.max_aspect:
            flags += "S"
        if any(pd.notna(getattr(b, c)) and getattr(b, c) - t < self.uncert
               for c, t in self.thresholds.items()):
            flags += "U"
        return d, flags

    def _add_priority(self):
        df = self.df
        df[["dist_m", "marks"]] = pd.DataFrame([self._flags(b) for b in df.itertuples()],
                                               index=df.index)
        df["prio"] = (self.w_anomaly * df.marks.str.count("[NFS]")
                      + self.w_uncert * df.marks.str.count("U")
                      + self.w_band * df.dist_m.between(200, 400, inclusive="left")
                      + (1 - df.conf_yolo.fillna(df.conf_dino)))

    def _build_queue(self):
        df = self.df
        in_queue = df.source.isin(self.show_sources)
        if not self.revisit:
            in_queue &= ~df.frame.isin(self.reviewed)
        self.queue = df[in_queue].sort_values("prio", ascending=False)
        self.queue[["video", "frame", "box_idx", "source", "dist_m", "marks", "prio"]].round(2) \
            .to_csv(self.review_dir / "review_queue.csv", index=False)
        self.frame_order = (self.queue.groupby("frame")
                            .agg(boxes=("prio", "size"),
                                 flagged=("marks", lambda s: int((s != "").sum())),
                                 prio_sum=("prio", "sum"))
                            .sort_values("prio_sum", ascending=False).round(1))
        rest = (set(df.frame) - set(self.frame_order.index)
                - (set() if self.revisit else self.reviewed))
        self.frames = list(self.frame_order.index) + sorted(rest)

    def _update_snapshot(self):
        """Нові кадри дописуємо; перевірені лишаються такими, як були під час перевірки."""
        cur = self.df[SNAP_COLS]
        if self.snapshot.exists():
            snap = pd.read_csv(self.snapshot)
            changed = {f for f in set(snap.frame) & set(cur.frame) if not same_boxes(snap, cur, f)}
            if changed & self.reviewed:
                print("УВАГА: змінились бокси у вже перевірених кадрах, їхні рішення можуть "
                      "вказувати не на ті бокси:", sorted(changed & self.reviewed))
            refresh = (changed - self.reviewed) | (set(cur.frame) - set(snap.frame))
            snap = pd.concat([snap[~snap.frame.isin(refresh)], cur[cur.frame.isin(refresh)]])
        else:
            snap = cur
        snap.sort_values(["video", "frame", "box_idx"]).to_csv(self.snapshot, index=False)

    def load_rgb(self, frame):
        img = cv2.imread(str(self.frames_dir / video_of(frame) / f"{frame}.jpg"))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ---------- 7.1 черга й листи кропів ----------

    def summary(self):
        q = self.queue
        print(f"Уже перевірені кадри: {len(self.reviewed)}"
              + (" (показуються знову)" if self.revisit else " (у черзі їх немає)"))
        print(f"Черга: {len(q)} боксів, з прапорцями {int((q.marks != '').sum())}. "
              f"N <{self.near_m} м, F >{self.far_m} м, S форма, U conf біля порогу")
        display(q.marks.replace("", "-").value_counts().rename("boxes").to_frame().T)
        display(self.frame_order)

    def crop_box(self, img, b):
        H, W = img.shape[:2]
        cx, cy = (b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2
        s = int(round(max(b.x2 - b.x1, b.y2 - b.y1, 16) * self.context))
        x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
        canvas = np.zeros((s, s, 3), np.uint8)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
        if sx1 > sx0 and sy1 > sy0:
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        k = self.cell / s
        canvas = cv2.resize(canvas, (self.cell, self.cell),
                            interpolation=cv2.INTER_LINEAR if k > 1 else cv2.INTER_AREA)
        p1 = (int((b.x1 - x0) * k), int((b.y1 - y0) * k))
        p2 = (int((b.x2 - x0) * k), int((b.y2 - y0) * k))
        cv2.rectangle(canvas, p1, p2, SRC_COLORS[b.source], 1)
        return canvas

    def _frame_boxes(self, frame, sources=None):
        df = self.df
        boxes = df[(df.frame == frame) & df.source.isin(sources or self.show_sources)]
        if self.crop_order == "conf":       # conf, який підписаний на кнопці (YOLO, якщо є, інакше DINO)
            return boxes.assign(_c=boxes.conf_yolo.fillna(boxes.conf_dino)).sort_values("_c")
        return boxes.sort_values("prio", ascending=False)

    def frame_sheet(self, frame):
        boxes = self._frame_boxes(frame)
        if boxes.empty:
            return None, 0
        img = self.load_rgb(frame)
        cell, cols = self.cell, self.cols
        rows = (len(boxes) + cols - 1) // cols
        sheet = np.full((rows * (cell + LABEL_H), cols * cell, 3), 255, np.uint8)
        for k, b in enumerate(boxes.itertuples()):
            r, c = divmod(k, cols)
            y, x = r * (cell + LABEL_H), c * cell
            sheet[y:y + cell, x:x + cell] = self.crop_box(img, b)
            if b.marks:   # підозрілий бокс: червона рамка
                cv2.rectangle(sheet, (x, y), (x + cell - 1, y + cell - 1), (255, 0, 0), 3)
            else:
                cv2.rectangle(sheet, (x, y), (x + cell - 1, y + cell - 1), (255, 255, 255), 1)
            text = f"{b.box_idx} {LETTER[b.source]} {box_conf(b):.2f} {max(b.w, b.h):.0f}px {b.marks}"
            cv2.putText(sheet, text, (x + 3, y + cell + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        return sheet, len(boxes)

    def sheets(self, frames=None, show=True):
        """Листи кропів від найпідозріліших кадрів; зберігаються в review_dir."""
        for frame in frames or self.frames:
            sheet, n = self.frame_sheet(frame)
            if sheet is None:
                print(f"{frame}: спірних боксів немає")
                continue
            Image.fromarray(sheet).save(self.review_dir / f"{frame}.jpg", quality=92)
            print(f"{frame}: {n} боксів ({', '.join(self.show_sources)})")
            if show:
                display(Image.fromarray(sheet))

    # ---------- 7.2 огляд кадру ----------

    def overview(self, frame=None, region=None, grid=200, max_side=1800, show=True):
        """Кадр з координатною сіткою. Якщо кадр уже має рішення: сірий = drop,
        синій = fix, пурпурний = add, решта кольорів = джерело бокса."""
        frame = frame or sorted(self.df.frame.unique())[0]
        boxes = self.df[self.df.frame == frame]
        img = self.load_rgb(frame)
        H, W = img.shape[:2]
        ox, oy, ex, ey = region if region else (0, 0, W, H)
        img = img[oy:ey, ox:ex]
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s,
                         interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)

        for gx in range((ox // grid + 1) * grid, ex, grid):
            x = int((gx - ox) * s)
            cv2.line(img, (x, 0), (x, img.shape[0]), (255, 255, 255), 1)
            cv2.putText(img, str(gx), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        for gy in range((oy // grid + 1) * grid, ey, grid):
            y = int((gy - oy) * s)
            cv2.line(img, (0, y), (img.shape[1], y), (255, 255, 255), 1)
            cv2.putText(img, str(gy), (2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        rv = self.build_review().get(frame)
        if rv is None:
            items = [(b.box_idx, b.source, (b.x1, b.y1, b.x2, b.y2)) for b in boxes.itertuples()]
            status = "не перевірено"
        else:
            final, dropped, undecided = resolve_frame(boxes, rv)
            items = [(r["box_idx"], "dropped", r["xyxy"]) for r in dropped]
            items += [(r["box_idx"] if r["box_idx"] is not None else "+",
                       "fixed" if r["fixed"] else r["source"], r["xyxy"]) for r in final]
            und = boxes[boxes.box_idx.isin(undecided)]
            items += [(b.box_idx, b.source, (b.x1, b.y1, b.x2, b.y2)) for b in und.itertuples()]
            status = f"рішення: {len(final)} у фіналі, {len(dropped)} drop, {len(undecided)} без рішення"

        for idx, kind, (x1, y1, x2, y2) in items:
            p1 = (int((x1 - ox) * s), int((y1 - oy) * s))
            p2 = (int((x2 - ox) * s), int((y2 - oy) * s))
            if p2[0] < 0 or p2[1] < 0 or p1[0] > img.shape[1] or p1[1] > img.shape[0]:
                continue
            col = SRC_COLORS[kind]
            cv2.rectangle(img, p1, p2, col, 1 if kind == "dropped" else 2)
            cv2.putText(img, str(idx), (p1[0], max(p1[1] - 3, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

        title = f"{frame} | region={region} | {status}"
        cv2.rectangle(img, (0, img.shape[0] - 26), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
        cv2.putText(img, title, (8, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)
        if show:
            display(Image.fromarray(img))
        return img

    # ---------- 7.3 віджет ----------

    def crop_index(self, **kw):
        """Ембединги кропів спірних боксів (кеш у review_dir/embeddings.npz)."""
        from .similar import CropIndex
        if getattr(self, "_crop_index", None) is None:
            boxes = self.df[self.df.source.isin(self.show_sources)]
            self._crop_index = CropIndex(boxes, self.frames_dir,
                                         self.review_dir / "embeddings.npz", **kw)
        return self._crop_index

    def widget(self, manual=None, hints=None, show_all=None, recheck_hinted=None,
               recheck_kept=None, kept_dist=None, kept_only=None):
        """Клік по кнопці під кропом перемикає «✓ авто» <-> «✗ не авто».
        «Зберегти» пише рішення кадру в decisions.json; за замовчуванням усі бокси = авто.

        hints: None = без підказок; dict параметрів similar.CropIndex.suggest
        (k, min_sim, p_drop, size_tol) = у ще не збереженому кадрі бокси, схожі на вже
        відкинуті, одразу стоять як «≈✗ не авто» (пурпурна рамка). Підказки записуються
        в decisions.json ("hinted"), щоб порахувати, скільки з них прийнято.

        Перевіряємо лише те, що вважаємо авто: кропи з підказкою «не авто» (≈✗) приховані й
        зберігаються як «не авто» без перегляду (пропустити кілька авто прийнятно).
        show_all: кнопка «Показати все» (жовта, коли ввімкнена) показує й приховані кропи.
        None = останній вибір (review_dir/widget_prefs.json), за замовчуванням вимкнена.
        Відкинутий кроп не зникає одразу (щоб сітка не стрибала), а ховається на наступному кадрі.
        «Усі: …» діють лише на показані кропи; «Зберегти» пише рішення для всіх боксів кадру.

        recheck_hinted: список уже збережених кадрів (напр. усі кадри val-відео), у яких треба
        переглянути бокси, відкинуті за підказкою без перегляду. Показуються лише вони (усі ✗);
        клік повертає «✓ авто». «Зберегти» змінює рішення тільки для цих боксів і записує
        "hint_reviewed" у decisions.json; решта рішень кадру не змінюється.

        recheck_kept: список уже збережених кадрів, у яких треба ще раз переглянути всі
        прийняті бокси, зокрема "both" (які приймались без перегляду). Показуються лише вони
        (усі ✓); клік ставить «✗ не авто». «Зберегти» змінює рішення тільки для цих боксів
        і записує "kept_reviewed" у decisions.json. kept_dist: (від, до) у метрах — показувати лише
        бокси з відстанню в цьому діапазоні (напр. (200, 400) = смуга 200–400 м); None = усі.
        kept_only: {кадр: [box_idx, ...]} — показувати лише ці прийняті бокси (напр. підозрілі за
        kNN); тоді переглянуте пишеться в "susp_reviewed", окремо від "kept_reviewed"."""
        import ipywidgets as w
        from .similar import labels_from_decisions

        if recheck_hinted is not None and recheck_kept is not None:
            raise ValueError("recheck_hinted і recheck_kept — окремі режими, вкажіть один")
        if manual is not None:
            self.manual = manual
        decisions = self.load_decisions()
        mode = "hinted" if recheck_hinted is not None else "kept" if recheck_kept is not None else None
        recheck = mode is not None
        done_key = {"hinted": "hint_reviewed",
                    "kept": "susp_reviewed" if kept_only is not None else "kept_reviewed"}.get(mode)
        frames = list(recheck_hinted if mode == "hinted" else recheck_kept) if recheck else self.frames
        if kept_only is not None:
            kept_only = {f: {int(i) for i in v} for f, v in kept_only.items()}
            frames = [f for f in frames if f in kept_only]
        if recheck:
            missing = [f for f in frames if f not in decisions]
            assert not missing, f"кадри ще не перевірені: {missing[:5]}"
            hints = None
        if mode == "hinted":
            frames = [f for f in frames if "hint_reviewed" in decisions[f]
                      or set(decisions[f].get("hinted", [])) & set(decisions[f].get("drop", []))]

        def kept_idx(frame, saved):
            """Прийняті бокси кадру: keep або both, якщо не в drop (як у resolve_frame)."""
            b = self.df[self.df.frame == frame]
            keep, drop = set(saved.get("keep", [])), set(saved.get("drop", []))
            if kept_dist is not None:
                b = b[(b.dist_m >= kept_dist[0]) & (b.dist_m < kept_dist[1])]
            if kept_only is not None:
                b = b[b.box_idx.isin(kept_only.get(frame, ()))]
            return {int(i) for i, s in zip(b.box_idx, b.source)
                    if i not in drop and (i in keep or s == "both")}

        def in_range(frame):
            b = self.df[self.df.frame == frame]
            if kept_dist is not None:
                b = b[(b.dist_m >= kept_dist[0]) & (b.dist_m < kept_dist[1])]
            if kept_only is not None:
                b = b[b.box_idx.isin(kept_only.get(frame, ()))]
            return [int(i) for i in b.box_idx]

        if mode == "kept":              # лише кадри, де є що переглядати
            frames = [f for f in frames if kept_idx(f, decisions[f])
                      or set(decisions[f].get(done_key, [])) & set(in_range(f))]

        def is_done(f):
            d = decisions.get(f, {})
            if mode == "kept":          # переглянуто все, що зараз прийнято (з урахуванням фільтра)
                return done_key in d and kept_idx(f, d) <= set(d[done_key])
            return done_key in d if recheck else f in decisions
        toggles = {}
        state = {"busy": False, "hinted": []}
        index = self.crop_index() if hints is not None else None
        hint_kw = dict(hints or {})

        dd = w.Dropdown(description="Кадр", layout=w.Layout(width="360px"))
        status = w.HTML()
        # auto-fill: колонок стільки, скільки влазить у ширину виводу (не більше cols),
        # інакше на вузькому екрані правий стовпчик обрізається
        grid = w.GridBox(layout=w.Layout(
            grid_template_columns=f"repeat(auto-fill, {self.cell + 6}px)", grid_gap="6px",
            max_width=f"{self.cols * (self.cell + 12)}px", width="100%"))
        btn_keep_all = w.Button(description="Усі: авто")
        btn_drop_all = w.Button(description="Усі: не авто")
        btn_save = w.Button(description="Зберегти", button_style="primary")
        btn_next = w.Button(description="Зберегти і далі ▶", button_style="primary")
        prefs_json = self.review_dir / "widget_prefs.json"
        prefs = json.loads(prefs_json.read_text(encoding="utf-8")) if prefs_json.exists() else {}
        flt = w.ToggleButton(
            value=bool(prefs.get("show_all", False) if show_all is None else show_all),
            description="Показати все", icon="eye", layout=w.Layout(width="140px"),
            tooltip="Показати й кропи, відкинуті за підказкою (≈✗) або вже відкинуті")

        def paint_filter():
            flt.button_style = "warning" if flt.value else ""

        def on_filter(_=None):
            prefs["show_all"] = flt.value
            prefs_json.write_text(json.dumps(prefs), encoding="utf-8")
            apply_filter()

        paint_filter()
        cards = {}

        def options():
            return [(("✓ " if is_done(f) else "· ") + f, f) for f in frames]

        def style(tb, b):
            mark = "≈" if int(b.box_idx) in state["hinted"] else ""
            tb.description = (f"{mark}{'✗' if tb.value else '✓'} {b.box_idx} "
                              f"{LETTER[b.source]} {box_conf(b):.2f} {b.marks}")
            tb.button_style = "danger" if tb.value else "success"

        def update_status():
            frame = dd.value
            saved = decisions.get(frame)
            current = sorted(i for i, tb in toggles.items() if tb.value)
            if saved is None or (recheck and not is_done(frame)):
                st = "<b style='color:#c60'>не збережено</b>"
            elif sorted(set(saved.get("drop", [])) & set(toggles)) != current:
                st = "<b style='color:#c60'>є незбережені зміни</b>"
            else:
                st = "<b style='color:#080'>збережено</b>"
            done = sum(is_done(f) for f in frames)
            hint = (f" | підказок «не авто»: {len(state['hinted'])}" if index is not None else "")
            shown = sum(cards[i].layout.display != "none" for i in toggles)
            status.value = (f"{frame}: {len(toggles)} боксів (показано {shown}), "
                            f"не авто: {len(current)}{hint} | "
                            f"{st} | перевірено кадрів {done}/{len(frames)}")

        def show_frame(frame):
            saved = decisions.get(frame)
            if mode == "kept":          # усі прийняті (і вже переглянуті в цьому режимі)
                boxes = self._frame_boxes(frame, sources=("both", "yolo_only", "dino_only"))
                shown = kept_idx(frame, saved) | (set(saved.get(done_key, []))
                                                  & set(in_range(frame)))
                boxes = boxes[boxes.box_idx.isin(shown)]
            else:
                boxes = self._frame_boxes(frame)
            if mode == "hinted":        # лише відкинуті за підказкою
                hd = set(saved.get("hinted", [])) & (set(saved.get("drop", []))
                                                      | set(saved.get("hint_reviewed", [])))
                boxes = boxes[boxes.box_idx.isin(hd)]
            saved_drop = set(saved.get("drop", [])) if saved else set()
            sugg = {}
            if index is not None and len(boxes):
                s = index.suggest(boxes, labels_from_decisions(decisions), **hint_kw)
                sugg = {r.box_idx: r for r in s.itertuples()}
            if saved is None:       # підказки лише для ще не збережених кадрів
                state["hinted"] = sorted(i for i, r in sugg.items() if r.hint == "drop")
                saved_drop = set(state["hinted"])
            else:
                state["hinted"] = list(saved.get("hinted", []))
            img = self.load_rgb(frame) if len(boxes) else None
            toggles.clear()
            cards.clear()
            items = []
            for b in boxes.itertuples():
                crop = self.crop_box(img, b)
                if b.marks:
                    cv2.rectangle(crop, (0, 0), (self.cell - 1, self.cell - 1), (255, 0, 0), 4)
                if int(b.box_idx) in state["hinted"]:
                    cv2.rectangle(crop, (6, 6), (self.cell - 7, self.cell - 7), (200, 0, 255), 3)
                r = sugg.get(int(b.box_idx))
                nn = (f" | сусіди: авто {r.p_car:.0%}, cos {r.top_sim:.2f}"
                      if r is not None and r.n_nb else "")
                png = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))[1].tobytes()
                tb = w.ToggleButton(
                    value=int(b.box_idx) in saved_drop, layout=w.Layout(width=f"{self.cell}px"),
                    tooltip=(f"box_idx {b.box_idx} | {b.source} | conf {box_conf(b):.2f} | "
                             f"{max(b.w, b.h):.0f}px | {b.dist_m:.0f} м | {b.marks or '-'}{nn}"))
                style(tb, b)

                def on_toggle(change, tb=tb, b=b):
                    style(tb, b)
                    update_status()

                tb.observe(on_toggle, names="value")
                toggles[int(b.box_idx)] = tb
                cards[int(b.box_idx)] = w.VBox([w.Image(value=png, format="png",
                                                        width=self.cell, height=self.cell), tb])
                items.append(cards[int(b.box_idx)])
            grid.children = items
            apply_filter()

        def apply_filter(_=None):
            paint_filter()
            for i, tb in toggles.items():
                hide = not recheck and not flt.value and tb.value
                cards[i].layout.display = "none" if hide else None
            update_status()

        def select(frame, redraw=True):
            state["busy"] = True
            dd.options = options()
            dd.value = frame
            state["busy"] = False
            if redraw:
                show_frame(frame)

        def save(_=None):
            frame = dd.value
            if recheck:
                d = decisions[frame]
                keep, drop = set(d.get("keep", [])), set(d.get("drop", []))
                for i, tb in toggles.items():
                    (drop if tb.value else keep).add(i)
                    (keep if tb.value else drop).discard(i)
                d["keep"], d["drop"] = sorted(keep), sorted(drop)
                d[done_key] = sorted(set(d.get(done_key, [])) | set(toggles))
            else:
                decisions[frame] = {
                    "keep": sorted(i for i, tb in toggles.items() if not tb.value),
                    "drop": sorted(i for i, tb in toggles.items() if tb.value),
                }
                if state["hinted"]:
                    decisions[frame]["hinted"] = state["hinted"]
            self.decisions_json.write_text(json.dumps(decisions, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
            select(frame, redraw=False)
            update_status()

        def save_and_next(_=None):
            save()
            todo = [f for f in frames if not is_done(f)]
            if todo:
                select(todo[0])
            else:
                status.value += (" | <b>усі кадри перевірено; " + (
                    "рішення збережено в decisions.json (susp_reviewed)</b>" if kept_only is not None
                    else "далі — експорт (клітинка з .export: 7.4 для train/val, 9.4 для eval)</b>"))

        def set_all(value):
            for i, tb in toggles.items():
                if cards[i].layout.display != "none":
                    tb.value = value

        dd.observe(lambda ch: None if state["busy"] else show_frame(ch.new), names="value")
        btn_keep_all.on_click(lambda _: set_all(False))
        btn_drop_all.on_click(lambda _: set_all(True))
        btn_save.on_click(save)
        btn_next.on_click(save_and_next)
        flt.observe(on_filter, names="value")

        if frames:
            select(next((f for f in frames if not is_done(f)), frames[0]))
        else:
            status.value = ("Нових кадрів для перевірки немає "
                            "(revisit_reviewed=True показує перевірені).")
        # верхній ряд дублюється під кропами (ті самі віджети, тож стан спільний)
        controls = [dd] + ([] if recheck else [flt]) + [btn_keep_all, btn_drop_all, btn_save, btn_next]
        box = w.VBox([w.HBox(controls), status, grid, status, w.HBox(controls)])
        display(box)
        return box

    # ---------- 7.4 експорт ----------

    def export(self, manual=None, labels_dir="data/labels",
               final_csv="data/review/labels_final.csv", show=True):
        """Застосовує рішення й пише YOLO txt (клас 0 = vehicle) для перевірених кадрів.
        Повертає таблицю правок по кадрах (видалено / виправлено / додано)."""
        review = self.build_review(manual)
        dec_all = self.load_decisions()
        hinted = {f: set(v.get("hinted", [])) - set(v.get("hint_reviewed", [])) for f, v in dec_all.items()}
        rechecked = {f: set(v.get("hint_reviewed", [])) for f, v in dec_all.items()}
        kept_rev = {f: set(v.get("kept_reviewed", [])) for f, v in dec_all.items()}
        susp_rev = {f: set(v.get("susp_reviewed", [])) for f, v in dec_all.items()}
        snap = pd.read_csv(self.snapshot)
        cur = pd.read_csv(self.merged_csv)[SNAP_COLS]
        stale = sorted(f for f in review if not same_boxes(snap, cur, f))
        if stale:
            raise RuntimeError(f"Бокси в перевірених кадрах змінились після перевірки: {stale}. "
                               "box_idx у рішеннях можуть не відповідати боксам.")

        all_frames = sorted(self.df.frame.unique())
        unknown = sorted(set(review) - set(all_frames))
        if unknown:
            print("УВАГА: є рішення для кадрів, яких немає в merged:", unknown)

        labels_dir, final_csv = Path(labels_dir), Path(final_csv)
        final_rows, stats, not_reviewed, undecided_all = [], [], [], {}
        for frame in all_frames:
            if frame not in review:
                not_reviewed.append(frame)
                continue
            boxes = self.df[self.df.frame == frame]
            final, dropped, undecided = resolve_frame(boxes, review[frame])
            if undecided:
                undecided_all[frame] = undecided
                continue

            video = video_of(frame)
            W, H = Image.open(self.frames_dir / video / f"{frame}.jpg").size
            txt = labels_dir / video / f"{frame}.txt"
            txt.parent.mkdir(parents=True, exist_ok=True)
            with open(txt, "w", encoding="utf-8") as f:
                for r in final:
                    x1, y1, x2, y2 = r["xyxy"]
                    x1, x2 = max(0.0, min(x1, x2)), min(float(W), max(x1, x2))
                    y1, y2 = max(0.0, min(y1, y2)), min(float(H), max(y1, y2))
                    f.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                            f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
                    final_rows.append({"video": video, "frame": frame, "box_idx": r["box_idx"],
                                       "origin": r["source"], "fixed": r["fixed"],
                                       "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                       "w": x2 - x1, "h": y2 - y1})

            row = {"video": video, "frame": frame, "candidates": len(boxes)}
            for src in ("both", "yolo_only", "dino_only"):
                row[f"kept_{src}"] = sum(r["source"] == src for r in final)
                row[f"dropped_{src}"] = sum(r["source"] == src for r in dropped)
            # відкинуто за підказкою kNN (similar.py), у режимі «лише авто» без перегляду
            row["hint_dropped"] = sum(r["box_idx"] in hinted.get(frame, ()) for r in dropped)
            # підказки, переглянуті пізніше (recheck_hinted): скільки повернуто як авто
            row["hint_rechecked"] = len(rechecked.get(frame, ()))
            row["hint_restored"] = sum(r["box_idx"] in rechecked.get(frame, ()) for r in final)
            # прийняті бокси, переглянуті ще раз (recheck_kept): скільки з них відкинуто
            row["kept_rechecked"] = len(kept_rev.get(frame, ()))
            row["kept_rejected"] = sum(r["box_idx"] in kept_rev.get(frame, ()) for r in dropped)
            # підозрілі за kNN прийняті бокси train (kept_only): скільки переглянуто й відкинуто
            row["susp_rechecked"] = len(susp_rev.get(frame, ()))
            row["susp_rejected"] = sum(r["box_idx"] in susp_rev.get(frame, ()) for r in dropped)
            row["fixed"] = sum(r["fixed"] for r in final)
            row["added"] = sum(r["source"] == "added" for r in final)
            row["final"] = len(final)
            stats.append(row)

        if final_rows:
            final_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(final_rows).to_csv(final_csv, index=False)
        st = pd.DataFrame(stats)
        if not st.empty:
            st.to_csv(self.review_dir / "corrections_summary.csv", index=False)
            if show:
                display(st.groupby("video").sum(numeric_only=True))
            t = st.sum(numeric_only=True)
            print(f"Експортовано кадрів: {len(st)} -> {labels_dir}, {final_csv}")
            print(f"Кандидатів {t.candidates:.0f}, у фіналі {t.final:.0f}: "
                  f"видалено {t.filter(like='dropped_').sum():.0f} "
                  f"(з них за підказкою kNN без перегляду {t.hint_dropped:.0f}), "
                  f"підказок переглянуто пізніше {t.hint_rechecked:.0f}, "
                  f"повернуто як авто {t.hint_restored:.0f}, "
                  f"прийнятих переглянуто вдруге {t.kept_rechecked:.0f}, "
                  f"з них відкинуто {t.kept_rejected:.0f}, "
                  f"підозрілих за kNN переглянуто {t.susp_rechecked:.0f}, "
                  f"з них відкинуто {t.susp_rejected:.0f}, "
                  f"виправлено {t.fixed:.0f}, додано {t.added:.0f}")
        print(f"Не перевірено кадрів: {len(not_reviewed)}")
        if undecided_all:
            print("Кадри зі спірними боксами без рішення (не експортовані):")
            for fr, idx in undecided_all.items():
                print(f"  {fr}: {idx}")
        return st


# ---------- аудит псевдорозмітки: де помиляються обидві моделі ----------

def pseudo_label_audit(merged_csv, decisions_json, all_reviewed=False, exclude_csv=None):
    """Бокси злиття з рішенням людини, лише ті, що людина справді бачила:
    - all_reviewed=True (eval): переглянуто все, зокрема "both";
    - інакше (train/val): yolo_only / dino_only — крім відкинутих підказкою kNN без перегляду;
      "both" — лише переглянуті повторно (kept_reviewed, susp_reviewed) або відкинуті.
    exclude_csv: бокси, відкинуті як дублі / шматки (nested_proposals.csv: frame, drop) — це не
    помилка «не авто», тож вони виключаються.
    Повертає DataFrame video, frame, box_idx, source, conf_yolo, conf_dino, band, reviewed, car,
    susp (бокс з вибірки підозрілих за kNN — зміщена вибірка, для частки помилок не годиться)."""
    m = pd.read_csv(merged_csv)
    dec = json.loads(Path(decisions_json).read_text(encoding="utf-8"))
    skip = set()
    if exclude_csv and Path(exclude_csv).exists():
        e = pd.read_csv(exclude_csv)
        skip = set(zip(e.frame, e["drop"]))
    rows = []
    for r in m.itertuples():
        v = dec.get(r.frame)
        if v is None or (r.frame, r.box_idx) in skip:
            continue
        drop, keep = set(v.get("drop", [])), set(v.get("keep", []))
        unseen = (set(v.get("hinted", [])) - set(v.get("hint_reviewed", []))) & drop
        rev2 = set(v.get("kept_reviewed", [])) | set(v.get("susp_reviewed", []))
        if all_reviewed:
            seen = True
        elif r.source == "both":
            seen = r.box_idx in rev2 or r.box_idx in drop
        else:
            seen = (r.box_idx in keep or r.box_idx in drop) and r.box_idx not in unseen
        rows.append({"video": r.video, "frame": r.frame, "box_idx": r.box_idx, "source": r.source,
                     "conf_yolo": r.conf_yolo, "conf_dino": r.conf_dino, "band": r.band,
                     "reviewed": seen, "car": r.box_idx not in drop,
                     "susp": r.box_idx in set(v.get("susp_reviewed", []))})
    return pd.DataFrame(rows)


def error_by_conf(audit, col, bins):
    """Частка «не авто» серед переглянутих боксів за інтервалами conf."""
    a = audit[audit.reviewed]
    g = a.groupby(pd.cut(a[col], bins, right=False), observed=False).agg(
        n=("car", "size"), not_car=("car", lambda x: int((~x).sum())))
    g["err"] = (g.not_car / g.n).round(3)
    return g
