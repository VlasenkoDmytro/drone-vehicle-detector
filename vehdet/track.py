"""Експеримент «трекінг для розмітки»: кандидати YOLO + DINO на щільних кадрах -> треки.

Ідея: рішення «авто / не авто» приймається для треку, а не для кожного бокса. Якір треку —
бокс `both` з упевненим DINO (правило автоприйняття з аудиту, review.pseudo_label_audit).

Рух камери: розріджений optical flow (Lucas–Kanade) по кутових точках зменшеного кадру ->
афінне перетворення (поворот + масштаб + зсув) через RANSAC; рухомі авто — викиди RANSAC.
Якщо камера нерухома, перетворення виходить тотожним.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .evaluate import frame_time, iou_matrix


def camera_motion(frame_paths, scale=0.25, max_pts=800):
    """Список афінних матриць 2x3 (попередній кадр -> поточний) у координатах повного кадру.
    Для першого кадру — тотожна."""
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1 / scale, 1 / scale, 1.0])
    mats, prev = [], None
    for p in frame_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        M = np.eye(3)[:2]
        if prev is not None:
            pts = cv2.goodFeaturesToTrack(prev, max_pts, 0.01, 8)
            if pts is not None and len(pts) >= 10:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(21, 21), maxLevel=4)
                ok = st.ravel() == 1
                if ok.sum() >= 10:
                    A, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC,
                                                       ransacReprojThreshold=2.0)
                    if A is not None:
                        M = (S_inv @ np.vstack([A, [0, 0, 1]]) @ S)[:2]
        mats.append(M)
        prev = g
    return mats


def _warp(M, x, y):
    return M[0, 0] * x + M[0, 1] * y + M[0, 2], M[1, 0] * x + M[1, 1] * y + M[1, 2]


def video_motion(boxes, frames_dir):
    """{video: {frame: матриця 2x3 попередній -> цей кадр}} по всіх кадрах відео."""
    motion = {}
    for video in boxes.video.unique():
        frames = sorted((p.stem for p in (Path(frames_dir) / video).glob("*.jpg")), key=frame_time)
        mats = camera_motion([Path(frames_dir) / video / f"{f}.jpg" for f in frames])
        motion[video] = dict(zip(frames, mats))
    return motion


def link(boxes, frames_dir, max_shift=1.5, max_shift_new=4.0, max_gap=2, size_ratio=2.0,
         weak_conf=0.0, weak_shift=0.5, motion=None, weak_px=0.0, gate_px=0.0):
    """boxes: кандидати (video, frame, x1..y2, source, conf_dino, ...). Додає колонку track.

    Прогноз позиції треку: центр зсувається рухом камери і власною швидкістю (у кадрах без
    камери). Вартість — відстань центрів у розмірах бокса; пара приймається, якщо вона
    <= max_shift (трек зі швидкістю) або <= max_shift_new (трек з одного бокса, швидкість
    ще невідома). Бокси з різницею розміру > size_ratio разів не зв'язуються.
    Трек живе max_gap пропущених кадрів.
    Слабкі бокси (dino_only з conf DINO < weak_conf) приєднуються до наявного треку лише
    з відстанню <= weak_shift: так трек авто не «перестрибує» на сусідній хибний бокс DINO.
    Якщо в boxes є колонка weak (bool), слабкими вважаються саме ці бокси (напр. низька
    оцінка «авто» car_score). Індекс boxes зберігається; motion — готовий video_motion().
    weak_px / gate_px — мінімальний допуск у пікселях для слабких / усіх боксів: поріг у розмірах
    бокса для дрібних боксів (десяток px) менший за похибку прогнозу. 0 — без мінімуму."""
    boxes = boxes.copy() if boxes.index.is_unique else boxes.reset_index(drop=True)
    boxes["t"] = boxes.frame.map(frame_time)
    boxes = boxes.sort_values(["video", "t"], kind="stable")
    boxes["track"] = -1
    next_id = 0
    # усі кадри відео, а не лише ті, де є бокси: інакше ланцюжок руху камери рветься
    motion = motion or video_motion(boxes, frames_dir)
    for video, bv in boxes.groupby("video", sort=False):
        frames = sorted(motion[video], key=frame_time)
        mats = [motion[video][f] for f in frames]
        active = []     # dict(id, cx, cy, size, vx, vy, last, n)
        for fi, (frame, M) in enumerate(zip(frames, mats)):
            for a in active:                      # прогноз на поточний кадр
                a["cx"], a["cy"] = _warp(M, a["cx"], a["cy"])
                a["cx"] += a["vx"]
                a["cy"] += a["vy"]
            active = [a for a in active if fi - a["last"] <= max_gap + 1]
            idx = bv.index[bv.frame == frame]
            b = boxes.loc[idx]
            cx, cy = ((b.x1 + b.x2) / 2).values, ((b.y1 + b.y2) / 2).values
            size = np.maximum(b.x2 - b.x1, b.y2 - b.y1).values
            assigned = np.full(len(b), -1)
            if active:
                A = np.array([[a["cx"], a["cy"], a["size"], a["n"]] for a in active])
                d = np.hypot(cx[:, None] - A[None, :, 0], cy[:, None] - A[None, :, 1])
                d = d / np.maximum(np.maximum(size[:, None], A[None, :, 2]), 1)
                ratio = np.maximum(size[:, None], A[None, :, 2]) / np.maximum(
                    np.minimum(size[:, None], A[None, :, 2]), 1)
                big = np.maximum(np.maximum(size[:, None], A[None, :, 2]), 1)
                gate = np.where(A[None, :, 3] >= 2, max_shift, max_shift_new)
                gate = np.maximum(gate, gate_px / big)
                weak = (b["weak"].values.astype(bool) if "weak" in b else
                        ((b.source == "dino_only") & (b.conf_dino.fillna(0) < weak_conf)).values)
                gate = np.where(weak[:, None], np.minimum(gate, np.maximum(weak_shift, weak_px / big)), gate)
                cost = np.where((d <= gate) & (ratio <= size_ratio), d, 1e6)
                r, c = linear_sum_assignment(cost)
                for ri, ci in zip(r, c):
                    if cost[ri, ci] < 1e6:
                        assigned[ri] = ci
            for ri, ci in enumerate(assigned):
                if ci >= 0:
                    a = active[ci]
                    steps = fi - a["last"]
                    # швидкість: прогноз уже містить її; поправка — відхилення від прогнозу
                    a["vx"] = a["vx"] + (cx[ri] - a["cx"]) / steps
                    a["vy"] = a["vy"] + (cy[ri] - a["cy"]) / steps
                    a.update(cx=cx[ri], cy=cy[ri], size=size[ri], last=fi, n=a["n"] + 1)
                    tid = a["id"]
                else:
                    tid = next_id
                    next_id += 1
                    active.append(dict(id=tid, cx=cx[ri], cy=cy[ri], size=size[ri],
                                       vx=0.0, vy=0.0, last=fi, n=1))
                boxes.loc[idx[ri], "track"] = tid
    return boxes, motion


def _inv(M):
    return np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]


def _arrays(boxes):
    cx = ((boxes.x1 + boxes.x2) / 2).values
    cy = ((boxes.y1 + boxes.y2) / 2).values
    size = np.maximum(boxes.x2 - boxes.x1, boxes.y2 - boxes.y1).values
    return cx, cy, size


def seed_tracks(boxes, motion, X=None, max_shift=1.5, max_shift_new=4.0, max_gap=2, size_ratio=2.0,
                weak_shift=0.5, min_sim=None, weak_px=0.0, gate_px=0.0):
    """Спосіб 3: треки від якорів. boxes: колонки anchor (bool), weak (bool), emb_row (якщо X).
    Від кожного якоря (за спаданням conf DINO) трек ведеться вперед і назад: прогноз позиції
    (рух камери + власна швидкість), найближчий вільний кандидат у межах порогу; слабкий бокс —
    лише на відстані <= weak_shift; якщо задано min_sim — кандидат має бути схожим на середній
    ембединг треку. Трек живе max_gap пропущених кадрів. Бокси поза треками — track = -1.
    weak_px / gate_px — мінімальний допуск у пікселях (як у link)."""
    boxes = boxes.copy()
    boxes["t"] = boxes.frame.map(frame_time)
    cx, cy, size = _arrays(boxes)
    video, frame = boxes.video.values, boxes.frame.values
    weak = boxes["weak"].values.astype(bool)
    emb = boxes["emb_row"].values if X is not None else None
    by_vf = {}
    for p, key in enumerate(zip(video, frame)):
        by_vf.setdefault(key, []).append(p)
    track = np.full(len(boxes), -1)
    seeds = np.where(boxes.anchor.values)[0]
    seeds = seeds[np.argsort(-boxes.conf_dino.fillna(0).values[seeds], kind="stable")]
    tid = 0
    for s in seeds:
        if track[s] >= 0:
            continue
        track[s] = tid
        v = video[s]
        frames = sorted(motion[v], key=frame_time)
        fpos = {f: i for i, f in enumerate(frames)}
        for d in (1, -1):
            x, y, sz, vx, vy, n = cx[s], cy[s], size[s], 0.0, 0.0, 1
            last = fi = fpos[frame[s]]
            tmpl = X[emb[s]].copy() if X is not None else None
            while True:
                fi += d
                if fi < 0 or fi >= len(frames) or abs(fi - last) > max_gap + 1:
                    break
                M = motion[v][frames[fi]] if d > 0 else _inv(motion[v][frames[fi + 1]])
                x, y = _warp(M, x, y)
                x, y = x + vx, y + vy
                best = None
                for p in by_vf.get((v, frames[fi]), []):
                    if track[p] >= 0:
                        continue
                    big, small = max(size[p], sz), max(min(size[p], sz), 1)
                    dd = np.hypot(cx[p] - x, cy[p] - y) / max(big, 1)
                    gate = max(max_shift if n >= 2 else max_shift_new, gate_px / max(big, 1))
                    if weak[p]:
                        gate = min(gate, max(weak_shift, weak_px / max(big, 1)))
                    if dd > gate or big / small > size_ratio:
                        continue
                    if min_sim is not None and X is not None:
                        if X[emb[p]] @ tmpl / max(np.linalg.norm(tmpl), 1e-9) < min_sim:
                            continue
                    if best is None or dd < best[0]:
                        best = (dd, p)
                if best is not None:
                    p, steps = best[1], abs(fi - last)
                    vx, vy = vx + (cx[p] - x) / steps, vy + (cy[p] - y) / steps
                    x, y, sz, last, n = cx[p], cy[p], size[p], fi, n + 1
                    track[p] = tid
                    if tmpl is not None:
                        tmpl = tmpl + X[emb[p]]
        tid += 1
    boxes["track"] = track
    return boxes


def anchor_seeded(boxes, motion, X=None, seed_kw=None, link_kw=None):
    """Спосіб 3 повністю: треки від якорів + решта боксів зв'язується link() (треки без якоря)."""
    b = seed_tracks(boxes, motion, X, **(seed_kw or {}))
    rest = b[b.track < 0].drop(columns="track")
    if len(rest):
        r, _ = link(rest, None, motion=motion, **(link_kw or {}))
        b.loc[r.index, "track"] = r.track + b.track.max() + 1
    return b


CAR_FEATS = ["conf", "logsize", "carness"]


def car_features(boxes):
    """Ознаки оцінки «авто» (car_score) для бокса: conf DINO, log розміру, схожість на якорі."""
    return pd.DataFrame({"conf": boxes.conf_dino.fillna(0).values, "logsize": np.log(boxes.size_px.values),
                         "carness": boxes.carness.values}, index=boxes.index)[CAR_FEATS]


def normalize_carness(c, anchor):
    """carness мінус медіана carness якорів того самого відео: шкала не залежить від кількості
    якорів (top5 з n якорів росте з n; на B стабільно від ~30 якорів)."""
    return c - np.median(c[anchor]) if anchor.any() else c


def track_car_score(b):
    """Оцінка треку: середній car_score боксів (бокси, які бачив YOLO, — як 1)."""
    s = np.where(b.source == "dino_only", b.car_score, 1.0)
    return b.assign(_s=s).groupby("track")._s.transform("mean")


def camera_shift(motion):
    """Медіанний зсув камери між сусідніми ключовими кадрами, px (з video_motion одного відео)."""
    return float(np.median([np.hypot(M[0, 2], M[1, 2]) for M in motion.values()])) if motion else 0.0


def motion_fraction(boxes, video_path, delta_s=1 / 6, thr=15):
    """Частка рухомих пікселів у кожному боксі (лише для майже нерухомої камери).
    Для ключового кадру t беруться кадри відео t − Δ, t, t + Δ (сірі, розмиття 5 × 5); піксель
    рухомий на кадрі t, якщо |I(t) − I(t − Δ)| > thr і |I(t + Δ) − I(t)| > thr (різниця трьох
    кадрів: без «привида» сусіднього кадру). Компенсації руху камери немає."""
    cap = cv2.VideoCapture(str(video_path))
    fps, n_fr = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(delta_s * fps))

    def gray(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(i, 0, n_fr - 1)))
        _, f = cap.read()
        return cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)

    out = np.zeros(len(boxes))
    pos = {f: np.where(boxes.frame.values == f)[0] for f in boxes.frame.unique()}
    for f, rows in pos.items():
        i = round(frame_time(f) * fps)
        a, b, c = gray(i - step), gray(i), gray(i + step)
        mov = (np.abs(b - a) > thr) & (np.abs(c - b) > thr)
        for r in rows:
            x1, y1, x2, y2 = boxes.x1.values[r], boxes.y1.values[r], boxes.x2.values[r], boxes.y2.values[r]
            m = mov[int(max(y1, 0)):int(np.ceil(y2)), int(max(x1, 0)):int(np.ceil(x2))]
            out[r] = m.mean() if m.size else 0.0
    cap.release()
    return out


def teacher_tracks(boxes, frames_dir, emb_cache, weights, T=0.35, min_sim=0.2, anchor_conf=0.4,
                   normalize=False, fallback=None, min_anchors=30, promote=None, weak_px=0.0, gate_px=0.0,
                   motion_video=None, static_px=5.0, motion_min=0.1, motion_thr=15, motion_delta=1 / 6):
    """Вчитель: спосіб 3 (обраний варіант) на одному відео.
    weights:  {"coef": [conf, logsize, carness], "intercept": b} — логістична регресія car_score.
    Коло 2 (за замовчуванням вимкнено — так відтворюється коло 1):
      normalize   — carness мінус медіана carness якорів відео (normalize_carness)
      fallback    — ваги {"coef": [conf, logsize], "intercept"} для боксів, у яких якорів з інших
                    кадрів < min_anchors: car_score без carness
      promote     — (k, c): трек без якоря з ≥ k боксів і середнім car_score ≥ c (track_car_score)
                    стає якірним
      weak_px, gate_px — мінімальний допуск у пікселях для слабких / усіх боксів (link, seed_tracks)
    Коло 3:
      motion_video — шлях до відео: якщо медіанний зсув камери за крок < static_px, кандидат з
                    часткою рухомих пікселів ≥ motion_min (motion_fraction) — теж якір
    Повертає бокси з колонками anchor, moving, carness, car_score, weak, track, promoted і role:
    "car" — бокс треку з якорем або прийнятого треку (мітка авто), "grey" — решта (зона ігнорування)."""
    b = boxes.reset_index(drop=True).copy()
    b["anchor"] = (b.source == "both") & (b.conf_dino >= anchor_conf)
    motion = video_motion(b, frames_dir)
    b["moving"] = np.nan
    if motion_video is not None:
        shift = camera_shift(motion[b.video.iloc[0]])
        if shift < static_px:
            b["moving"] = motion_fraction(b, motion_video, motion_delta, motion_thr)
            b["anchor"] |= b.moving >= motion_min
    X = dinov2_embeddings(b, frames_dir, emb_cache)
    b["emb_row"] = np.arange(len(b))
    a = b.anchor.values
    b["carness"] = carness(X, a, b.frame.values)
    if normalize:
        b["carness"] = normalize_carness(b.carness.values, a)
    F = car_features(b).values
    z = F @ np.asarray(weights["coef"]) + weights["intercept"]
    if fallback is not None:
        per_frame = b[a].groupby("frame").size()
        n_other = a.sum() - b.frame.map(per_frame).fillna(0).values
        few = n_other < min_anchors
        z[few] = F[few, :2] @ np.asarray(fallback["coef"]) + fallback["intercept"]
    d = (b.source == "dino_only").values
    b["car_score"] = np.where(d, 1 / (1 + np.exp(-z)), np.nan)
    b["weak"] = d & (b.car_score.fillna(1) < T)
    px = dict(weak_px=weak_px, gate_px=gate_px)
    b = anchor_seeded(b, motion, X, seed_kw=dict(min_sim=min_sim, **px), link_kw=px)
    anchored = b.groupby("track").anchor.transform("any")
    b["promoted"] = False
    if promote:
        k, c = promote
        n = b.groupby("track").frame.transform("size")
        b["promoted"] = ~anchored & (n >= k) & (track_car_score(b) >= c)
    b["role"] = np.where(anchored | b.promoted, "car", "grey")
    return b


def stitch(boxes, motion, X=None, max_gap=2, gap_shift=2.0, size_ratio=2.0, min_sim=None):
    """Спосіб 2, крок 2: зшивка треклетів через пропущені кадри (1..max_gap кадрів між ними).
    Докази: час (розрив), позиція (кінець треклета, перенесений рухом камери і власною
    швидкістю на перший кадр наступного; відстань у розмірах бокса <= gap_shift), розмір
    (<= size_ratio) і, якщо задано min_sim, схожість середніх ембедингів треклетів.
    Пари — угорським алгоритмом (один-до-одного, мінімальна відстань); повторюється, доки є що зшити."""
    boxes = boxes.copy()
    boxes["t"] = boxes.frame.map(frame_time)
    cx, cy, size = _arrays(boxes)
    boxes["_cx"], boxes["_cy"], boxes["_s"] = cx, cy, size
    while True:
        info = {}
        for tid, tb in boxes.groupby("track"):
            tb = tb.sort_values("t")
            v = tb.video.iloc[0]
            frames = sorted(motion[v], key=frame_time)
            fpos = {f: i for i, f in enumerate(frames)}
            a, b = tb.iloc[-1], tb.iloc[0]
            vx = vy = 0.0
            if len(tb) > 1:
                p = tb.iloc[-2]
                x, y = p._cx, p._cy
                for k in range(fpos[p.frame] + 1, fpos[a.frame] + 1):
                    x, y = _warp(motion[v][frames[k]], x, y)
                steps = fpos[a.frame] - fpos[p.frame]
                vx, vy = (a._cx - x) / steps, (a._cy - y) / steps
            e = None
            if X is not None:
                e = X[tb.emb_row.values].mean(0)
                e = e / max(np.linalg.norm(e), 1e-9)
            info[tid] = dict(video=v, frames=frames, f0=fpos[b.frame], f1=fpos[a.frame],
                             end=(a._cx, a._cy, a._s), start=(b._cx, b._cy, b._s), v=(vx, vy), e=e)
        ids = list(info)
        pairs = []
        for i in ids:
            A = info[i]
            for j in ids:
                B = info[j]
                if i == j or A["video"] != B["video"] or not (2 <= B["f0"] - A["f1"] <= max_gap + 1):
                    continue
                x, y, sa = A["end"]
                for k in range(A["f1"] + 1, B["f0"] + 1):
                    x, y = _warp(motion[A["video"]][A["frames"][k]], x, y)
                    x, y = x + A["v"][0], y + A["v"][1]
                bx, by, sb = B["start"]
                d = np.hypot(bx - x, by - y) / max(sa, sb, 1)
                if d > gap_shift or max(sa, sb) / max(min(sa, sb), 1) > size_ratio:
                    continue
                if min_sim is not None and A["e"] is not None and A["e"] @ B["e"] < min_sim:
                    continue
                pairs.append((i, j, d))
        if not pairs:
            break
        ri = {t: n for n, t in enumerate(ids)}
        cost = np.full((len(ids), len(ids)), 1e6)
        for i, j, d in pairs:
            cost[ri[i], ri[j]] = d
        r, c = linear_sum_assignment(cost)
        merge = {ids[cj]: ids[rj] for rj, cj in zip(r, c) if cost[rj, cj] < 1e6}
        # ланцюжки: якщо j зшивається з i, а i — з h, усе стає h
        def root(t):
            while t in merge:
                t = merge[t]
            return t
        boxes["track"] = boxes.track.map(root)
    return boxes.drop(columns=["_cx", "_cy", "_s"])


def ground_path(tb, motion):
    """Центри боксів треку, перенесені в систему першого кадру треку (компенсація камери).
    Повертає зсув від першої до останньої точки в розмірах бокса — «рух відносно землі»."""
    video = tb.video.iloc[0]
    frames = sorted(motion[video], key=frame_time)
    pos = {f: i for i, f in enumerate(frames)}
    tb = tb.sort_values("t")
    f0, f1 = tb.frame.iloc[0], tb.frame.iloc[-1]
    # точка першого кадру, переведена в кадр f1 так, як її рухає камера
    x, y = (tb.x1.iloc[0] + tb.x2.iloc[0]) / 2, (tb.y1.iloc[0] + tb.y2.iloc[0]) / 2
    for f in frames[pos[f0] + 1: pos[f1] + 1]:
        x, y = _warp(motion[video][f], x, y)
    xe, ye = (tb.x1.iloc[-1] + tb.x2.iloc[-1]) / 2, (tb.y1.iloc[-1] + tb.y2.iloc[-1]) / 2
    return float(np.hypot(xe - x, ye - y) / max(tb["size_px"].median(), 1))


def summarize(boxes, motion, anchor_dino=0.4):
    """Таблиця треків: довжина, джерела, якорі, макс. conf DINO, рух відносно землі."""
    rows = []
    for tid, tb in boxes.groupby("track"):
        anchor = (tb.source == "both") & (tb.conf_dino >= anchor_dino)
        rows.append({
            "track": tid, "video": tb.video.iloc[0], "n": len(tb),
            "t0": tb.t.min(), "t1": tb.t.max(),
            "n_both": int((tb.source == "both").sum()),
            "n_yolo_only": int((tb.source == "yolo_only").sum()),
            "n_dino_only": int((tb.source == "dino_only").sum()),
            "n_anchor": int(anchor.sum()),
            "dino_max": float(tb.conf_dino.max()) if tb.conf_dino.notna().any() else 0.0,
            "size_med": float(tb["size_px"].median()),
            "band": tb.band.mode().iloc[0] if "band" in tb else None,
            "move": ground_path(tb, motion) if len(tb) > 1 else 0.0,
        })
    return pd.DataFrame(rows)


def fill_gaps(boxes, motion, max_gap=2):
    """Для треків з пропущеними кадрами (<= max_gap підряд) додає інтерпольовані бокси
    (source = "interp"): лінійна інтерполяція між сусідніми боксами треку."""
    out = []
    for video, bv in boxes.groupby("video"):
        frames = sorted(motion[video], key=frame_time)
        pos = {f: i for i, f in enumerate(frames)}
        for tid, tb in bv.groupby("track"):
            tb = tb.sort_values("t")
            for (_, a), (_, b) in zip(tb.iloc[:-1].iterrows(), tb.iloc[1:].iterrows()):
                i0, i1 = pos[a.frame], pos[b.frame]
                if 1 < i1 - i0 <= max_gap + 1:
                    for k in range(i0 + 1, i1):
                        w = (k - i0) / (i1 - i0)
                        row = {c: (1 - w) * a[c] + w * b[c] for c in ("x1", "y1", "x2", "y2")}
                        f = frames[k]
                        row.update(video=video, frame=f, t=frame_time(f), track=tid, source="interp")
                        out.append(row)
    return pd.DataFrame(out)


def match_gt(pred, gt, iou_thr=0.5, ignore=None):
    """Кількість TP / FP / FN на спільних кадрах pred і gt (угорське зіставлення за IoU).
    ignore — зони ігнорування (evaluate.load_ignore): прогнози, що >= 50% площі в зоні,
    не рахуються ні TP, ні FP (як в eval)."""
    lab = label_boxes(pred, gt, iou_thr, ignore)
    lab = lab[lab.gt_status != "ignore"]
    tp = int((lab.gt_status == "car").sum())
    return tp, len(lab) - tp, len(gt) - tp


def label_boxes(pred, gt, iou_thr=0.5, ignore=None):
    """pred на кадрах з GT + колонки gt_status ("car" — зіставлено з авто GT, "ignore" — у зоні
    ігнорування, "fp" — ні те, ні інше) і gt_idx (індекс рядка gt або -1)."""
    from .evaluate import apply_ignore
    pred = pred[pred.frame.isin(set(gt.frame))].copy()
    pred["gt_status"], pred["gt_idx"] = "fp", -1
    if pred.empty:
        return pred
    if ignore is not None and not ignore.empty:
        kept = apply_ignore(pred, ignore).index
        pred.loc[~pred.index.isin(kept), "gt_status"] = "ignore"
    for f, pf in pred[pred.gt_status != "ignore"].groupby("frame"):
        gf = gt[gt.frame == f]
        if gf.empty:
            continue
        m = iou_matrix(pf[["x1", "y1", "x2", "y2"]].values, gf[["x1", "y1", "x2", "y2"]].values)
        r, c = linear_sum_assignment(-m)
        ok = m[r, c] >= iou_thr
        pred.loc[pf.index[r[ok]], "gt_status"] = "car"
        pred.loc[pf.index[r[ok]], "gt_idx"] = gf.index[c[ok]]
    return pred


def dinov2_embeddings(boxes, frames_dir, cache, model="facebook/dinov2-small", context=2.0, size=112,
                      batch=64):
    """Ембединги кропів DINOv2 (CLS + середнє патчів), у порядку рядків boxes; кеш npz за
    кадром і координатами бокса. Кроп — квадрат зі стороною context x довша сторона бокса
    (similar.crop_for_embed). Повертає центровані й L2-нормовані вектори.
    На train_B (крок 1 с) DINOv2 відрізняла авто від хибних боксів краще за yolo11x і HSV."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from .similar import crop_for_embed
    keys = [f"{f}|{x1:.1f},{y1:.1f},{x2:.1f},{y2:.1f}"
            for f, x1, y1, x2, y2 in zip(boxes.frame, boxes.x1, boxes.y1, boxes.x2, boxes.y2)]
    params = f"{model}|ctx={context}|size={size}"
    cache = Path(cache)
    feats = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if str(z["params"]) == params:
            feats = dict(zip(z["keys"].tolist(), z["feats"]))
    todo = [i for i, k in enumerate(keys) if k not in feats]
    if todo:
        proc = AutoImageProcessor.from_pretrained(model)
        net = AutoModel.from_pretrained(model).eval()
        sub = boxes.iloc[todo]
        for (video, frame), g in sub.groupby(["video", "frame"], sort=False):
            img = cv2.imread(str(Path(frames_dir) / video / f"{frame}.jpg"))
            crops = [np.ascontiguousarray(crop_for_embed(img, b, context, size)[:, :, ::-1])
                     for b in g.itertuples()]
            gk = [f"{b.frame}|{b.x1:.1f},{b.y1:.1f},{b.x2:.1f},{b.y2:.1f}" for b in g.itertuples()]
            with torch.no_grad():
                for j in range(0, len(crops), batch):
                    x = proc(images=crops[j:j + batch], return_tensors="pt",
                             do_resize=False, do_center_crop=False)
                    o = net(**x)
                    e = torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).numpy()
                    for k, v in zip(gk[j:j + batch], e):
                        feats[k] = v.astype(np.float32)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, keys=np.array(list(feats)), feats=np.stack(list(feats.values())),
                 params=np.array(params))
    X = np.stack([feats[k] for k in keys])
    X = X - X.mean(0)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


def carness(X, anchor, frames, k=5):
    """Схожість кожного бокса на якорі з ІНШИХ кадрів: середнє k найбільших косинусів.
    Якорі — автоматичні мітки двох моделей, тож це працює без ручної розмітки."""
    XA, fa = X[anchor], np.asarray(frames)[anchor]
    out = np.zeros(len(X))
    for i, f in enumerate(frames):
        s = XA[fa != f] @ X[i]
        out[i] = np.sort(s)[-k:].mean() if len(s) else 0.0
    return out


def report(b, name, gt, ignore, T):
    """Рівень «трек з якорем» + навантаження на людину для таблиці способів.
    b: бокси на кадрах з GT з колонками track, anchor, source, car_score.
    Одиночний бокс dino_only з car_score < T поза треками з якорем іде в зону ігнорування
    без рішення (рівень 3); «авто серед них» — скільки з таких боксів збігаються з авто GT."""
    from .evaluate import add_band
    gtb = add_band(gt)
    near_gt = set(gtb.index[gtb.band != ">400"])
    t = b.groupby("track").agg(anchor=("anchor", "any"), n=("anchor", "size"),
                               smax=("car_score", "max"),
                               strong=("source", lambda s: (s != "dino_only").any()))
    at = set(t.index[t.anchor])
    p = b[b.track.isin(at)]
    lb = label_boxes(p, gt, ignore=ignore)
    lb = add_band(lb[lb.gt_status != "ignore"])
    tp, fp = int((lb.gt_status == "car").sum()), int((lb.gt_status == "fp").sum())
    tp4 = int(lb.gt_idx.isin(near_gt).sum())
    fp4 = int(((lb.gt_status == "fp") & (lb.band != ">400")).sum())
    rest = t[~t.anchor]
    ai = set(rest.index[(rest.n == 1) & ~rest.strong & (rest.smax.fillna(1) < T)])
    ai_cars = int((label_boxes(b[b.track.isin(ai)], gt, ignore=ignore).gt_status == "car").sum()) if ai else 0
    return {"спосіб": name, "T": T, "треків з якорем": len(at), "без якоря": len(rest),
            "в ігнор без рішення": len(ai), "авто серед них": ai_cars,
            "рішень": len(t) - len(ai), "боксів": len(p), "TP": tp, "стрибки (FP)": fp,
            "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / len(gt), 3),
            "P 0–400": round(tp4 / max(tp4 + fp4, 1), 3), "R 0–400": round(tp4 / len(near_gt), 3)}


class _Dets:
    """Детекції у форматі, який приймають трекери ultralytics (conf, cls, xywh, xyxy; булеве індексування)."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = xyxy, conf, cls
        self.xywh = np.c_[(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]]

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, m):
        return _Dets(self.xyxy[m], self.conf[m], self.cls[m])


def bytetrack(dets, frames_dir, video, tracker="bytetrack", fps=6.0, buffer_s=1.0, **cfg):
    """Спосіб 4: ByteTrack (або BoT-SORT — ByteTrack + компенсація руху камери) на щільних кадрах.
    dets: детекції YOLO (frame, x1..y2, conf) на всіх кадрах frames_dir/video.
    Повертає рядки dets, які трекер приєднав до треку, з колонкою track (бокс — сама детекція,
    не згладжений Kalman). Трек живе buffer_s секунд без детекцій (у кадрах — buffer_s * fps)."""
    from types import SimpleNamespace
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    args = dict(tracker_type=tracker, track_high_thresh=0.25, track_low_thresh=0.1,
                new_track_thresh=0.25, track_buffer=max(int(round(buffer_s * fps)), 1),
                match_thresh=0.8, fuse_score=True, gmc_method="sparseOptFlow",
                proximity_thresh=0.5, appearance_thresh=0.8, with_reid=False, model="auto")
    args.update(cfg)
    args = SimpleNamespace(**args)
    trk = BOTSORT(args) if tracker == "botsort" else BYTETracker(args)
    frames = sorted((p.stem for p in (Path(frames_dir) / video).glob("*.jpg")), key=frame_time)
    dets = dets.copy()
    dets["track"] = -1
    by_frame = {f: g for f, g in dets.groupby("frame")}
    for f in frames:
        g = by_frame.get(f)
        if g is None or g.empty:
            D = _Dets(np.zeros((0, 4)), np.zeros(0), np.zeros(0))
        else:
            D = _Dets(g[["x1", "y1", "x2", "y2"]].values.astype(np.float32),
                      g.conf.values.astype(np.float32), np.zeros(len(g), np.float32))
        img = cv2.imread(str(Path(frames_dir) / video / f"{f}.jpg")) if tracker == "botsort" else None
        out = trk.update(D, img)
        for row in out:
            tid, idx = int(row[4]), int(row[-1])
            dets.loc[g.index[idx], "track"] = tid
    return dets[dets.track >= 0]


def crop_embeddings(boxes, frames_dir, cache, model="yolo11x.pt"):
    """L2-нормовані ембединги кропів боксів (бекбон YOLO, similar.CropIndex з кешем),
    у порядку рядків boxes. yolo11x.pt навчена на COCO — наших міток не бачила."""
    from .similar import CropIndex
    b = boxes.copy()
    if "w" not in b:
        b["w"], b["h"] = b.x2 - b.x1, b.y2 - b.y1
    if "box_idx" not in b:
        b["box_idx"] = np.arange(len(b))
    return CropIndex(b.reset_index(drop=True), frames_dir=frames_dir, cache=cache, model=model).X
