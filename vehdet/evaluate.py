"""Метрики детектора на повних кадрах, окремо для кожного відео й кожної смуги відстані.

Кроки:
    preds = predict_frames(weights, frame_paths)   # детектор по тайлах 640, низький conf, кеш у CSV
    gt    = load_gt(labels_dir, videos)            # перевірена розмітка (YOLO txt на кадр)
    table = metrics(preds, gt, conf=0.25)          # таблиця відео × смуга

Визначення (усе рахується окремо для кожного відео; рядок "усі" — сума по відео):
    detection rate  TP_gt / GT. GT-бокс знайдено, якщо йому зіставлено передбачення з IoU >= iou
                    (зіставлення один-до-одного, угорський алгоритм). Смуга GT — за його розміром.
    precision       TP_pred / передбачень. Діапазон передбачення — за ЙОГО розміром, тож хибне
                    спрацювання потрапляє в той діапазон, де воно виглядає як авто на цій відстані.
    FA/min          FP / (N кадрів * крок між кадрами / 60): хибних боксів за хвилину, якщо
                    детектор запускати раз на крок вибірки (при кроці 1 с це FP * 60 / N).
    TTFD            GT-бокси зв'язуються в треки між сусідніми кадрами (центри з поправкою на
                    рух камери, phase correlation). Для треку: час від першої появи до першого
                    кадру, де його знайдено. Смуга треку — смуга при першій появі. Треки, які так
                    і не знайдено, рахуються окремо (n_missed), у медіану не входять.
Довірчі інтервали 95%: Wilson для часток, точний пуассонівський для FA/min. Одне відео на смугу
означає, що інтервал описує шум кадрів цього відео, а не розкид між сценами.

Поріг conf обирається на val (conf_sweep на train_B), не на eval.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, norm

from . import distance
from .tiling import tile_grid

REPORT_BANDS = ("0-200", "200-400", ">400")
_T_RE = re.compile(r"_(\d+(?:\.\d+)?)s$")


def frame_time(frame):
    """train_B_0012.00s -> 12.0"""
    m = _T_RE.search(frame)
    if not m:
        raise ValueError(f"Не можу взяти час з назви кадру {frame}")
    return float(m.group(1))


# ---------------------------------------------------------------- геометрія

def iou_matrix(a, b):
    """IoU між рядками a (N,4) і b (M,4) у xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def merge_tile_boxes(xyxy, conf, iou_thr=0.5, ios_thr=0.7):
    """Прибирає дублікати з тайлів, що перекриваються: жадібно за conf, бокс відкидається,
    якщо IoU з уже прийнятим >= iou_thr або він на ios_thr своєї площі лежить у прийнятому
    (обрізана копія авто на краю тайла). Це злиття між тайлами, окреме від NMS усередині
    тайла: ultralytics висновує голову one2many з NMS (IoU 0.7), а без NMS працює лише
    голова one2one, яку ми не використовуємо. Злиття тайлів потрібне з будь-якою головою."""
    order = np.argsort(-conf)
    keep = []
    area = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    for i in order:
        if keep:
            k = np.array(keep)
            x1 = np.maximum(xyxy[i, 0], xyxy[k, 0]); y1 = np.maximum(xyxy[i, 1], xyxy[k, 1])
            x2 = np.minimum(xyxy[i, 2], xyxy[k, 2]); y2 = np.minimum(xyxy[i, 3], xyxy[k, 3])
            inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
            iou = inter / (area[i] + area[k] - inter + 1e-9)
            ios = inter / (np.minimum(area[i], area[k]) + 1e-9)
            if (iou >= iou_thr).any() or (ios >= ios_thr).any():
                continue
        keep.append(i)
    return np.array(keep, dtype=int)


# ---------------------------------------------------------------- дані

def predict_image(model, img, conf_min=0.05, tile=640, overlap=0.2, batch=16, scale=1.0):
    """Один кадр (BGR) тайлами tile×tile -> (бокси xyxy у пікселях кадру, conf), дублікати
    з перекриття тайлів злиті. model — ultralytics.YOLO."""
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    grid = tile_grid(W, H, tile, overlap)
    boxes, confs = [], []
    for j in range(0, len(grid), batch):
        part = grid[j:j + batch]
        res = model.predict([img[y0:y0 + tile, x0:x0 + tile] for x0, y0 in part],
                            imgsz=tile, conf=conf_min, verbose=False)
        for (x0, y0), r in zip(part, res):
            boxes.append(r.boxes.xyxy.cpu().numpy() + [x0, y0, x0, y0])
            confs.append(r.boxes.conf.cpu().numpy())
    b, c = np.concatenate(boxes), np.concatenate(confs)
    k = merge_tile_boxes(b, c) if len(b) else np.array([], int)
    return b[k] / scale, c[k]


def predict_frames(weights, frame_paths, out_csv=None, conf_min=0.05, tile=640, overlap=0.2,
                   batch=16, scale=1.0):
    """Детектор на повних кадрах тайлами tile×tile (як у навчанні). Повертає DataFrame
    video, frame, t, x1, y1, x2, y2, conf. Якщо out_csv уже є і новіший за ваги — читає його.
    scale < 1: кадр спершу зменшується (прохід для великих близьких авто); координати
    повертаються в пікселях повного кадру."""
    if out_csv and Path(out_csv).exists() and \
            Path(out_csv).stat().st_mtime > Path(weights).stat().st_mtime:
        return pd.read_csv(out_csv)
    from tqdm.auto import tqdm
    from ultralytics import YOLO
    model = YOLO(weights)
    rows = []
    for p in tqdm(sorted(map(Path, frame_paths)), desc=f"детекція {Path(weights).parent.parent.name}"):
        b, c = predict_image(model, cv2.imread(str(p)), conf_min, tile, overlap, batch, scale)
        video = p.parent.name
        for (x1, y1, x2, y2), cf in zip(b, c):
            rows.append({"video": video, "frame": p.stem, "t": frame_time(p.stem),
                         "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": float(cf)})
    df = pd.DataFrame(rows, columns=["video", "frame", "t", "x1", "y1", "x2", "y2", "conf"])
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)
    return df


def combine_passes(fine, coarse, conf, min_size=200, ios_thr=0.7):
    """Двопрохідна детекція: fine — тайли з повної роздільності (дрібні й далекі авто),
    coarse — той самий детектор на зменшеному кадрі (predict_frames(scale=0.5)).
    З coarse беруться лише великі бокси (довша сторона >= min_size px повного кадру), бо
    дрібні на зменшеному кадрі зникають. Бокси fine, що на >= ios_thr площі лежать у
    такому великому боксі (шматки великого авто), відкидаються; дублі з однаковим
    положенням зливаються merge_tile_boxes. conf — робочий поріг (застосовується до обох)."""
    cols = ["x1", "y1", "x2", "y2"]
    fine, coarse = fine[fine.conf >= conf], coarse[coarse.conf >= conf]
    big = coarse[np.maximum(coarse.x2 - coarse.x1, coarse.y2 - coarse.y1) >= min_size]
    out = []
    for key, f in fine.groupby(["video", "frame"], sort=False):
        b = big[(big.video == key[0]) & (big.frame == key[1])]
        if len(b):
            B, F = b[cols].values, f[cols].values
            iw = (np.minimum(F[:, None, 2], B[None, :, 2]) - np.maximum(F[:, None, 0], B[None, :, 0])).clip(0)
            ih = (np.minimum(F[:, None, 3], B[None, :, 3]) - np.maximum(F[:, None, 1], B[None, :, 1])).clip(0)
            area = ((F[:, 2] - F[:, 0]) * (F[:, 3] - F[:, 1]))[:, None]
            f = f[~((iw * ih / np.maximum(area, 1e-9)) >= ios_thr).any(1)]
            both = pd.concat([b, f], ignore_index=True)
            # великі бокси coarse — першими, щоб злиття не замінило авто його шматком
            both = both.assign(_big=np.r_[np.ones(len(b)), np.zeros(len(f))])
            k = merge_tile_boxes(both[cols].values, both.conf.values + 10 * both._big.values)
            f = both.iloc[np.sort(k)].drop(columns="_big")
        out.append(f)
    rest = big[~big.set_index(["video", "frame"]).index.isin(fine.set_index(["video", "frame"]).index)]
    return pd.concat(out + [rest], ignore_index=True)


def load_gt(labels_dir, videos):
    """Перевірена розмітка: labels_dir/<video>/<frame>.txt (YOLO, нормовані координати).
    Повертає (боксів DataFrame, список кадрів DataFrame video/frame/t) — порожні кадри теж
    рахуються, бо на них можуть бути хибні спрацювання."""
    rows, frames = [], []
    for video in videos:
        W, H = distance.frame_size(video)
        for txt in sorted((Path(labels_dir) / video).glob("*.txt")):
            frames.append({"video": video, "frame": txt.stem, "t": frame_time(txt.stem)})
            for line in txt.read_text().split("\n"):
                if not line.strip():
                    continue
                _, cx, cy, w, h = map(float, line.split())
                rows.append({"video": video, "frame": txt.stem, "t": frame_time(txt.stem),
                             "x1": (cx - w / 2) * W, "y1": (cy - h / 2) * H,
                             "x2": (cx + w / 2) * W, "y2": (cy + h / 2) * H})
    gt = pd.DataFrame(rows, columns=["video", "frame", "t", "x1", "y1", "x2", "y2"])
    return gt, pd.DataFrame(frames)


def load_ignore(path):
    """Зони ігнорування: JSON {frame: [[x1, y1, x2, y2], ...]} -> DataFrame video, frame, x1..y2.
    Неоднозначні об'єкти (не зрозуміло навіть людині, авто чи ні): не входять у GT, а
    детекції на них не рахуються ні влучанням, ні хибним спрацюванням."""
    if path is None or not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [{"video": f.rsplit("_", 1)[0], "frame": f, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            for f, boxes in data.items() for b in boxes]
    return pd.DataFrame(rows, columns=["video", "frame", "x1", "y1", "x2", "y2"])


def apply_ignore(df, ignore, thr=0.5):
    """Прибирає бокси, що на >= thr своєї площі лежать у зоні ігнорування того ж кадру."""
    if ignore is None or ignore.empty or df.empty:
        return df
    cols = ["x1", "y1", "x2", "y2"]
    keep = np.ones(len(df), bool)
    zones = ignore.groupby("frame")
    for i, (f, b) in enumerate(zip(df.frame, df[cols].values)):
        if f not in zones.groups:
            continue
        z = zones.get_group(f)[cols].values
        iw = (np.minimum(b[2], z[:, 2]) - np.maximum(b[0], z[:, 0])).clip(0)
        ih = (np.minimum(b[3], z[:, 3]) - np.maximum(b[1], z[:, 1])).clip(0)
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        keep[i] = not ((iw * ih / area) >= thr).any()
    return df[keep]


def add_band(df):
    """Смуга за довшою стороною бокса (distance.band_of)."""
    df = df.copy()
    size = np.maximum(df.x2 - df.x1, df.y2 - df.y1)
    df["band"] = [distance.band_of(v, s) for v, s in zip(df.video, size)]
    return df


# ---------------------------------------------------------------- зіставлення й треки

def match(preds, gt, conf=0.25, iou=0.3):
    """Зіставляє передбачення з conf >= conf і GT по кадрах (угорський алгоритм за IoU).
    Повертає (gt з колонкою hit, preds з колонкою tp)."""
    p = add_band(preds[preds.conf >= conf]).reset_index(drop=True)
    g = add_band(gt).reset_index(drop=True)
    g["hit"], p["tp"] = False, False
    cols = ["x1", "y1", "x2", "y2"]
    pg = p.groupby(["video", "frame"]).indices
    for key, gi in g.groupby(["video", "frame"]).indices.items():
        pi = pg.get(key)
        if pi is None:
            continue
        M = iou_matrix(g.loc[gi, cols].values, p.loc[pi, cols].values)
        r, c = linear_sum_assignment(-M)
        ok = M[r, c] >= iou
        g.loc[gi[r[ok]], "hit"] = True
        p.loc[pi[c[ok]], "tp"] = True
    return g, p


def link_tracks(gt, frames_dir, max_shift=1.5, max_gap=1, motion=True, scale=0.25):
    """Зв'язує GT-бокси сусідніх кадрів у треки (колонка track).

    Центри попереднього кадру зсуваються на рух камери (phase correlation зменшених кадрів),
    далі угорський алгоритм за відстанню центрів у розмірах бокса; пара приймається, якщо
    відстань <= max_shift розмірів. Трек може пропустити max_gap кадрів (бокс не розмітили)."""
    gt = gt.sort_values(["video", "t"]).reset_index(drop=True)
    gt["track"] = -1
    next_id = 0
    for video, gv in gt.groupby("video", sort=False):
        times = sorted(gv.t.unique())
        active = []           # [track_id, cx, cy, size, last_frame_index]
        prev_gray = None
        for fi, t in enumerate(times):
            idx = gv.index[gv.t == t]
            frame = gv.loc[idx[0], "frame"]
            dx = dy = 0.0
            if motion:
                img = cv2.imread(str(Path(frames_dir) / video / f"{frame}.jpg"), cv2.IMREAD_GRAYSCALE)
                gray = np.float32(cv2.resize(img, None, fx=scale, fy=scale))
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    (sx, sy), _ = cv2.phaseCorrelate(prev_gray, gray)
                    dx, dy = sx / scale, sy / scale
                prev_gray = gray
            b = gt.loc[idx]
            cx, cy = ((b.x1 + b.x2) / 2).values, ((b.y1 + b.y2) / 2).values
            size = np.maximum(b.x2 - b.x1, b.y2 - b.y1).values
            active = [a for a in active if fi - a[4] <= max_gap + 1]
            assigned = np.full(len(b), -1)
            if active:
                A = np.array([a[1:4] for a in active], float)
                ax, ay = A[:, 0] + dx, A[:, 1] + dy
                d = np.hypot(cx[:, None] - ax[None], cy[:, None] - ay[None])
                d = d / np.maximum(np.maximum(size[:, None], A[None, :, 2]), 1)
                r, c = linear_sum_assignment(d)
                for ri, ci in zip(r, c):
                    if d[ri, ci] <= max_shift:
                        assigned[ri] = ci
            for ri, ci in enumerate(assigned):
                if ci >= 0:
                    tid = active[ci][0]
                    active[ci] = [tid, cx[ri], cy[ri], size[ri], fi]
                else:
                    tid = next_id
                    next_id += 1
                    active.append([tid, cx[ri], cy[ri], size[ri], fi])
                gt.loc[idx[ri], "track"] = tid
            # треки, не продовжені в цьому кадрі, зсуваємо разом з камерою
            for a in active:
                if a[4] != fi:
                    a[1] += dx
                    a[2] += dy
    return gt


def ttfd(g_matched):
    """Для кожного треку: band (при першій появі), t0, t_det (перша детекція), ttfd."""
    rows = []
    for (video, tid), tr in g_matched.sort_values("t").groupby(["video", "track"]):
        hit = tr[tr.hit]
        t0 = tr.t.iloc[0]
        rows.append({"video": video, "track": tid, "band": tr.band.iloc[0], "t0": t0,
                     "n_frames": len(tr),
                     "ttfd": (hit.t.iloc[0] - t0) if len(hit) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- довірчі інтервали

def wilson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return max(mid - half, 0.0), min(mid + half, 1.0)


def poisson_ci(k, alpha=0.05):
    lo = chi2.ppf(alpha / 2, 2 * k) / 2 if k > 0 else 0.0
    hi = chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / 2
    return lo, hi


# ---------------------------------------------------------------- таблиця метрик

def metrics(preds, gt, frames, conf=0.25, iou=0.3, tracks=None, bands=REPORT_BANDS, ignore=None):
    """Таблиця: video × band. frames — усі оцінені кадри (з load_gt).
    tracks — результат link_tracks(gt, ...) (з колонкою track); якщо None, TTFD не рахується.
    Враховуються лише кадри з frames (і для GT, і для передбачень).
    ignore — зони ігнорування (load_ignore): GT і передбачення в них не рахуються."""
    keys = set(zip(frames.video, frames.frame))
    inside = lambda d: apply_ignore(d[[k in keys for k in zip(d.video, d.frame)]], ignore)
    g, p = match(inside(preds), inside(tracks if tracks is not None else gt), conf=conf, iou=iou)
    tt = ttfd(g) if tracks is not None else None
    rows = []
    videos = sorted(frames.video.unique())
    for video in videos + ["усі"]:
        fv = frames if video == "усі" else frames[frames.video == video]
        sel = (lambda d: d) if video == "усі" else (lambda d: d[d.video == video])
        # хвилини покриття: кадри × крок вибірки (медіанний крок у кожному відео)
        minutes = sum(len(f) * (np.median(np.diff(sorted(f.t))) if len(f) > 1 else 1.0) / 60
                      for _, f in fv.groupby("video"))
        for band in bands:
            gb, pb = sel(g)[sel(g).band == band], sel(p)[sel(p).band == band]
            n, k = len(gb), int(gb.hit.sum())
            npd, tp = len(pb), int(pb.tp.sum())
            fp = npd - tp
            dr_lo, dr_hi = wilson(k, n)
            pr_lo, pr_hi = wilson(tp, npd)
            fa_lo, fa_hi = poisson_ci(fp)
            row = {"video": video, "band": band, "frames": len(fv), "gt": n, "found": k,
                   "det_rate": k / n if n else np.nan, "det_ci": _ci(dr_lo, dr_hi),
                   "preds": npd, "tp": tp,
                   "precision": tp / npd if npd else np.nan, "prec_ci": _ci(pr_lo, pr_hi),
                   "fp": fp, "fa_per_min": fp / minutes if minutes else np.nan,
                   "fa_ci": _ci(fa_lo / minutes, fa_hi / minutes, 1) if minutes else ""}
            if tt is not None:
                tb = sel(tt)[sel(tt).band == band]
                det = tb.ttfd.dropna()
                row.update({"tracks": len(tb), "tracks_found": len(det),
                            "ttfd_median_s": det.median() if len(det) else np.nan,
                            "ttfd_max_s": det.max() if len(det) else np.nan})
            rows.append(row)
    out = pd.DataFrame(rows)
    return out[(out["gt"] > 0) | (out["preds"] > 0)].reset_index(drop=True)


def ap50(preds, gt, frames, iou=0.5, bands=("0-200", "200-400"), ignore=None):
    """AP при IoU >= iou (один клас, тож mAP = AP), площа під кривою precision-recall з
    огинаючою (all-point, як у VOC/COCO). Беруться всі передбачення з predict_frames
    (conf >= 0.05), зіставлення жадібне за спаданням conf у межах кадру.
    Повертає {смуга: AP} для кожної з bands і "разом" для всіх bands одночасно; смуга GT і
    передбачення — за власним розміром, як у metrics."""
    keys = set(zip(frames.video, frames.frame))
    inside = lambda d: add_band(apply_ignore(d[[k in keys for k in zip(d.video, d.frame)]], ignore))
    P, G = inside(preds), inside(gt)
    cols = ["x1", "y1", "x2", "y2"]
    out = {}
    for name, bs in [(b, (b,)) for b in bands] + [("разом", tuple(bands))]:
        p = P[P.band.isin(bs)].sort_values("conf", ascending=False).reset_index(drop=True)
        g = G[G.band.isin(bs)]
        if len(g) == 0:
            out[name] = np.nan
            continue
        gb = {k: v[cols].values for k, v in g.groupby(["video", "frame"])}
        used = {k: np.zeros(len(v), bool) for k, v in gb.items()}
        tp = np.zeros(len(p), bool)
        for i, r in enumerate(p.itertuples()):
            k = (r.video, r.frame)
            if k not in gb:
                continue
            m = iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), gb[k])[0]
            m[used[k]] = 0
            j = int(m.argmax())
            if m[j] >= iou:
                tp[i], used[k][j] = True, True
        ctp = np.cumsum(tp)
        rec = np.concatenate([[0], ctp / len(g), [ctp[-1] / len(g) if len(p) else 0]])
        prec = np.concatenate([[1], ctp / np.arange(1, len(p) + 1), [0]])
        prec = np.maximum.accumulate(prec[::-1])[::-1]
        out[name] = float(np.sum(np.diff(rec) * prec[1:]))
    return out


def _ci(lo, hi, nd=2):
    return "" if np.isnan(lo) else f"[{lo:.{nd}f}, {hi:.{nd}f}]"


def conf_sweep(preds, gt, frames, confs=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5), iou=0.3,
               bands=("0-200", "200-400")):
    """Метрики при різних порогах conf (для вибору порогу на val), усі відео разом."""
    rows = []
    for c in confs:
        m = metrics(preds, gt, frames, conf=c, iou=iou, bands=bands)
        m = m[m.video == "усі"]
        for r in m.itertuples():
            rows.append({"conf": c, "band": r.band, "det_rate": r.det_rate,
                         "precision": r.precision, "fa_per_min": r.fa_per_min})
    return (pd.DataFrame(rows).pivot(index="conf", columns="band")
            .round(3).swaplevel(axis=1).sort_index(axis=1))


# ---------------------------------------------------------------- графік для README

def pooled_sweep(preds, gt, frames, confs, iou=0.3, bands=("0-200", "200-400")):
    """Частка знайдених, точність, F1 і FP на кадр для смуг bands разом, при кожному conf."""
    rows = []
    for c in confs:
        m = metrics(preds, gt, frames, conf=c, iou=iou, bands=bands)
        m = m[m.video == "усі"]
        n, k, npd, tp = m["gt"].sum(), m["found"].sum(), m["preds"].sum(), m["tp"].sum()
        r, p = k / n if n else np.nan, tp / npd if npd else np.nan
        rows.append({"conf": round(float(c), 3), "recall": r, "precision": p,
                     "f1": 2 * r * p / (r + p) if r + p else 0.0,
                     "fp_per_frame": (npd - tp) / len(frames)})
    return pd.DataFrame(rows)


PLOT_TEXT = {
    "en": dict(title="Conf threshold on val", recall="detection rate", precision="precision",
               xlabel="conf threshold", chosen="chosen", left="ranges 0–400 m together",
               right="false boxes per frame"),
    "uk": dict(title="Поріг conf на val", recall="detection rate", precision="precision",
               xlabel="поріг conf", chosen="обрано", left="діапазони 0–400 м разом",
               right="хибних боксів на кадр"),
}


def plot_conf_sweep(sweep, chosen, out_png, title=None, lang="en"):
    """Два графіки поруч зі спільною віссю conf: частки (0-1) і хибні бокси на кадр.
    Різні шкали — різні панелі, без другої осі y. Обраний поріг — вертикальна лінія.
    lang: "en" або "uk" — мова підписів (PLOT_TEXT)."""
    t = PLOT_TEXT[lang]
    title = title or t["title"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    series = [("recall", t["recall"], "#257de0"), ("precision", t["precision"], "#f47230"),
              ("f1", "F1", "#00b894")]                       # еталонна палітра, слоти 1-3
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax in (a1, a2):
        ax.axvline(chosen, color=ink2, lw=1, ls="--", zorder=1)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(ink2)
        ax.tick_params(colors=ink2, labelsize=9)
        ax.set_xlabel(t["xlabel"], color=ink2, fontsize=9)
    x = sweep.conf
    last = sweep.iloc[-1]
    for col, label, color in series:
        lw = 2.6 if col == "f1" else 2
        a1.plot(x, sweep[col], color=color, lw=lw, zorder=3, label=label)
        a1.text(last.conf + 0.008, last[col], label, color=ink, fontsize=9, va="center")
    row = sweep.loc[(sweep.conf - chosen).abs().idxmin()]
    a1.scatter([chosen], [row.f1], s=40, color="#00b894", edgecolor="white", lw=2, zorder=4)
    a1.annotate(f"{t['chosen']} {chosen:.2f}, F1 {row.f1:.3f}", (chosen, row.f1),
                xytext=(chosen + 0.01, 0.05), textcoords="data", fontsize=9, color=ink,
                arrowprops=dict(arrowstyle="-", color=ink2, lw=0.8))
    a1.set_ylim(0, 1)
    a1.set_xlim(x.min(), x.max() + 0.07)
    a1.set_title(t["left"], color=ink, fontsize=10, loc="left")
    a1.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=ink)

    a2.plot(x, sweep.fp_per_frame, color="#257de0", lw=2, zorder=3)
    a2.scatter([chosen], [row.fp_per_frame], s=40, color="#257de0", edgecolor="white", lw=2, zorder=4)
    a2.annotate(f"{row.fp_per_frame:.1f}", (chosen, row.fp_per_frame), xytext=(8, 6),
                textcoords="offset points", fontsize=9, color=ink)
    a2.set_ylim(0, None)
    a2.set_title(t["right"], color=ink, fontsize=10, loc="left")
    fig.suptitle(title, color=ink, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor="white")
    plt.close(fig)
    return out_png
