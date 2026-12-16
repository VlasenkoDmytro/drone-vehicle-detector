"""Трек 4 курсу (Edge tracking): PyTorch vs ONNX Runtime vs OpenVINO, FP32 і INT8, і демо трекінгу.

Кроки (--steps, за замовчуванням усі); результати в runs/v2/track4/:
  export    best.pt -> ONNX FP32 зі звичайною головою, як у PyTorch-моделі (end2end=False):
            вихід 1 x 5 x N, NMS з IoU 0.7 робить OnnxDet, як ultralytics      -> det_fp32.onnx
  quant     статична INT8-квантизація ONNX Runtime (QDQ): лише Conv, ваги per-channel, симетрично,
            вихідні згортки голови у float; калібрування — 128 тайлів train_A/C/D (не eval)
                                                                              -> det_int8.onnx
  openvino  OpenVINO IR: FP32 (точність f32 примусово) і INT8 через NNCF на тих самих тайлах
                                                                              -> det_ov_fp32.xml, det_ov_int8.xml
  speed     затримка на тайл 640 x 640, batch 1, CPU, однакова кількість потоків,
            10 раундів з чергуванням варіантів                                -> speed_t<потоки>.csv
  batch     час кадру 1080p (6 тайлів): 6 запусків batch 1 проти одного batch 6; для batch 6 —
            свої ONNX, INT8 і OpenVINO (калібрування — ті самі тайли групами по 6);
            3 повтори, у кожному раунді порядок варіантів перемішується
                                                                              -> *_b6.*, speed_frame_t<потоки>.csv,
                                                                                 speed_frame_runs_t<потоки>.csv
  eval      метрики на eval тим самим кодом, що scripts/evaluate.py (conf 0.45, обраний на val);
            PyTorch — збережені передбачення runs/v2/eval_preds.csv          -> eval_metrics_*.csv, eval_summary.csv
  ci        95 % інтервали: парний бутстреп за кадрами eval (2000 повторів) для mAP@0.5 і
            detection rate / precision на 200–400 м та їхніх різниць з PyTorch -> eval_ci.csv
  demo      відео: детектор (за замовчуванням ONNX FP32 — найшвидший без втрати точності)
            + ByteTrack, ID і сліди треків                                    -> docs/track4_demo_<відео>.mp4 і .webp

Рецепт квантизації й поріг зафіксовано заздалегідь, на eval нічого не підбирається (правило 1).

Приклад:
  python scripts/track4.py
  python scripts/track4.py --steps speed --threads 2
  python scripts/track4.py --steps demo --demo-video eval_F --demo-start 10 --demo-len 15
  python scripts/track4.py --steps demo --demo-model "OpenVINO INT8"
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from _common import elapsed, setup

OUT = Path("runs/v2/track4")
WEIGHTS = Path("runs/v2/weights/best.pt")
TILE = 640
CONF = 0.45          # обрано на val (README)


# ---------------------------------------------------------------- модель

def _sfx(batch):
    return "" if batch == 1 else f"_b{batch}"


def export_fp32(batch=1):
    """ONNX зі сталим входом batch x 3 x 640 x 640 (batch 6 — усі тайли кадру 1080p за один запуск)."""
    dst = OUT / f"det_fp32{_sfx(batch)}.onnx"
    if dst.exists():
        return dst
    from ultralytics import YOLO
    pt = OUT / "det.pt"                       # копія, щоб експорт не писав у runs/v2/weights
    shutil.copy(WEIGHTS, pt)
    # модель v2 працює зі звичайною (one-to-many) головою і NMS (end2end=False), тож і ONNX так само:
    # вихід batch x 5 x N (cx, cy, w, h, conf), NMS — у OnnxDet, як в ultralytics (IoU 0.7)
    shutil.move(YOLO(pt).export(format="onnx", imgsz=TILE, batch=batch, simplify=True, verbose=False), dst)
    return dst


def to_blob(bgr):
    return cv2.dnn.blobFromImage(bgr, 1 / 255, (TILE, TILE), swapRB=True)


def calib_blobs(batch=1, n_calib=128, seed=0):
    """Калібрувальні тайли train групами по batch (для batch 6: 21 група, 126 тайлів)."""
    tiles = calib_tiles(n_calib, seed)
    return [np.concatenate([to_blob(cv2.imread(str(p))) for p in tiles[i:i + batch]])
            for i in range(0, len(tiles) - batch + 1, batch)]


def quantize_int8(fp32, batch=1):
    dst = OUT / f"det_int8{_sfx(batch)}.onnx"
    if dst.exists():
        return dst
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = OUT / f"det_fp32{_sfx(batch)}.pre.onnx"
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv"]
    # вихідні 1x1-згортки голови (бокси cv2.*.2 і класи cv3.*.2) лишаються у float — рецепт заняття 16
    head = [c for c in convs if c.endswith((".2/Conv",)) and ("cv2." in c or "cv3." in c)]

    calib = calib_blobs(batch)
    inp = "images"

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib)

        def get_next(self):
            b = next(self.it, None)
            return None if b is None else {inp: b}

    t = time.time()
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, op_types_to_quantize=["Conv"], nodes_to_exclude=head,
                    calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True,
                                   "CalibPercentile": 99.999})
    print(f"INT8 batch {batch}: {len(convs) - len(head)} з {len(convs)} згорток квантовано, у float: {len(head)}; "
          f"калібрування {len(calib) * batch} тайлів train за {time.time() - t:.0f} с")
    return dst


def session(path, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


class OnnxDet:
    """Тайл BGR 640 x 640 -> (xyxy, conf) у пікселях тайла."""

    def __init__(self, path, threads):
        self.s = session(path, threads)
        self.inp = self.s.get_inputs()[0].name

    def raw(self, blob):
        return self.s.run(None, {self.inp: blob})[0]

    def __call__(self, tile_bgr, conf_min=0.05, iou=0.7, max_det=300):
        y = self.raw(to_blob(tile_bgr))[0].T        # N x 5: cx, cy, w, h, conf
        y = y[y[:, 4] >= conf_min]
        xywh = np.c_[y[:, :2] - y[:, 2:4] / 2, y[:, 2:4]]
        k = np.array(cv2.dnn.NMSBoxes(xywh.tolist(), y[:, 4].tolist(), conf_min, iou, top_k=max_det),
                     dtype=int).reshape(-1)
        b = xywh[k]
        return np.c_[b[:, :2], b[:, :2] + b[:, 2:]], y[k, 4]


def calib_tiles(n_calib=128, seed=0):
    tiles = sorted(p for p in Path("data/tiles/images/train").glob("*.jpg")
                   if p.name.startswith(("train_A", "train_C", "train_D")))
    pick = np.random.default_rng(seed).choice(len(tiles), size=min(n_calib, len(tiles)), replace=False)
    return [tiles[i] for i in sorted(pick)]


def openvino_models(fp32, batch=1):
    """OpenVINO IR: FP32 (точність f32 примусово) і INT8 через NNCF на тих самих 128 тайлах train.
    На CPU INT8 дає виграш саме в OpenVINO, а не в ONNX Runtime QDQ (заняття 16)."""
    import openvino as ov
    f32_xml, i8_xml = OUT / f"det_ov_fp32{_sfx(batch)}.xml", OUT / f"det_ov_int8{_sfx(batch)}.xml"
    core = ov.Core()
    if not f32_xml.exists():
        ov.save_model(ov.convert_model(str(fp32)), str(f32_xml), compress_to_fp16=False)
    if not i8_xml.exists():
        import nncf
        t = time.time()
        model = core.read_model(str(f32_xml))
        calib = calib_blobs(batch)
        data = nncf.Dataset(calib)
        # вихідні згортки голови (бокси й класи) лишаються у float, як і в ONNX Runtime-варіанті
        ignored = nncf.IgnoredScope(patterns=[r".*cv[23]\.\d\.2/Conv.*"], validate=False)
        q = nncf.quantize(model, data, subset_size=len(calib), ignored_scope=ignored)
        ov.save_model(q, str(i8_xml), compress_to_fp16=False)
        print(f"OpenVINO INT8 (NNCF) batch {batch}: калібрування {len(calib) * batch} тайлів train "
              f"за {time.time() - t:.0f} с")
    return f32_xml, i8_xml


class OvDet(OnnxDet):
    def __init__(self, path, threads, f32=False):
        import openvino as ov
        cfg = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "NUM_STREAMS": 1}
        if f32:
            cfg["INFERENCE_PRECISION_HINT"] = "f32"      # інакше CPU з bf16 мовчки рахує не у FP32
        self.c = ov.Core().compile_model(str(path), "CPU", cfg)
        self.req = self.c.create_infer_request()

    def raw(self, blob):
        return self.req.infer({0: blob})[0]


def make_det(name, path, threads):
    if name.startswith("OpenVINO"):
        return OvDet(path, threads, f32="FP32" in name)
    return OnnxDet(path, threads)


def predict_image(det, img, conf_min=0.05, overlap=0.2):
    """Як vehdet.evaluate.predict_image, але з ONNX-детектором: тайли з перекриттям, злиття дублікатів."""
    from vehdet.evaluate import merge_tile_boxes
    from vehdet.tiling import tile_grid
    H, W = img.shape[:2]
    boxes, confs = [], []
    for x0, y0 in tile_grid(W, H, TILE, overlap):
        b, c = det(img[y0:y0 + TILE, x0:x0 + TILE], conf_min)
        boxes.append(b + [x0, y0, x0, y0])
        confs.append(c)
    b, c = np.concatenate(boxes), np.concatenate(confs)
    k = merge_tile_boxes(b, c) if len(b) else np.array([], int)
    return b[k], c[k]


# ---------------------------------------------------------------- кроки

def _size(path):
    path = Path(path)
    return path.stat().st_size + (path.with_suffix(".bin").stat().st_size if path.suffix == ".xml" else 0)


def step_speed(models, threads, n=300, warm=30):
    import pandas as pd
    import torch
    from ultralytics import YOLO
    tiles = sorted(Path("data/tiles/images/val").glob("*.jpg"))[:50] or \
        sorted(Path("data/tiles/images/train").glob("*.jpg"))[:50]
    blobs = [to_blob(cv2.imread(str(p))) for p in tiles]
    torch.set_num_threads(threads)
    net = YOLO(WEIGHTS).model.fuse().eval()

    fns = {"PyTorch FP32": lambda b: net(torch.from_numpy(b))}
    fns.update({name: make_det(name, path, threads).raw for name, path in models.items()})
    res = {k: [] for k in fns}
    rounds = 10                                   # раунди з чергуванням (протокол заняття 16):
    with torch.inference_mode():                  # фонове навантаження ділиться між варіантами порівну
        for fn in fns.values():
            for i in range(warm):
                fn(blobs[i % len(blobs)])
        for r in range(rounds):
            for k, fn in fns.items():
                for i in range(n // rounds):
                    t = time.perf_counter_ns()
                    fn(blobs[i % len(blobs)])
                    res[k].append((time.perf_counter_ns() - t) / 1e6)
    res = {k: np.array(v) for k, v in res.items()}
    base = np.median(res["PyTorch FP32"])
    rows = []
    for k, ts in res.items():
        med = float(np.median(ts))
        rows.append({"backend": k, "threads": threads, "tile_ms_p50": round(med, 2),
                     "tile_ms_p95": round(float(np.percentile(ts, 95)), 2),
                     "fps_1080p_6tiles": round(1000 / (6 * med), 2),
                     "speedup_vs_pytorch": round(base / med, 2),
                     "size_mb": round(_size(models[k]) / 1e6, 2) if k in models
                     else round(WEIGHTS.stat().st_size / 1e6, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"speed_t{threads}.csv", index=False)
    print(f"\n== швидкість, тайл 640 x 640, batch 1, CPU, {threads} потоки, {n} прогонів після прогріву {warm}, "
          f"{rounds} раундів з чергуванням")
    print(df.to_string(index=False))


def step_batch(models1, models6, threads, n=100, warm=10, repeats=3, seed=0):
    """Час кадру 1080p (6 тайлів): 6 запусків batch 1 проти одного запуску batch 6, лише мережа."""
    import pandas as pd
    import torch
    tiles = sorted(Path("data/tiles/images/val").glob("*.jpg"))[:48] or \
        sorted(Path("data/tiles/images/train").glob("*.jpg"))[:48]
    one = [to_blob(cv2.imread(str(p))) for p in tiles]
    frames = [one[i:i + 6] for i in range(0, len(one), 6)]                 # 8 «кадрів» по 6 тайлів
    six = [np.concatenate(f) for f in frames]
    torch.set_num_threads(threads)
    from ultralytics import YOLO
    net = YOLO(WEIGHTS).model.fuse().eval()

    def pt(b):
        y = net(torch.from_numpy(b))
        return (y[0] if isinstance(y, (list, tuple)) else y).numpy()

    raw1 = {"PyTorch FP32": pt, **{k: make_det(k, p, threads).raw for k, p in models1.items()}}
    raw6 = {"PyTorch FP32": pt, **{k: make_det(k, p, threads).raw for k, p in models6.items()}}
    fns = {}
    for k in raw1:
        fns[(k, "6 x batch 1")] = lambda f, r=raw1[k]: [r(b) for b in frames[f]]
        fns[(k, "batch 6")] = lambda f, r=raw6[k]: r(six[f])

    with torch.inference_mode():
        for k in raw1:                            # перевірка: batch 6 рахує те саме, що 6 x batch 1
            a = np.concatenate([np.asarray(y) for y in fns[(k, "6 x batch 1")](0)])
            b = np.asarray(fns[(k, "batch 6")](0))
            print(f"{k}: вихід batch 6 {b.shape}, макс. різниця з 6 x batch 1 по conf "
                  f"{np.abs(a[:, 4] - b[:, 4]).max():.4f}")
        # repeats повних повторів; у кожному раунді порядок варіантів перемішується (seed фіксований),
        # щоб жоден варіант не йшов завжди після «важкого» сусіда
        rng, keys, rounds, runs = np.random.default_rng(seed), list(fns), 10, []
        for rep in range(repeats):
            res = {k: [] for k in keys}
            for j in rng.permutation(len(keys)):
                for i in range(warm):
                    fns[keys[j]](i % len(frames))
            for r in range(rounds):
                for j in rng.permutation(len(keys)):
                    for i in range(n // rounds):
                        t = time.perf_counter_ns()
                        fns[keys[j]](i % len(frames))
                        res[keys[j]].append((time.perf_counter_ns() - t) / 1e6)
            for (k, mode), ts in res.items():
                runs.append({"repeat": rep + 1, "backend": k, "mode": mode,
                             "frame_ms_p50": round(float(np.median(ts)), 1),
                             "frame_ms_p95": round(float(np.percentile(ts, 95)), 1)})
            print(f"повтор {rep + 1} з {repeats}: " + ", ".join(
                f"{k} {m} {np.median(v):.0f}" for (k, m), v in res.items()))
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / f"speed_frame_runs_t{threads}.csv", index=False)

    # по кожному повтору: виграш batch 6 і прискорення найкращого режиму до найкращого режиму PyTorch
    w = runs.pivot_table(index=["repeat", "backend"], columns="mode", values="frame_ms_p50").reset_index()
    w["gain"] = w["6 x batch 1"] / w["batch 6"]
    w["best"] = w[["6 x batch 1", "batch 6"]].min(axis=1)
    w["speedup"] = w.repeat.map(w[w.backend == "PyTorch FP32"].set_index("repeat").best) / w.best

    def mr(s, d=1):                                   # медіана [мін–макс] по повторах
        return f"{s.median():.{d}f} [{s.min():.{d}f}–{s.max():.{d}f}]"

    rows = []
    for k in raw1:
        g = w[w.backend == k]
        p95 = runs[runs.backend == k].groupby("mode").frame_ms_p95.median()
        best = "batch 6" if g["batch 6"].median() < g["6 x batch 1"].median() else "6 x batch 1"
        rows.append({"backend": k, "ms_6xb1": mr(g["6 x batch 1"], 0), "ms_b6": mr(g["batch 6"], 0),
                     "p95_6xb1": round(p95["6 x batch 1"]), "p95_b6": round(p95["batch 6"]),
                     "b6_gain": mr(g.gain, 2), "best_mode": best,
                     "fps_best": round(1000 / g.best.median(), 1), "speedup_vs_pytorch": mr(g.speedup, 2)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"speed_frame_t{threads}.csv", index=False)
    print(f"\n== час кадру 1080p = 6 тайлів 640, мс, CPU, {threads} потоки; {repeats} повтори по {n} кадрів "
          f"після прогріву {warm}, {rounds} раундів з перемішаним порядком; медіана [мін–макс] по повторах")
    print(df.to_string(index=False))


def _ap_parts(P, G):
    """Як evaluate.ap50 («разом», 0–400 м), але для бутстрепу: кадр, conf і tp кожного передбачення.
    Зіставлення жадібне за спаданням conf у межах кадру, тож tp не залежить від вибірки кадрів."""
    from vehdet.evaluate import iou_matrix
    cols = ["x1", "y1", "x2", "y2"]
    p = P.sort_values("conf", ascending=False).reset_index(drop=True)
    gb = {k: v[cols].values for k, v in G.groupby(["video", "frame"])}
    used = {k: np.zeros(len(v), bool) for k, v in gb.items()}
    tp = np.zeros(len(p), bool)
    for i, r in enumerate(p.itertuples()):
        k = (r.video, r.frame)
        if k in gb:
            m = iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), gb[k])[0]
            m[used[k]] = 0
            j = int(m.argmax())
            if m[j] >= 0.5:
                tp[i], used[k][j] = True, True
    return p, tp


def _ap(conf, tp, w_pred, n_gt):
    """AP за all-point з огинаючою; w_pred — скільки разів кадр передбачення потрапив у вибірку."""
    keep = w_pred > 0
    conf, tp, w = conf[keep], tp[keep], w_pred[keep]
    o = np.argsort(-conf, kind="stable")
    tp, w = tp[o], w[o]
    ctp, cnt = np.cumsum(tp * w), np.cumsum(w)
    rec = np.concatenate([[0], ctp / n_gt, [ctp[-1] / n_gt if len(ctp) else 0]])
    prec = np.concatenate([[1], ctp / np.maximum(cnt, 1), [0]])
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(rec) * prec[1:]))


def step_ci(models, reps=2000, seed=0):
    """95 % інтервали на eval: парний бутстреп за кадрами (ті самі кадри для всіх варіантів), як
    scripts/exp_round_ci.py: mAP@0.5 0–400 м і detection rate / precision на 200–400 м (conf 0.45)
    кожного варіанта та їхні різниці з PyTorch FP32."""
    import pandas as pd
    from vehdet import evaluate
    videos, bands = ["eval_E", "eval_F"], ("0-200", "200-400")
    ign = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    gt, frm = evaluate.load_gt("data/labels_eval", videos)
    fkeys = list(zip(frm.video, frm.frame))
    fidx = {k: i for i, k in enumerate(fkeys)}
    keyset = set(fkeys)
    inside = lambda d: evaluate.apply_ignore(d[[k in keyset for k in zip(d.video, d.frame)]], ign)
    G = evaluate.add_band(inside(gt))
    G = G[G.band.isin(bands)]
    ngt_f = np.bincount([fidx[k] for k in zip(G.video, G.frame)], minlength=len(fkeys))

    preds = {"PyTorch FP32": pd.read_csv("runs/v2/eval_preds.csv")}
    preds.update({k: pd.read_csv(OUT / f"eval_preds_{Path(p).stem}.csv") for k, p in models.items()})
    parts = {}
    for name, pr in preds.items():
        P = evaluate.add_band(inside(pr))
        p, tp = _ap_parts(P[P.band.isin(bands)], G)
        f_ap = np.array([fidx[k] for k in zip(p.video, p.frame)])
        g, q = evaluate.match(inside(pr), inside(gt), conf=CONF, iou=0.3)   # як у metrics, IoU 0.3
        g, q = g[g.band == "200-400"], q[q.band == "200-400"]
        cnt = lambda d, col=None: np.bincount([fidx[k] for k in zip(d.video, d.frame)],
                                              weights=None if col is None else d[col].astype(float),
                                              minlength=len(fkeys))
        parts[name] = (p.conf.values, tp, f_ap, cnt(g), cnt(g, "hit"), cnt(q), cnt(q, "tp"))
        ap_full = _ap(p.conf.values, tp, np.ones(len(tp)), ngt_f.sum())
        print(f"{name}: mAP@0.5 {ap_full:.3f} (evaluate.ap50: "
              f"{evaluate.ap50(pr, gt, frm, ignore=ign)['разом']:.3f})")

    def stats(pt, w):
        conf, tp, f_ap, n, k, npd, ntp = pt
        return (_ap(conf, tp, w[f_ap], (w * ngt_f).sum()),
                (w * k).sum() / (w * n).sum(), (w * ntp).sum() / max((w * npd).sum(), 1))

    rng = np.random.default_rng(seed)
    F = len(fkeys)
    W = [np.bincount(rng.integers(0, F, F), minlength=F).astype(float) for _ in range(reps)]
    full = {k: np.array(stats(v, np.ones(F))) for k, v in parts.items()}
    boot = {k: np.array([stats(v, w) for w in W]) for k, v in parts.items()}
    q = lambda v: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
    rows = []
    for k in parts:
        for j, m in enumerate(["mAP@0.5 0-400", "detection rate 200-400", "precision 200-400"]):
            d = boot[k][:, j] - boot["PyTorch FP32"][:, j]
            rows.append({"backend": k, "metric": m, "value": round(full[k][j], 3), "ci95": q(boot[k][:, j]),
                         "diff_vs_pytorch": round(full[k][j] - full["PyTorch FP32"][j], 3),
                         "diff_ci95": q(d) if k != "PyTorch FP32" else "",
                         "share_diff_gt0": round(float((d > 0).mean()), 3) if k != "PyTorch FP32" else ""})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "eval_ci.csv", index=False)
    print(f"\n== eval, парний бутстреп за кадрами ({F} кадрів, {reps} повторів), 95 % інтервали")
    print(df.to_string(index=False))


def step_eval(models, threads):
    import pandas as pd
    from tqdm.auto import tqdm
    from vehdet import evaluate
    videos, frames_dir = ["eval_E", "eval_F"], Path("data/frames_eval")
    ignore = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    gt, frm = evaluate.load_gt("data/labels_eval", videos)
    paths = [frames_dir / f.video / f"{f.frame}.jpg" for f in frm.itertuples()]
    tracks = evaluate.link_tracks(gt, frames_dir)

    preds = {"PyTorch FP32": pd.read_csv("runs/v2/eval_preds.csv")}
    for name, path in models.items():
        det, rows = make_det(name, path, threads), []
        for p in tqdm(sorted(paths), desc=name):
            b, c = predict_image(det, cv2.imread(str(p)))
            for (x1, y1, x2, y2), cf in zip(b, c):
                rows.append({"video": p.parent.name, "frame": p.stem, "t": evaluate.frame_time(p.stem),
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": float(cf)})
        preds[name] = pd.DataFrame(rows, columns=["video", "frame", "t", "x1", "y1", "x2", "y2", "conf"])
        preds[name].to_csv(OUT / f"eval_preds_{Path(path).stem}.csv", index=False)

    summary = []
    for name, p in preds.items():
        res = evaluate.metrics(p, gt, frm, conf=CONF, tracks=tracks, ignore=ignore)
        ap = evaluate.ap50(p, gt, frm, ignore=ignore)
        res.to_csv(OUT / f"eval_metrics_{name.replace(' ', '_')}.csv", index=False)
        print(f"\n== {name}, conf {CONF}")
        print(res.round(3).to_string(index=False))
        print("mAP@0.5:", {k: round(v, 3) for k, v in ap.items()})
        summary.append({"backend": name, **{f"mAP50_{k}": round(v, 3) for k, v in ap.items()}})
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "eval_summary.csv", index=False)
    print("\n== підсумок mAP@0.5\n" + s.to_string(index=False))


def step_demo(name, path, threads, video, start, length, hz, out):
    from types import SimpleNamespace
    from ultralytics.trackers.byte_tracker import BYTETracker
    from vehdet.track import _Dets
    cap = cv2.VideoCapture(f"data/videos/{video}.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(int(round(fps / hz)), 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    det = make_det(name, path, threads)
    trk = BYTETracker(SimpleNamespace(track_high_thresh=CONF, track_low_thresh=0.1, new_track_thresh=CONF,
                                      track_buffer=int(hz), match_thresh=0.8, fuse_score=True))
    writer, trails, ms, i = None, {}, [], 0
    rng = np.random.default_rng(0)
    colors = {}
    n_frames = int(length * fps)
    while i < n_frames:
        ok, img = cap.read()
        if not ok:
            break
        if i % step:
            i += 1
            continue
        t = time.perf_counter()
        b, c = predict_image(det, img)
        keep = c >= 0.1
        D = _Dets(b[keep].astype(np.float32), c[keep].astype(np.float32), np.zeros(keep.sum(), np.float32))
        tr = trk.update(D)
        ms.append((time.perf_counter() - t) * 1000)
        s = 1080 / img.shape[0]
        vis = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for r in tr:
            x1, y1, x2, y2 = (r[:4] * s).astype(int)
            tid = int(r[4])
            col = colors.setdefault(tid, tuple(int(v) for v in rng.integers(60, 255, 3)))
            trails.setdefault(tid, []).append(((x1 + x2) // 2, (y1 + y2) // 2))
            pts = np.array(trails[tid][-15:], np.int32)
            cv2.polylines(vis, [pts], False, col, 2)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            cv2.putText(vis, str(tid), (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        H, W = img.shape[:2]
        n_tiles = len(__import__("vehdet.tiling", fromlist=["tile_grid"]).tile_grid(W, H, TILE, 0.2))
        txt = [f"{name}, CPU {threads} threads + ByteTrack",
               f"{W}x{H}, {n_tiles} tiles 640, {ms[-1]:.0f} ms/frame, tracks {len(tr)}"]
        for k, line in enumerate(txt):
            cv2.putText(vis, line, (10, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(vis, line, (10, 28 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if writer is None:
            for cc in ("avc1", "mp4v"):
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*cc), hz, (vis.shape[1], vis.shape[0]))
                if writer.isOpened():
                    break
        writer.write(vis)
        i += 1
    writer.release()
    webp_from_mp4(out, int(hz))
    print(f"демо -> {out}: {len(ms)} кадрів по {hz} Гц, детекція + трекінг p50 {np.median(ms):.0f} мс, "
          f"p95 {np.percentile(ms, 95):.0f} мс на кадр")


def webp_from_mp4(mp4, hz, top=640):
    """Анімований webp для слайда: верхні top рядків кадру, кожен 2-й кадр (hz / 2 Гц)."""
    from PIL import Image
    cap, frames, k = cv2.VideoCapture(str(mp4)), [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if k % 2 == 0:
            frames.append(Image.fromarray(cv2.cvtColor(f[:top], cv2.COLOR_BGR2RGB)))
        k += 1
    cap.release()
    frames[0].save(mp4.with_suffix(".webp"), save_all=True, append_images=frames[1:],
                   duration=int(2000 / hz), loop=0, quality=70, method=4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["export", "quant", "openvino", "speed", "batch", "eval", "ci", "demo"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--demo-video", default="eval_F")
    ap.add_argument("--demo-start", type=float, default=10.0)
    ap.add_argument("--demo-len", type=float, default=15.0)
    ap.add_argument("--demo-hz", type=float, default=10.0)
    ap.add_argument("--demo-model", default="ONNX FP32",
                    help="назва з таблиці швидкості: ONNX FP32, ONNX INT8, OpenVINO FP32, OpenVINO INT8")
    args = ap.parse_args()
    setup("track4", keep_awake=True)
    print("Параметри:", vars(args))
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = export_fp32() if "export" in args.steps or (OUT / "det_fp32.onnx").exists() else None
    int8 = quantize_int8(fp32) if "quant" in args.steps else (OUT / "det_int8.onnx")
    models = {"ONNX FP32": fp32, "ONNX INT8": int8}
    if "openvino" in args.steps or (OUT / "det_ov_int8.xml").exists():
        ov32, ov8 = openvino_models(fp32)
        models.update({"OpenVINO FP32": ov32, "OpenVINO INT8": ov8})
    if "speed" in args.steps:
        step_speed(models, args.threads)
    if "batch" in args.steps:
        fp32_6 = export_fp32(batch=6)
        ov32_6, ov8_6 = openvino_models(fp32_6, batch=6)
        models6 = {"ONNX FP32": fp32_6, "ONNX INT8": quantize_int8(fp32_6, batch=6),
                   "OpenVINO FP32": ov32_6, "OpenVINO INT8": ov8_6}
        step_batch(models, models6, args.threads)
    if "eval" in args.steps:
        step_eval(models, args.threads)
    if "ci" in args.steps:
        step_ci(models)
    if "demo" in args.steps:
        out = Path("docs") / f"track4_demo_{args.demo_video}.mp4"
        step_demo(args.demo_model, models[args.demo_model], args.threads, args.demo_video,
                  args.demo_start, args.demo_len, args.demo_hz, out)
    print(f"\nГотово за {elapsed(t0)}")


if __name__ == "__main__":
    main()
