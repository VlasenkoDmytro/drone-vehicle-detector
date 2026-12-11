"""Виявлення руху на відео з нерухомою камерою (train_A) як «друга модель» для якорів.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Перевірка руху на A».

Для кожного ключового кадру t: кадри t − Δ, t, t + Δ з відео (Δ = --delta с), сірі, розмиття 5 × 5;
піксель рухомий, якщо |I(t) − I(t − Δ)| > поріг і |I(t + Δ) − I(t)| > поріг (різниця трьох кадрів:
без «привида» сусіднього кадру). Компенсації руху камери немає — лише для майже нерухомої камери.
Для кожного бокса — частка рухомих пікселів. Проти GT v1 (довідково):
  1. покриття: частка авто v1 з рухом усередині бокса
  2. рух як ознака «авто» для кандидатів (розмітка кола 2): precision за джерелом і роллю
  3. «якір руху»: мітки кола 2 + кандидати з рухом -> скільки міток і з якою precision / recall

Приклад:
  python scripts/exp_motion.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="train_A")
    ap.add_argument("--teacher", default="data/exp_track/round2/teacher_boxes.csv")
    ap.add_argument("--delta", type=float, default=1 / 6)
    ap.add_argument("--thr", nargs="+", type=int, default=[10, 15, 25], help="пороги різниці яскравості")
    ap.add_argument("--out", default="data/exp_track/motion")
    args = ap.parse_args()

    setup("exp_motion", keep_awake=False)
    import cv2
    import numpy as np
    import pandas as pd
    from vehdet import evaluate, track

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt, frm = evaluate.load_gt("data/labels", [args.video])
    tb = pd.read_csv(args.teacher)
    tb = tb[tb.video == args.video].copy()
    tb["v1"] = track.label_boxes(tb, gt).gt_status.reindex(tb.index).values == "car"

    # --- кадри t − Δ, t, t + Δ з відео
    cap = cv2.VideoCapture(str(Path("data/videos") / f"{args.video}.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(args.delta * fps))

    def gray(idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.clip(idx, 0, n_fr - 1)))
        ok, f = cap.read()
        return cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16)

    diffs = {}
    for f in sorted(frm.frame, key=evaluate.frame_time):
        i = round(evaluate.frame_time(f) * fps)
        a, b, c = gray(i - step), gray(i), gray(i + step)
        diffs[f] = np.minimum(np.abs(b - a), np.abs(c - b))
    cap.release()
    print(f"{args.video}: {fps:.0f} кадрів/с, Δ = {step} кадрів ({step / fps:.3f} с), ключових кадрів {len(diffs)}")

    def frac(df, thr):
        res = np.zeros(len(df))
        for j, (f, x1, y1, x2, y2) in enumerate(zip(df.frame, df.x1, df.y1, df.x2, df.y2)):
            m = diffs[f][int(max(y1, 0)):int(np.ceil(y2)), int(max(x1, 0)):int(np.ceil(x2))] > thr
            res[j] = m.mean() if m.size else 0.0
        return res

    rows, rows_c, rows_a = [], [], []
    for thr in args.thr:
        g = frac(gt, thr)
        tb["mov"] = frac(tb, thr)
        for fmin in (0.05, 0.1, 0.2, 0.3):
            mv = tb.mov >= fmin
            rows.append({"поріг": thr, "частка рухомих у боксі ≥": fmin,
                         "авто v1 з рухом": f"{(g >= fmin).mean():.2f}",
                         "кандидатів з рухом": int(mv.sum()),
                         "з них авто v1": f"{tb.v1[mv].mean():.3f}",
                         "кандидатів без руху: авто v1": f"{tb.v1[~mv].mean():.3f}"})
            new = mv & (tb.role == "grey")
            lab = (tb.role == "car") | mv
            hit = track.label_boxes(tb[lab], gt)
            rows_a.append({"поріг": thr, "частка ≥": fmin, "міток коло 2": int((tb.role == "car").sum()),
                           "+ з сірої зони за рухом": int(new.sum()),
                           "з них авто v1": f"{tb.v1[new].mean():.3f}" if new.any() else "—",
                           "міток разом": int(lab.sum()),
                           "precision (v1)": f"{tb.v1[lab].mean():.3f}",
                           "recall (v1)": f"{hit.loc[hit.gt_status == 'car', 'gt_idx'].nunique() / len(gt):.3f}"})
        if thr == args.thr[1 if len(args.thr) > 1 else 0]:
            for (src, role), x in tb.groupby(["source", "role"]):
                rows_c.append({"джерело": src, "роль (коло 2)": role, "боксів": len(x),
                               "авто v1": f"{x.v1.mean():.2f}",
                               "з рухом ≥ 0.1": int((x.mov >= 0.1).sum()),
                               "авто v1 серед з рухом": f"{x.v1[x.mov >= 0.1].mean():.2f}" if (x.mov >= 0.1).any() else "—",
                               "авто v1 серед без руху": f"{x.v1[x.mov < 0.1].mean():.2f}" if (x.mov < 0.1).any() else "—"})
    print("\n== Рух як ознака «авто» (проти GT v1)")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n== За джерелом і роллю (поріг {args.thr[1 if len(args.thr) > 1 else 0]}, частка ≥ 0.1)")
    print(pd.DataFrame(rows_c).to_string(index=False))
    print("\n== «Якір руху»: мітки кола 2 + кандидати з рухом")
    ra = pd.DataFrame(rows_a)
    print(ra.to_string(index=False))
    ra.to_csv(out / f"motion_{args.video}.csv", index=False)

    # прев'ю: маска руху на одному кадрі
    f = sorted(diffs)[len(diffs) // 2]
    img = cv2.imread(str(Path("data/frames") / args.video / f"{f}.jpg"))
    img[diffs[f] > args.thr[1 if len(args.thr) > 1 else 0]] = (0, 0, 255)
    cv2.imwrite(str(out / f"motion_{f}.jpg"), img)
    print("Збережено в", out)


if __name__ == "__main__":
    main()
