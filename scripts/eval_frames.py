"""Кадри eval з передбаченнями й розміткою -> docs/eval_frames_<відео>.jpg.

Те саме зіставлення, що в метриках (conf 0.35, IoU >= 0.3, зони ігнорування):
  зелений  - бокс моделі, зіставлений з розміченим авто (знайдено)
  червоний - бокс моделі без авто (хибне спрацювання)
  жовтий   - розмічене авто, яке модель пропустила
  сірий    - зона ігнорування (неоднозначний об'єкт, не рахується)
Передбачення беруться з runs/trunc/eval_preds.csv (python scripts/evaluate.py).
Для кожного кадру: повний кадр і збільшений фрагмент (--zoom), бо далекі авто дрібні.

Приклад:
  python scripts/eval_frames.py
  python scripts/eval_frames.py --preds runs/v2/eval_preds.csv --conf 0.45 --label "v2 (trunc, auto labels)" --suffix _v2
"""
import argparse
from pathlib import Path

from _common import setup

COLORS = {"tp": (60, 200, 60), "fp": (40, 40, 230), "fn": (0, 220, 255), "ign": (160, 160, 160)}
LEGEND = [("tp", "found"), ("fp", "false alarm"), ("fn", "missed (GT)"), ("ign", "ignore zone")]

# кадр: збільшений фрагмент (x1, y1, x2, y2) у пікселях повного кадру
DEFAULT = {"eval_E_0009.00s": None,
           "eval_F_0015.00s": (1000, 320, 1720, 1000)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", nargs="+", default=list(DEFAULT), help="імена кадрів eval")
    ap.add_argument("--preds", default="runs/trunc/eval_preds.csv")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--height", type=int, default=1100, help="висота панелі, px")
    ap.add_argument("--label", default="trunc", help="назва моделі на кадрі (латиницею: шрифт OpenCV без кирилиці)")
    ap.add_argument("--suffix", default="", help="суфікс імені файлу, напр. _v2 -> docs/eval_frames_<кадр>_v2.jpg")
    args = ap.parse_args()

    setup("eval_frames", keep_awake=False)
    import cv2
    import numpy as np
    import pandas as pd
    from vehdet import evaluate

    videos = sorted({f.rsplit("_", 1)[0] for f in args.frames})
    gt, frm = evaluate.load_gt("data/labels_eval", videos)
    ignore = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    preds = pd.read_csv(args.preds)
    keys = set(zip(frm.video, frm.frame))
    inside = lambda d: evaluate.apply_ignore(d[[k in keys for k in zip(d.video, d.frame)]], ignore)
    g, p = evaluate.match(inside(preds), inside(gt), conf=args.conf)

    def draw(img, frame, th):
        boxes = []
        if ignore is not None:
            boxes += [("ign", r) for r in ignore[ignore.frame == frame].itertuples()]
        boxes += [("fn", r) for r in g[(g.frame == frame) & ~g.hit].itertuples()]
        boxes += [("tp" if r.tp else "fp", r) for r in p[p.frame == frame].itertuples()]
        for kind, r in boxes:
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), COLORS[kind], th,
                          cv2.LINE_AA)
        return {k: sum(b[0] == k for b in boxes) for k in COLORS}

    def label(img, text, y, scale):
        cv2.putText(img, text, (int(12 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale,
                    (255, 255, 255), max(1, round(scale)), cv2.LINE_AA)

    for frame in args.frames:
        video = frame.rsplit("_", 1)[0]
        img = cv2.imread(f"data/frames_eval/{video}/{frame}.jpg")
        zoom = DEFAULT.get(frame)
        # повний кадр: тонкі лінії в масштабі показу
        s = args.height / img.shape[0]
        full = img.copy()
        n = draw(full, frame, max(2, round(2 / s)))
        full = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        panels = [full]
        if zoom:
            x1, y1, x2, y2 = zoom
            cv2.rectangle(full, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)),
                          (255, 255, 255), 1, cv2.LINE_AA)
            crop = img.copy()
            z = args.height / (y2 - y1)
            draw(crop, frame, max(2, round(2 / z)))
            crop = cv2.resize(crop[y1:y2, x1:x2], None, fx=z, fy=z,
                              interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
            panels.append(crop)
        out = cv2.hconcat([np.pad(q, ((0, 0), (0, 8), (0, 0)), constant_values=255) for q in panels])
        bar = np.full((116, out.shape[1], 3), 30, np.uint8)
        label(bar, f"{frame}   {args.label}, conf {args.conf}", 28, 1)
        label(bar, f"found {n['tp']}, false alarms {n['fp']}, missed {n['fn']}"
                   + (f", ignore zones {n['ign']}" if n["ign"] else ""), 58, 1)
        x = 12
        for k, name in LEGEND:
            if k == "ign" and not n["ign"]:
                continue
            cv2.rectangle(bar, (x, 78), (x + 22, 100), COLORS[k], 3)
            cv2.putText(bar, name, (x + 30, 97), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                        cv2.LINE_AA)
            x += 48 + 11 * len(name)
        out_path = Path(f"docs/eval_frames_{frame}{args.suffix}.jpg")
        cv2.imwrite(str(out_path), cv2.vconcat([bar, out]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(out_path, n)


if __name__ == "__main__":
    main()
