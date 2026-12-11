"""Експеримент «трекінг для розмітки», етап 2: треки з кандидатів YOLO + DINO і порівняння
правил автоприйняття з перевіреною вручну розміткою val (data/labels/train_B, кадри кожну 1 с).

Правила (на кадрах з GT):
  усі кандидати            — нижня межа precision
  бокс: both               — як у першій перевірці train
  бокс: якір               — both з conf DINO >= --anchor (правило з аудиту)
  трек з якорем            — усі бокси треку, де є хоча б один якір
  трек з якорем + пропуски — те саме + інтерпольовані бокси в пропущених кадрах треку
Навантаження на людину: скільки боксів / треків лишається на ручну перевірку.

Приклад:
  python scripts/exp_track.py                                 # щільні кадри data/exp_track
  python scripts/exp_track.py --boxes data/pseudo/merged_boxes_dist.csv --frames data/frames
  python scripts/exp_track.py ... --gt data/exp_track/relabel/labels_v2 --ignore data/exp_track/relabel/labels_v2/ignore.json
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", default="data/exp_track/pseudo/merged_boxes_dist.csv")
    ap.add_argument("--frames", default="data/exp_track/frames")
    ap.add_argument("--video", default="train_B")
    ap.add_argument("--anchor", type=float, default=0.4)
    ap.add_argument("--gt", default="data/labels", help="GT v1: data/labels; GT v2: data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default=None, help="зони ігнорування (для GT v2: labels_v2/ignore.json)")
    ap.add_argument("--max-gap", type=int, default=2)
    ap.add_argument("--out", default="data/exp_track")
    args = ap.parse_args()

    setup("exp_track", keep_awake=False)
    import pandas as pd
    from vehdet import evaluate, track

    print("Параметри:", vars(args))
    boxes = pd.read_csv(args.boxes)
    boxes = boxes[boxes.video == args.video]
    boxes, motion = track.link(boxes, args.frames, max_gap=args.max_gap)
    summ = track.summarize(boxes, motion, anchor_dino=args.anchor)
    gaps = track.fill_gaps(boxes, motion, max_gap=args.max_gap)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = Path(args.frames).name
    boxes.to_csv(out / f"tracks_boxes_{args.video}_{tag}.csv", index=False)
    summ.to_csv(out / f"tracks_{args.video}_{tag}.csv", index=False)

    cams = pd.DataFrame([(f, M[0, 2], M[1, 2], (M[0, 0] ** 2 + M[1, 0] ** 2) ** 0.5)
                         for f, M in motion[args.video].items()], columns=["frame", "dx", "dy", "scale"])
    print(f"Рух камери між кадрами: |dx| медіана {cams.dx.abs().median():.1f} px, "
          f"|dy| {cams.dy.abs().median():.1f} px, масштаб {cams.scale.min():.3f}–{cams.scale.max():.3f}")
    print(f"Кадрів: {boxes.frame.nunique()}, кандидатів: {len(boxes)}, треків: {len(summ)} "
          f"(з 1 бокса: {(summ.n == 1).sum()}), інтерпольованих боксів: {len(gaps)}")

    gt, gt_frm = evaluate.load_gt(args.gt, [args.video])
    ign = evaluate.load_ignore(args.ignore)
    gt_frames = set(gt_frm.frame)
    anchor_tracks = set(summ.track[summ.n_anchor > 0])
    is_anchor = (boxes.source == "both") & (boxes.conf_dino >= args.anchor)
    rules = {
        "усі кандидати": boxes,
        "бокс: both": boxes[boxes.source == "both"],
        "бокс: якір": boxes[is_anchor],
        "трек з якорем": boxes[boxes.track.isin(anchor_tracks)],
        "трек з якорем + пропуски": pd.concat([boxes[boxes.track.isin(anchor_tracks)],
                                                gaps[gaps.track.isin(anchor_tracks)] if len(gaps) else gaps]),
    }
    rows = []
    for name, p in rules.items():
        p = p[p.frame.isin(gt_frames)]
        tp, fp, fn = track.match_gt(p, gt, ignore=ign)
        rows.append({"правило": name, "боксів": len(p), "TP": tp, "FP": fp, "FN": fn,
                     "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)})
    res = pd.DataFrame(rows)
    print(f"\nПорівняння з GT val ({len(gt)} авто на {gt.frame.nunique()} кадрах, IoU >= 0.5):")
    print(res.to_string(index=False))
    res.to_csv(out / f"rules_{args.video}_{tag}.csv", index=False)

    rest_boxes = (~is_anchor).sum()
    rest_tracks = (summ.n_anchor == 0).sum()
    print(f"\nНа ручну перевірку: боксів без якоря {rest_boxes} (по одному) "
          f"або треків без якоря {rest_tracks} (рішення на трек)")
    moving = summ[summ.n > 1]
    print(f"Треки з > 1 бокса: {len(moving)}, з них рухомих (зсув відносно землі > 2 розмірів): "
          f"{(moving.move > 2).sum()}")
    print("\nТреки без якоря, за довжиною:")
    print(summ[summ.n_anchor == 0].n.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
