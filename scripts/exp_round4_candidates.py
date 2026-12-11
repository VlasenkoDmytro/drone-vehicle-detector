"""Коло 4: кандидати «учень кола 3 + DINO» замість «YOLO з COCO + DINO».

Документ: docs/experiments/track_assisted_labeling.uk.md, «Коло 4».

  1. учень (ваги best.pt) на ключових кадрах data/frames тайлами 640 (як на eval);
     передбачення кешуються в <out>/student_preds.csv
  2. для кожного порогу conf учня: злиття з боксами DINO (merge.match, ті самі IoU і поріг DINO,
     що в data/pseudo) -> <out>/merged_boxes_dist[_c<conf>].csv; source: both / yolo_only (лише
     учень) / dino_only — як у колишньому злитті, тож вчитель (exp_round1_labels.py) працює без змін
  --union: ще й YOLO з COCO + бокси учня (перший поріг), що не збігаються з YOLO; для перевірки
     пишеться й злиття лише YOLO з COCO (має повторити data/pseudo/merged_boxes_dist.csv)
  3. кеш ембедингів DINOv2 копіюється в <out>/emb (нові бокси дописуються туди, а не в спільний)

Приклад:
  python scripts/exp_round4_candidates.py --conf 0.45 0.25
  python scripts/exp_round4_candidates.py --union
"""
import argparse
import shutil
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="data/exp_track/round3/runs/trunc/weights/best.pt")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--dino", default="data/pseudo/dino")
    ap.add_argument("--dino-min-conf", type=float, default=0.25)
    ap.add_argument("--iou-thr", type=float, default=0.4)
    ap.add_argument("--conf", nargs="+", type=float, default=[0.45, 0.25],
                    help="пороги conf учня; перший — основний файл merged_boxes_dist.csv")
    ap.add_argument("--union", action="store_true",
                    help="ще й об'єднання: YOLO з COCO + бокси учня (перший поріг), що не збігаються "
                         "з YOLO (IoU < --iou-thr) -> merged_boxes_dist_union.csv")
    ap.add_argument("--yolo", default="data/pseudo/yolo", help="бокси YOLO з COCO (для --union)")
    ap.add_argument("--emb-src", default="data/exp_track/methods")
    ap.add_argument("--out", default="data/exp_track/round4")
    args = ap.parse_args()

    setup("exp_round4_candidates", keep_awake=True)
    import pandas as pd
    from vehdet import distance, evaluate, merge

    print("Параметри:", vars(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = sorted(Path(args.frames).glob("train_*/*.jpg"))
    preds = evaluate.predict_frames(args.weights, paths, out_csv=out / "student_preds.csv",
                                    conf_min=min(args.conf))
    print(f"Учень: {len(preds)} боксів на {len(paths)} кадрах")

    def student(stem, c):
        sp = preds[(preds.frame == stem) & (preds.conf >= c)]
        return [{"xyxy": [r.x1, r.y1, r.x2, r.y2], "conf": r.conf} for r in sp.itertuples()]

    def union(video, stem, c):
        """YOLO з COCO + бокси учня, що не збігаються з жодним боксом YOLO (IoU < iou_thr)."""
        yb = merge.load_boxes(Path(args.yolo) / video / f"{stem}.json")
        return yb + [s for s in student(stem, c)
                     if all(merge.iou(s["xyxy"], y["xyxy"]) < args.iou_thr for y in yb)]

    variants = [(c, "merged_boxes_dist.csv" if i == 0 else f"merged_boxes_dist_c{c:.2f}.csv",
                 lambda v, s, c=c: student(s, c)) for i, c in enumerate(args.conf)]
    if args.union:
        c0 = args.conf[0]
        variants.append((c0, "merged_boxes_dist_union.csv", lambda v, s: union(v, s, c0)))
        variants.append((None, "merged_boxes_dist_coco_check.csv",
                         lambda v, s: merge.load_boxes(Path(args.yolo) / v / f"{s}.json")))

    for c, name, second in variants:
        rows = []
        for p in paths:
            video, stem = p.parent.name, p.stem
            yb = second(video, stem)
            db = [b for b in merge.load_boxes(Path(args.dino) / video / f"{stem}.json")
                  if b["conf"] >= args.dino_min_conf]
            for k, b in enumerate(merge.match(yb, db, args.iou_thr)):
                x1, y1, x2, y2 = b["xyxy"]
                rows.append({"video": video, "frame": stem, "box_idx": k, "source": b["source"],
                             "conf_yolo": b["conf_yolo"], "conf_dino": b["conf_dino"], "iou": b["iou"],
                             "x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1, "h": y2 - y1,
                             "size": ((x2 - x1) * (y2 - y1)) ** 0.5})
        df = distance.add_distance(pd.DataFrame(rows))
        df.to_csv(out / name, index=False)
        print(f"\n{name} (conf учня ≥ {c}): {len(df)} кандидатів -> {out / name}")
        print(df.groupby(["video", "source"]).size().unstack(fill_value=0).to_string())

    emb = out / "emb"
    emb.mkdir(exist_ok=True)
    for f in Path(args.emb_src).glob("dinov2_train_*.npz"):
        if not (emb / f.name).exists():
            shutil.copy2(f, emb / f.name)
    print(f"\nКеш ембедингів -> {emb}")


if __name__ == "__main__":
    main()
