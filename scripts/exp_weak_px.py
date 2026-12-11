"""Мінімальний допуск у пікселях для зіставлення дрібних боксів (налаштування кола 2).

Документ: docs/experiments/track_assisted_labeling.uk.md, «Чому треки на A короткі».

Поріг для слабкого бокса — max(0.5 розміру, P px) (weak_px), окремо — мінімум P px для всіх
порогів (gate_px). Решта — як у колі 2: спосіб 3 (схожість ≥ 0.2), правило 1 (≥ 3 бокси,
середній car_score ≥ 0.7).
  train_B проти GT v2: car_score з перехресної перевірки (boxes_scored_train_B.csv)
  A, D проти GT v1 (довідково): ваги кола 2 (data/exp_track/round2/car_score.json)

Приклад:
  python scripts/exp_weak_px.py
"""
import argparse
import json
from pathlib import Path

from _common import setup

VARIANTS = [(0, 0), (5, 0), (10, 0), (15, 0), (20, 0), (10, 10), (20, 20)]   # (weak_px, gate_px)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored-b", default="data/exp_track/methods/boxes_scored_train_B.csv")
    ap.add_argument("--boxes", default="data/pseudo/merged_boxes_dist.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--emb-dir", default="data/exp_track/methods")
    ap.add_argument("--weights", default="data/exp_track/round2/car_score.json")
    ap.add_argument("--gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--videos", nargs="+", default=["train_A", "train_D"])
    ap.add_argument("--T", type=float, default=0.35)
    ap.add_argument("--out", default="data/exp_track/round2/weak_px.csv")
    args = ap.parse_args()

    setup("exp_weak_px", keep_awake=True)
    import numpy as np
    import pandas as pd
    from vehdet import evaluate, track

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    keep = ["боксів", "TP", "стрибки (FP)", "precision", "recall", "P 0–400", "R 0–400"]

    # --- train_B проти GT v2
    gt, _ = evaluate.load_gt(args.gt, ["train_B"])
    ign = evaluate.load_ignore(args.ignore)
    sb = pd.read_csv(args.scored_b).drop(columns=["gt_status"])
    motion = track.video_motion(sb, args.frames)
    X = track.dinov2_embeddings(sb, args.frames, Path(args.emb_dir) / "dinov2_train_B.npz")
    sb = sb.assign(weak=(sb.source == "dino_only") & (sb.car_score < args.T))
    rows = []
    for wp, gp in VARIANTS:
        px = dict(weak_px=wp, gate_px=gp)
        b = track.anchor_seeded(sb, motion, X, seed_kw=dict(min_sim=0.2, **px), link_kw=px)
        anchored = b.groupby("track").anchor.transform("any")
        n = b.groupby("track").frame.transform("size")
        lab = (anchored | ((n >= 3) & (track.track_car_score(b) >= 0.7))).values
        r = track.report(b.assign(anchor=lab), "", gt, ign, args.T)
        grey = b[~lab]
        st = track.label_boxes(grey, gt, ignore=ign).gt_status.reindex(grey.index)
        g = grey.assign(car=(st == "car").values).groupby("track").agg(n=("frame", "size"), car=("car", "sum"))
        rows.append({"слабкі ≥ px": wp, "усі ≥ px": gp, **{k: r[k] for k in keep},
                     "авто GT у сірій зоні": int(g.car.sum()),
                     "сірих треків з авто, 1–2 бокси": int(((g.car > 0) & (g.n <= 2)).sum())})
    rb = pd.DataFrame(rows)
    print("\n== train_B проти GT v2 (коло 2)")
    print(rb.to_string(index=False))

    # --- A, D проти GT v1 (довідково)
    w = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    boxes = pd.read_csv(args.boxes)
    rows = []
    for v in args.videos:
        g1, _ = evaluate.load_gt("data/labels", [v])
        for wp, gp in VARIANTS:
            b = track.teacher_tracks(boxes[boxes.video == v], args.frames, Path(args.emb_dir) / f"dinov2_{v}.npz",
                                     w, T=args.T, normalize=True, fallback=w["fallback"], promote=(3, 0.7),
                                     weak_px=wp, gate_px=gp)
            cars = b[b.role == "car"]
            lab = track.label_boxes(cars, g1)
            grey = b[b.role == "grey"]
            n = grey.groupby("track").frame.size()
            rows.append({"відео": v, "слабкі ≥ px": wp, "усі ≥ px": gp, "міток": len(cars),
                         "precision (v1)": round(float((lab.gt_status == "car").mean()), 3),
                         "recall (v1)": round(lab.loc[lab.gt_status == "car", "gt_idx"].nunique() / len(g1), 3),
                         "сірих треків": len(n), "з них з 1–2 боксів": int((n <= 2).sum())})
    ra = pd.DataFrame(rows)
    print("\n== A, D проти GT v1 (довідково)")
    print(ra.to_string(index=False))
    pd.concat([rb.assign(відео="train_B"), ra]).to_csv(args.out, index=False)
    print("Збережено в", args.out)


if __name__ == "__main__":
    main()
