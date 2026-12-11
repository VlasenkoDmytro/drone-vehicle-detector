"""Експеримент «трекінг для розмітки»: порівняння способів утворення треків на train_B проти GT v2.

Способи (docs/experiments/track_assisted_labeling.uk.md, «Як утворювати треки»):
  1  link()            — усі кандидати, рух камери + угорський алгоритм за відстанню центрів
  1+ link() + слабкі   — бокси dino_only з низькою оцінкою «авто» приєднуються лише впритул
  2  треклети + зшивка — link() без пропусків (max_gap 0) і зі слабкими, потім зшивка через пропуски
  3  від якоря         — трек ведеться від якоря вперед і назад, решта боксів — link()

Оцінка «авто» (car_score) для боксів dino_only: логістична регресія на conf DINO, log розміру
й схожості кропа на якорі з інших кадрів (ембединги DINOv2). Ваги — на train_B, перехресна
перевірка за кадрами (GroupKFold), тож кожен кадр оцінюється моделлю, що його не бачила.

Метрики (рівень «трек з якорем»): precision / recall проти GT v2 (зони ігнорування — як в eval),
окремо 0–400 м; «стрибки» — бокси треків з якорем, що не збігаються з жодним авто GT v2;
рішення людини — треки з якорем + треки без якоря.

Приклад:
  python scripts/exp_track_methods.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", default="data/pseudo/merged_boxes_dist.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--video", default="train_B")
    ap.add_argument("--gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--anchor", type=float, default=0.4)
    ap.add_argument("--out", default="data/exp_track/methods")
    args = ap.parse_args()

    setup("exp_track_methods", keep_awake=False)
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from vehdet import evaluate, track

    print("Параметри:", vars(args))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    boxes = pd.read_csv(args.boxes)
    boxes = boxes[boxes.video == args.video].reset_index(drop=True)
    boxes["anchor"] = (boxes.source == "both") & (boxes.conf_dino >= args.anchor)
    gt, _ = evaluate.load_gt(args.gt, [args.video])
    ign = evaluate.load_ignore(args.ignore)
    motion = track.video_motion(boxes, args.frames)

    # --- оцінка «авто» для dino_only
    X = track.dinov2_embeddings(boxes, args.frames, out / f"dinov2_{args.video}.npz")
    boxes["emb_row"] = np.arange(len(boxes))
    boxes["carness"] = track.carness(X, boxes.anchor.values, boxes.frame.values)
    lab = track.label_boxes(boxes, gt, ignore=ign)
    boxes["gt_status"] = lab.gt_status.reindex(boxes.index).fillna("no_gt")
    feats = pd.DataFrame({"conf": boxes.conf_dino.fillna(0), "logsize": np.log(boxes.size_px),
                          "carness": boxes.carness})
    d = (boxes.source == "dino_only").values
    boxes["car_score"] = np.nan
    train = d & boxes.gt_status.isin(["car", "fp"]).values
    folds = GroupKFold(8)
    idx_d = np.where(d)[0]
    for tr, te in folds.split(idx_d, groups=boxes.frame.values[idx_d]):
        fit = idx_d[tr][train[idx_d[tr]]]
        m = LogisticRegression(max_iter=1000).fit(feats.values[fit], boxes.gt_status.values[fit] == "car")
        boxes.loc[idx_d[te], "car_score"] = m.predict_proba(feats.values[idx_d[te]])[:, 1]
    ev = boxes[train]
    print(f"\nОцінка «авто» для dino_only ({len(ev)} боксів, авто {(ev.gt_status == 'car').sum()}): "
          f"AUC conf DINO {roc_auc_score(ev.gt_status == 'car', ev.conf_dino.fillna(0)):.3f}, "
          f"схожість на якорі {roc_auc_score(ev.gt_status == 'car', ev.carness):.3f}, "
          f"car_score {roc_auc_score(ev.gt_status == 'car', ev.car_score):.3f}")
    full = LogisticRegression(max_iter=1000).fit(feats.values[train], boxes.gt_status.values[train] == "car")
    print("Ваги (на всьому B):", dict(zip(feats.columns, full.coef_[0].round(3))),
          "зсув", round(float(full.intercept_[0]), 3))

    gtb = evaluate.add_band(gt)
    near_gt = set(gtb.index[gtb.band != ">400"])
    car_ids = set(boxes.index[boxes.gt_status == "car"])

    def score(b, name, T):
        return track.report(b, name, gt, ign, T)

    rows = []
    base = boxes.drop(columns=["gt_status"])
    b1, _ = track.link(base, None, motion=motion)
    for T in (0.2, 0.35, 0.5):
        rows.append(score(b1, "1: link()", T))
        w = base.assign(weak=(base.source == "dino_only") & (base.car_score < T))
        b, _ = track.link(w, None, motion=motion)
        rows.append(score(b, "1+: link(), слабкі впритул", T))
        tl, _ = track.link(w, None, motion=motion, max_gap=0)
        for ms in (None, 0.2):
            b = track.stitch(tl, motion, X, max_gap=2, min_sim=ms)
            rows.append(score(b, f"2: треклети + зшивка, схожість ≥ {ms}", T))
        for ms in (None, 0.2):
            b = track.anchor_seeded(w, motion, X, seed_kw=dict(min_sim=ms))
            rows.append(score(b, f"3: від якоря, слабкі впритул, схожість ≥ {ms}", T))
        b = track.anchor_seeded(w, motion, X, seed_kw=dict(min_sim=0.2, weak_shift=0.0),
                                link_kw=dict(weak_shift=0.0))
        rows.append(score(b, "3: від якоря, слабкі не приєднуються, схожість ≥ 0.2", T))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    print(f"\nАвто серед кандидатів (GT v2, IoU ≥ 0.5): {len(car_ids)}")
    print(f"Трек з якорем проти GT v2 ({len(gt)} авто, 0–400 м: {len(near_gt)}; IoU ≥ 0.5). "
          f"T — поріг car_score для слабких боксів dino_only:")
    print(res.to_string(index=False))
    res.to_csv(out / f"methods_{args.video}.csv", index=False)
    boxes.to_csv(out / f"boxes_scored_{args.video}.csv", index=False)


if __name__ == "__main__":
    main()
