"""Перевірка якорів за carness на train_B проти GT v2.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Перевірка якорів за carness».

Якір з carness нижче квантиля q carness якорів відео перестає бути якорем (лишається кандидатом).
Варіанти carness якоря:
  звичайна        — проти якорів інших кадрів
  без свого треку — проти якорів інших кадрів, крім якорів того самого треку (спосіб 3, перший прохід)
Після перевірки треки будуються заново (спосіб 3: схожість ≥ 0.2, слабкі впритул);
car_score — з перехресної перевірки (boxes_scored_train_B.csv), як у порівнянні способів.

Приклад:
  python scripts/exp_anchor_vet.py
"""
import argparse

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored-b", default="data/exp_track/methods/boxes_scored_train_B.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--emb", default="data/exp_track/methods/dinov2_train_B.npz")
    ap.add_argument("--gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--T", type=float, default=0.35)
    ap.add_argument("--out", default="data/exp_track/round1/anchor_vet_train_B.csv")
    args = ap.parse_args()

    setup("exp_anchor_vet", keep_awake=False)
    import numpy as np
    import pandas as pd
    from vehdet import evaluate, track

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    gt, _ = evaluate.load_gt(args.gt, ["train_B"])
    ign = evaluate.load_ignore(args.ignore)
    sb = pd.read_csv(args.scored_b).drop(columns=["gt_status"])
    motion = track.video_motion(sb, args.frames)
    X = track.dinov2_embeddings(sb, args.frames, args.emb)
    frames = sb.frame.values
    weak = (sb.source == "dino_only") & (sb.car_score < args.T)

    def build(anchor):
        b = sb.assign(anchor=anchor, weak=weak)
        return track.anchor_seeded(b, motion, X, seed_kw=dict(min_sim=0.2))

    anchor0 = sb.anchor.values.astype(bool)
    b0 = build(anchor0)
    status = track.label_boxes(sb, gt, ignore=ign).gt_status.reindex(sb.index).fillna("?").values
    ai = np.where(anchor0)[0]

    # carness якорів: звичайна і без якорів свого треку
    plain = track.carness(X, anchor0, frames)[ai]
    tr = b0.track.values
    own = np.zeros(len(ai))
    for j, i in enumerate(ai):
        m = anchor0 & (frames != frames[i]) & (tr != tr[i])
        s = np.sort(X[m] @ X[i])
        own[j] = s[-5:].mean() if len(s) else 0.0
    print(f"Якорів {len(ai)}: авто {(status[ai] == 'car').sum()}, не авто {(status[ai] == 'fp').sum()}")
    for name, c in (("звичайна", plain), ("без свого треку", own)):
        print(f"  carness якорів, {name}: авто медіана {np.median(c[status[ai] == 'car']):.2f}, "
              f"не авто {np.round(np.sort(c[status[ai] == 'fp']), 2).tolist()}")

    keep = ["треків з якорем", "боксів", "TP", "стрибки (FP)", "precision", "recall", "P 0–400", "R 0–400"]
    rows = [{"варіант": "без перевірки", "q": 0, "поріг": None, "відкинуто якорів": 0, "з них авто": 0,
             "з них не авто": 0, **{k: v for k, v in track.report(b0, "", gt, ign, args.T).items() if k in keep}}]
    for name, c in (("звичайна", plain), ("без свого треку", own)):
        for q in (0.05, 0.1, 0.15, 0.2):
            thr = float(np.quantile(c, q))
            drop = ai[c < thr]
            a = anchor0.copy()
            a[drop] = False
            b = build(a)
            rows.append({"варіант": name, "q": q, "поріг": round(thr, 3), "відкинуто якорів": len(drop),
                         "з них авто": int((status[drop] == "car").sum()),
                         "з них не авто": int((status[drop] == "fp").sum()),
                         **{k: v for k, v in track.report(b, "", gt, ign, args.T).items() if k in keep}})
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    res.to_csv(args.out, index=False)
    print("Збережено в", args.out)


if __name__ == "__main__":
    main()
