"""Вчитель → учень, коло 1: два правила, що мають додати мітки там, де мало якорів (A, D).

Документ: docs/experiments/track_assisted_labeling.uk.md, «Розмітка кола 1 — результат».

  1. довгий трек = якірний: трек без якоря з ≥ k боксів і середнім car_score ≥ c
     (бокси both / yolo_only рахуються як 1) приймається як трек з якорем
  2. поріг якоря: conf DINO у боксів both ≥ a (перебір a); квантиль q, що на B дає a = 0.4,
     і які пороги він дав би на A, C, D

На train_B проти GT v2 (зони ігнорування як в eval); car_score — з перехресної перевірки за
кадрами (boxes_scored_train_B.csv), тож оцінка не підглядає у власні ваги. Для A, C, D правило 1
застосовується до розмітки вчителя (teacher_boxes.csv) і порівнюється з GT v1 — лише для довідки.

Приклад:
  python scripts/exp_round1_rules.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored-b", default="data/exp_track/methods/boxes_scored_train_B.csv")
    ap.add_argument("--teacher", default="data/exp_track/round1/teacher_boxes.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--emb", default="data/exp_track/methods/dinov2_train_B.npz")
    ap.add_argument("--gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--T", type=float, default=0.35)
    ap.add_argument("--out", default="data/exp_track/round1")
    args = ap.parse_args()

    setup("exp_round1_rules", keep_awake=False)
    import numpy as np
    import pandas as pd
    from vehdet import evaluate, track

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    out = Path(args.out)
    gt, _ = evaluate.load_gt(args.gt, ["train_B"])
    ign = evaluate.load_ignore(args.ignore)
    sb = pd.read_csv(args.scored_b).drop(columns=["gt_status"])
    motion = track.video_motion(sb, args.frames)
    X = track.dinov2_embeddings(sb, args.frames, args.emb)

    def tracks(anchor_conf):
        b = sb.assign(anchor=(sb.source == "both") & (sb.conf_dino >= anchor_conf),
                      weak=(sb.source == "dino_only") & (sb.car_score < args.T))
        b["carness"] = track.carness(X, b.anchor.values, b.frame.values)
        return track.anchor_seeded(b, motion, X, seed_kw=dict(min_sim=0.2))

    def track_table(b):
        s = np.where(b.source == "dino_only", b.car_score, 1.0)
        return b.assign(s=s).groupby("track").agg(n=("frame", "size"), anchor=("anchor", "any"),
                                                   score=("s", "mean"))

    keep = ["T", "треків з якорем", "боксів", "TP", "стрибки (FP)", "precision", "recall", "P 0–400", "R 0–400"]

    # --- правило 1
    base = tracks(0.4)
    tt = track_table(base)
    rows = [{"k": "—", "c": "—", "додано треків": 0, "додано боксів": 0, "з них авто": 0, "з них не авто": 0,
             **{k: v for k, v in track.report(base, "", gt, ign, args.T).items() if k in keep}}]
    for k in (2, 3, 4, 5, 6, 8, 10):
        for c in (0.5, 0.6, 0.7, 0.8):
            prom = set(tt.index[~tt.anchor & (tt.n >= k) & (tt.score >= c)])
            if not prom:
                continue
            add = base[base.track.isin(prom)]
            lab = track.label_boxes(add, gt, ignore=ign)
            b = base.assign(anchor=base.anchor | base.track.isin(prom))
            rows.append({"k": k, "c": c, "додано треків": len(prom), "додано боксів": len(add),
                         "з них авто": int((lab.gt_status == "car").sum()),
                         "з них не авто": int((lab.gt_status == "fp").sum()),
                         **{kk: v for kk, v in track.report(b, "", gt, ign, args.T).items() if kk in keep}})
    r1 = pd.DataFrame(rows)
    print("\n== Правило 1 на train_B проти GT v2: трек без якоря з ≥ k боксів і середнім car_score ≥ c")
    print(r1.drop(columns="T").to_string(index=False))
    r1.to_csv(out / "rule_long_track_train_B.csv", index=False)

    # --- правило 2
    both = sb[sb.source == "both"]
    lab_both = track.label_boxes(both, gt, ignore=ign).reindex(both.index)
    rows = []
    for a in (0.25, 0.3, 0.35, 0.4, 0.45):
        m = both.conf_dino >= a
        st = lab_both.gt_status[m]
        b = tracks(a)
        rows.append({"поріг якоря": a, "квантиль на B": round(float((both.conf_dino < a).mean()), 2),
                     "якорів": int(m.sum()), "якорів не авто": int((st == "fp").sum()),
                     "precision якорів": round(float((st == "car").sum() / max((st != "ignore").sum(), 1)), 3),
                     **{k: v for k, v in track.report(b, "", gt, ign, args.T).items() if k in keep[1:]}})
    r2 = pd.DataFrame(rows)
    print("\n== Правило 2 на train_B проти GT v2: поріг conf DINO для якоря (бокси both)")
    print(r2.to_string(index=False))
    r2.to_csv(out / "rule_anchor_conf_train_B.csv", index=False)

    q = float((both.conf_dino < 0.4).mean())
    tb = pd.read_csv(args.teacher)
    print(f"\nКвантиль, що на B дає поріг 0.4: q = {q:.2f}. Медіана conf DINO у both: B {both.conf_dino.median():.2f}")
    for v, g in tb[tb.source == "both"].groupby("video"):
        print(f"  {v}: поріг за тим самим квантилем {g.conf_dino.quantile(q):.2f}, медіана {g.conf_dino.median():.2f}, "
              f"боксів both {len(g)}, з них ≥ 0.4: {(g.conf_dino >= 0.4).sum()}, ≥ порогу за квантилем: "
              f"{(g.conf_dino >= g.conf_dino.quantile(q)).sum()}")

    # --- правило 1 на A, C, D (довідково проти GT v1)
    print("\n== Правило 1 на A, C, D проти GT v1 (довідково): скільки міток додається і їхня precision")
    rows = []
    for v, b in tb.groupby("video"):
        g1, _ = evaluate.load_gt("data/labels", [v])
        t = track_table(b)
        for k, c in ((3, 0.6), (4, 0.6), (5, 0.6), (4, 0.7), (6, 0.7)):
            prom = set(t.index[~t.anchor & (t.n >= k) & (t.score >= c)])
            add = b[b.track.isin(prom)]
            lab = track.label_boxes(add, g1)
            cars = b[(b.role == "car") | b.track.isin(prom)]
            hit = track.label_boxes(cars, g1)
            rows.append({"відео": v, "k": k, "c": c, "додано боксів": len(add),
                         "precision доданих (v1)": round(float((lab.gt_status == "car").mean()), 3) if len(add) else None,
                         "міток разом": len(cars),
                         "recall (v1)": round(hit.loc[hit.gt_status == "car", "gt_idx"].nunique() / len(g1), 3)})
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
