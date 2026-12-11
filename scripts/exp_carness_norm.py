"""Шкала carness і кількість якорів: варіанти нормування на train_B проти GT v2.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Шкала carness залежить від кількості якорів».

Варіанти carness бокса (якорі — лише з інших кадрів):
  top5           середнє 5 найбільших косинусних схожостей з якорями (як зараз)
  top5 - мед.    те саме мінус медіана top5 самих якорів
  центроїд       косинус із середнім ембедингом якорів
  центроїд - мед. те саме мінус медіана для якорів
Для кожного: ваги car_score (conf DINO, log розміру, carness) — на B з усіма якорями; потім
випадкові підмножини n якорів (повтори) -> AUC carness, AUC car_score, частка car_score ≥ 0.35.
Стабільна частка при різних n = стабільна шкала. Бокси — dino_only зі статусом авто / не авто.

Приклад:
  python scripts/exp_carness_norm.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scored-b", default="data/exp_track/methods/boxes_scored_train_B.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--emb", default="data/exp_track/methods/dinov2_train_B.npz")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--T", type=float, default=0.35)
    ap.add_argument("--out", default="data/exp_track/round1/carness_norm_train_B.csv")
    args = ap.parse_args()

    setup("exp_carness_norm", keep_awake=False)
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from vehdet import track

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    b = pd.read_csv(args.scored_b)
    X = track.dinov2_embeddings(b, args.frames, args.emb)
    frames = b.frame.values
    d = ((b.source == "dino_only") & b.gt_status.isin(["car", "fp"])).values
    y = (b.gt_status == "car").values[d]
    base = np.c_[b.conf_dino.fillna(0).values, np.log(b.size_px.values)][d]

    def centroid(a):
        out = np.zeros(len(X))
        for f in np.unique(frames):
            m = a & (frames != f)
            if m.any():
                c = X[m].mean(0)
                out[frames == f] = X[frames == f] @ (c / max(np.linalg.norm(c), 1e-9))
        return out

    def variants(a):
        top = track.carness(X, a, frames)
        cen = centroid(a)
        return {"top5": top, "top5 - мед.": top - np.median(top[a]),
                "центроїд": cen, "центроїд - мед.": cen - np.median(cen[a])}

    anc = np.where(b.anchor.values)[0]
    full = variants(b.anchor.values)
    models = {k: LogisticRegression(max_iter=1000).fit(np.c_[base, v[d]], y) for k, v in full.items()}
    fallback = LogisticRegression(max_iter=1000).fit(base, y)
    p_fb = fallback.predict_proba(base)[:, 1]
    print(f"Запасна модель (conf + розмір): AUC {roc_auc_score(y, p_fb):.3f}, "
          f"частка car_score ≥ {args.T}: {(p_fb >= args.T).mean():.3f}")

    rng = np.random.default_rng(0)
    rows = []
    for n in (3, 5, 10, 20, 30, 40, 50, len(anc)):
        for _ in range(args.reps if n < len(anc) else 1):
            a = np.zeros(len(b), bool)
            a[rng.choice(anc, n, replace=False)] = True
            for k, v in variants(a).items():
                p = models[k].predict_proba(np.c_[base, v[d]])[:, 1]
                rows.append({"варіант": k, "якорів": n, "AUC carness": roc_auc_score(y, v[d]),
                             "AUC car_score": roc_auc_score(y, p), f"частка ≥ {args.T}": (p >= args.T).mean(),
                             "carness авто": v[d][y].mean(), "carness не авто": v[d][~y].mean()})
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    agg = res.groupby(["варіант", "якорів"]).agg(["mean", "std"]).round(3)
    print(agg.to_string())
    print("Збережено в", args.out)


if __name__ == "__main__":
    main()
