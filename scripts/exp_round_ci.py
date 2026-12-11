"""95 % інтервали F1 на eval для моделі v1 й учнів кіл: бутстреп за кадрами.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Застереження до порівняння».

Для кожної моделі — її поріг conf (обраний на train_B v2), метрики завдання (IoU 0.3), смуги
0–400 м разом, зони ігнорування eval. Кадри eval перевибираються з поверненням (--reps разів);
на кожній вибірці — F1 кожної моделі й парні різниці F1 (ті самі кадри для обох моделей).
Окремо — для всіх кадрів eval разом і для кожного відео eval.
--twopass: передбачення — два проходи (другий по кадру ×0.5, бокси ≥ 200 px; evaluate.combine_passes;
потрібен <прогін>/eval_preds_x05.csv, його робить scripts/exp_round1_eval.py).

Приклад:
  python scripts/exp_round_ci.py
  python scripts/exp_round_ci.py --models "v1=runs/trunc:0.35" "коло 2=data/exp_track/round2/runs/trunc:0.30"
"""
import argparse
from pathlib import Path

from _common import setup

DEFAULT = ["v1=runs/trunc:0.35", "коло 1=data/exp_track/round1/runs/trunc:0.50",
           "коло 2=data/exp_track/round2/runs/trunc:0.30"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT, help="назва=папка_прогону:conf")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--twopass", action="store_true", help="два проходи (експеримент 9.6 з REPORT)")
    ap.add_argument("--out", default="data/exp_track/round_ci.csv")
    args = ap.parse_args()

    setup("exp_round_ci", keep_awake=False)
    import numpy as np
    import pandas as pd
    from vehdet import evaluate

    pd.set_option("display.width", 250)
    print("Параметри:", vars(args))
    videos = ["eval_E", "eval_F"]
    gt, frm = evaluate.load_gt("data/labels_eval", videos)
    ign = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    keys = set(zip(frm.video, frm.frame))
    inside = lambda d: evaluate.apply_ignore(d[[k in keys for k in zip(d.video, d.frame)]], ign)
    g0 = inside(gt)
    fr = frm.frame.values
    bands = ("0-200", "200-400")

    counts = {}
    for spec in args.models:
        name, rest = spec.split("=", 1)
        run, conf = rest.rsplit(":", 1)
        preds = pd.read_csv(Path(run) / "eval_preds.csv")
        if args.twopass:
            preds = evaluate.combine_passes(preds, pd.read_csv(Path(run) / "eval_preds_x05.csv"),
                                            conf=float(conf), min_size=200)
        g, p = evaluate.match(inside(preds), g0, conf=float(conf), iou=0.3)
        g, p = g[g.band.isin(bands)], p[p.band.isin(bands)]
        c = pd.DataFrame({"n": g.groupby("frame").size(), "k": g.groupby("frame").hit.sum(),
                          "npd": p.groupby("frame").size(), "tp": p.groupby("frame").tp.sum()})
        counts[name] = c.reindex(fr).fillna(0).values   # кадри × (n, k, npd, tp)

    def f1(c):
        n, k, npd, tp = c.sum(0)
        r, pr = k / n, (tp / npd if npd else 0.0)
        return 2 * r * pr / (r + pr) if r + pr else 0.0

    q = lambda v: np.percentile(v, [2.5, 97.5])
    names = list(counts)
    vid = frm.video.values
    rows = []
    for part in ["усі"] + videos:       # усі кадри eval разом і кожне відео окремо
        sel = np.ones(len(fr), bool) if part == "усі" else vid == part
        cs = {m: c[sel] for m, c in counts.items()}
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, sel.sum(), sel.sum()) for _ in range(args.reps)]
        boot = {m: np.array([f1(c[i]) for i in idx]) for m, c in cs.items()}
        base = {"відео": part, "кадрів": int(sel.sum()), "авто 0–400": int(cs[names[0]][:, 0].sum())}
        for m in names:
            lo, hi = q(boot[m])
            rows.append({**base, "що": f"F1 {m}", "значення": round(f1(cs[m]), 3),
                         "95 % інтервал": f"[{lo:.3f}, {hi:.3f}]"})
        for a in names[1:]:
            for b in names[:1] + [n for n in names[1:] if names.index(n) < names.index(a)]:
                d = boot[a] - boot[b]
                lo, hi = q(d)
                rows.append({**base, "що": f"F1 {a} − {b}", "значення": round(f1(cs[a]) - f1(cs[b]), 3),
                             "95 % інтервал": f"[{lo:.3f}, {hi:.3f}]",
                             "частка повторів > 0": round(float((d > 0).mean()), 3)})
    res = pd.DataFrame(rows)
    print("\nEval, бутстреп за кадрами (усі разом і по відео; 0–400 м):")
    print(res.to_string(index=False))
    res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
