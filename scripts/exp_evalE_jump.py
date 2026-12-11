"""Перевірка стрибка учня кола 3 на eval_E (F1 0.08 -> 0.37 в один прохід).

Документ: docs/experiments/track_assisted_labeling.uk.md, «Перевірка стрибка на eval_E».

  1. кожне авто GT eval_E: розмір (довша сторона, px), чи знайдено кожною моделлю при її conf,
     найбільший conf серед передбачень з IoU ≥ 0.3
  2. recall / precision на eval_E при однаковому conf для всіх моделей
  3. хибні спрацювання на eval_E: кількість і розміри
  4. мітки навчання кіл 2 і 3 (A, C, D): розміри міток і сірих зон

Приклад:
  python scripts/exp_evalE_jump.py
"""
import argparse
import json
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[
        "v1=runs/trunc:0.35", "коло 2=data/exp_track/round2/runs/trunc:0.30",
        "коло 3=data/exp_track/round3/runs/trunc:0.45"], help="назва=папка_прогону:conf")
    ap.add_argument("--rounds", nargs="+", default=["data/exp_track/round2", "data/exp_track/round3"])
    ap.add_argument("--out", default="data/exp_track/round3/evalE_jump.csv")
    args = ap.parse_args()

    setup("exp_evalE_jump", keep_awake=False)
    import numpy as np
    import pandas as pd
    from PIL import Image
    from vehdet import evaluate

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    gt, frm = evaluate.load_gt("data/labels_eval", ["eval_E"])
    ign = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    gt["size"] = np.maximum(gt.x2 - gt.x1, gt.y2 - gt.y1)
    print(f"eval_E: {len(frm)} кадрів, {len(gt)} авто GT; розмір px: "
          f"{gt['size'].describe()[['min', '25%', '50%', '75%', 'max']].round(0).to_dict()}")
    cols = ["x1", "y1", "x2", "y2"]

    models = {}
    for m in args.models:
        name, rest = m.split("=", 1)
        run, c = rest.rsplit(":", 1)
        p = pd.read_csv(Path(run) / "eval_preds.csv")
        p = evaluate.apply_ignore(p[p.video == "eval_E"], ign)
        models[name] = (p, float(c))

    # --- 1. кожне авто GT
    g = gt.reset_index(drop=True).copy()
    for name, (p, c) in models.items():
        gh, _ = evaluate.match(p, gt, conf=c)
        g[f"знайдено: {name}"] = gh.hit.values
        best = []
        for r in g.itertuples():
            q = p[p.frame == r.frame]
            if q.empty:
                best.append(0.0)
                continue
            M = evaluate.iou_matrix(np.array([[r.x1, r.y1, r.x2, r.y2]]), q[cols].values)[0]
            best.append(float(q.conf.values[M >= 0.3].max()) if (M >= 0.3).any() else 0.0)
        g[f"max conf: {name}"] = np.round(best, 2)
    print("\n== Авто GT eval_E (розмір px, знайдено при своєму conf, max conf серед боксів з IoU ≥ 0.3)")
    show = ["frame", "size"] + [c for c in g.columns if c.startswith(("знайдено", "max conf"))]
    print(g.sort_values("size")[show].round(1).to_string(index=False))
    g.to_csv(args.out, index=False)

    # --- 2. однаковий conf
    rows = []
    for c in (0.1, 0.25, 0.35, 0.45):
        for name, (p, _) in models.items():
            gh, ph = evaluate.match(p, gt, conf=c)
            tp, n = int(ph.tp.sum()), len(ph)
            rows.append({"conf": c, "модель": name, "recall": round(gh.hit.mean(), 3),
                         "precision": round(tp / n, 3) if n else np.nan, "FP": n - tp})
    print("\n== eval_E при однаковому conf")
    print(pd.DataFrame(rows).pivot(index="conf", columns="модель",
                                   values=["recall", "precision", "FP"]).to_string())

    # --- 3. хибні спрацювання
    print("\n== Хибні спрацювання на eval_E при своєму conf: кількість і розмір px")
    for name, (p, c) in models.items():
        _, ph = evaluate.match(p, gt, conf=c)
        fp = ph[~ph.tp]
        s = np.maximum(fp.x2 - fp.x1, fp.y2 - fp.y1)
        print(f"{name}: TP {int(ph.tp.sum())}, FP {len(fp)}; розмір FP квартилі "
              f"{np.percentile(s, [25, 50, 75]).round(0).tolist() if len(fp) else '—'}")

    # --- 4. мітки навчання
    print("\n== Мітки навчання (A, C, D): розмір довшої сторони, px")
    bins = [0, 20, 40, 80, 160, 320, 10000]
    rows = []
    for rd in args.rounds:
        rd = Path(rd)
        ign_r = json.loads((rd / "ignore.json").read_text(encoding="utf-8"))
        for video in ["train_A", "train_C", "train_D"]:
            lab = []
            for t in (rd / "labels" / video).glob("*.txt"):
                W, H = Image.open(Path("data/frames") / video / f"{t.stem}.jpg").size
                for line in t.read_text().split("\n"):
                    if line.strip():
                        _, _, _, w, h = map(float, line.split())
                        lab.append(max(w * W, h * H))
            grey = [max(b[2] - b[0], b[3] - b[1]) for f, z in ign_r.items()
                    if f.startswith(video) for b in z]
            for kind, s in (("мітки", lab), ("сірі", grey)):
                h = np.histogram(s, bins)[0]
                rows.append({"коло": rd.name, "відео": video, "що": kind, "усього": len(s),
                             **{f"{a}–{b}": int(x) for a, b, x in zip(bins[:-1], bins[1:], h)}})
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nЗбережено в {args.out}")


if __name__ == "__main__":
    main()
