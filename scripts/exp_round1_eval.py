"""Вчитель → учень: учні кіл проти моделі v1 на train_B (GT v2) і на eval.

Для кожної моделі:
  1. передбачення на повних кадрах тайлами 640 (як scripts/evaluate.py), conf ≥ 0.05; кеш у csv
  2. «скільки авто бачить»: авто GT v2 на train_B, що мають передбачення з IoU ≥ 0.5 при conf ≥ 0.05
     (для порівняння: YOLO11x з COCO + SAHI — 239 з 407, YOLO + DINO разом — 391)
  3. поріг conf — максимум F1 на train_B v2 у 0–400 м (той самий критерій, що для моделі v1);
     метрики завдання (IoU 0.3) на train_B v2 і на eval при цьому порозі, mAP@0.5
Здана модель додатково — з її зафіксованим порогом 0.35.
  4. по відео (train_B, eval_E, eval_F): 0–400 м разом, > 400 м, mAP — для одного проходу і,
     на eval, для двох проходів (експеримент 9.6 з REPORT: другий прохід по кадру ×0.5, з нього лише
     бокси ≥ 200 px, evaluate.combine_passes; параметри зафіксовано до eval). mAP для двох проходів
     не рахується: комбінація будується після порогу conf.

Приклад:
  python scripts/exp_round1_eval.py
"""
import argparse
from pathlib import Path

from _common import setup

CONFS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", nargs="+", default=["data/exp_track/round1/runs/trunc", "data/exp_track/round2/runs/trunc",
                                                       "data/exp_track/round3/runs/trunc"],
                    help="прогони учнів по колах (папки з weights/best.pt)")
    ap.add_argument("--submitted", default="runs/trunc")
    ap.add_argument("--val-gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--val-ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--no-twopass", action="store_true", help="без другого проходу ×0.5 на eval")
    ap.add_argument("--out", default="data/exp_track/round3/eval_rounds.csv")
    args = ap.parse_args()

    setup("exp_round1_eval", keep_awake=True)
    import numpy as np
    import pandas as pd
    from vehdet import evaluate, track

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("Параметри:", vars(args))
    splits = {
        "train_B v2": dict(videos=["train_B"], frames=Path("data/frames"), gt=args.val_gt,
                           ignore=evaluate.load_ignore(args.val_ignore), csv="val_preds.csv"),
        "eval": dict(videos=["eval_E", "eval_F"], frames=Path("data/frames_eval"), gt="data/labels_eval",
                     ignore=evaluate.load_ignore("data/review/eval/ignore_eval.json"), csv="eval_preds.csv"),
    }
    for s in splits.values():
        s["gt_df"], s["frm"] = evaluate.load_gt(s["gt"], s["videos"])
        s["paths"] = [s["frames"] / f.video / f"{f.frame}.jpg" for f in s["frm"].itertuples()]

    models = {"v1": Path(args.submitted),
              **{f"учень, коло {i}": Path(p) for i, p in enumerate(args.students, 1)}}
    rows, per_video = [], []

    def video_rows(name, c, sname, s, p, passes="один"):
        """По відео: 0–400 м разом (recall / precision / F1), > 400 м (знайдено), mAP@0.5 0–400."""
        for v in s["videos"] + ["усі"]:
            sel = (lambda d: d) if v == "усі" else (lambda d: d[d.video == v])
            pv, gv, fv = sel(p), sel(s["gt_df"]), sel(s["frm"])
            m = evaluate.metrics(pv, gv, fv, conf=c, ignore=s["ignore"])
            m = m[m.video == "усі"].set_index("band")
            near = m.loc[m.index.isin(["0-200", "200-400"])]
            n, k, npd, tp = near["gt"].sum(), near["found"].sum(), near["preds"].sum(), near["tp"].sum()
            r, pr = k / n if n else np.nan, tp / npd if npd else np.nan
            far = m.loc[">400"] if ">400" in m.index else None
            per_video.append({"модель": name, "прохід": passes, "conf": c, "дані": sname, "відео": v,
                              "кадрів": len(fv),
                              "авто 0–400": int(n), "recall": round(r, 3), "precision": round(pr, 3),
                              "F1": round(2 * r * pr / (r + pr), 3) if r + pr else 0.0,
                              "> 400: знайдено / авто": f"{int(far['found'])} / {int(far['gt'])}" if far is not None else "—",
                              "mAP50 0–400": round(evaluate.ap50(pv, gv, fv, ignore=s["ignore"])["разом"], 3)
                              if passes == "один" else None})

    for name, run in models.items():
        preds = {}
        for sname, s in splits.items():
            csv = run / s["csv"]
            if csv.exists():
                print(f"{name}, {sname}: передбачення з {csv}")
                preds[sname] = pd.read_csv(csv)
            else:
                preds[sname] = evaluate.predict_frames(run / "weights" / "best.pt", s["paths"])
                preds[sname].to_csv(csv, index=False)
        if not args.no_twopass:
            csv = run / "eval_preds_x05.csv"
            if csv.exists():
                coarse = pd.read_csv(csv)
            else:
                coarse = evaluate.predict_frames(run / "weights" / "best.pt", splits["eval"]["paths"], scale=0.5)
                coarse.to_csv(csv, index=False)

        v = splits["train_B v2"]
        lab = track.label_boxes(preds["train_B v2"], v["gt_df"], ignore=v["ignore"])
        seen = lab.loc[lab.gt_status == "car", "gt_idx"].nunique()
        # pooled_sweep не знає зон ігнорування — прибираємо бокси в зонах заздалегідь
        sw = evaluate.pooled_sweep(evaluate.apply_ignore(preds["train_B v2"], v["ignore"]),
                                   evaluate.apply_ignore(v["gt_df"], v["ignore"]), v["frm"], confs=CONFS)
        print(f"\n== {name}: поріг на train_B v2 (0–400 м разом)")
        print(sw.round(3).to_string(index=False))
        best = float(sw.loc[sw.f1.idxmax(), "conf"])
        thr = [best] + ([0.35] if name == "v1" and best != 0.35 else [])
        for c in thr:
            for sname, s in splits.items():
                m = evaluate.metrics(preds[sname], s["gt_df"], s["frm"], conf=c, ignore=s["ignore"])
                ap50 = evaluate.ap50(preds[sname], s["gt_df"], s["frm"], ignore=s["ignore"])
                video_rows(name, c, sname, s, preds[sname])
                if sname == "eval" and not args.no_twopass:
                    video_rows(name, c, sname, s, evaluate.combine_passes(preds[sname], coarse, conf=c, min_size=200),
                               passes="два")
                for r in m[m.video == "усі"].itertuples():
                    rows.append({"модель": name, "conf": c, "дані": sname, "смуга": r.band,
                                 "авто": r.gt, "знайдено": r.found, "det_rate": round(r.det_rate, 3),
                                 "precision": round(r.precision, 3), "FP": r.fp,
                                 "mAP50 0–400": round(ap50["разом"], 3),
                                 "бачить з 407 (B v2, IoU 0.5, conf ≥ 0.05)": seen})
    res = pd.DataFrame(rows)
    print("\n== Підсумок (метрики завдання, IoU 0.3)")
    print(res.to_string(index=False))
    res.to_csv(args.out, index=False)
    pv = pd.DataFrame(per_video)
    print("\n== По відео (метрики завдання, IoU 0.3; 0–400 м разом)")
    print(pv.to_string(index=False))
    pv.to_csv(Path(args.out).with_name(Path(args.out).stem + "_by_video.csv"), index=False)
    print("Збережено в", args.out)


if __name__ == "__main__":
    main()
