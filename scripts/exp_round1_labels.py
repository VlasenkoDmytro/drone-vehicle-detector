"""Вчитель → учень: автоматична розмітка A, C, D способом 3 (без рішень людини), коло 1 або 2.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Вчитель → учень: дорозмітка колами».

  1. car_score для боксів dino_only: ваги логістичної регресії з усього train_B
     (data/exp_track/methods/boxes_scored_train_B.csv, ознаки conf DINO, log розміру, схожість на якорі)
  2. для кожного відео — треки від якорів (спосіб 3: схожість ≥ 0.2, слабкі лише впритул, T = 0.35)
  3. бокси треків з якорем -> мітки авто (YOLO txt); решта кандидатів -> сірі зони (ignore.json).
     Сіра зона, що накриває мітку авто (≥ 30 % меншого з двох боксів), відкидається.
  Коло 2 (--round2): carness мінус медіана carness якорів відео; car_score без carness, якщо
     якорів з інших кадрів < 30; трек без якоря з ≥ 3 боксів і середнім car_score ≥ 0.7 -> мітки авто.
     Ваги car_score і запасної моделі (conf DINO, log розміру) — з усього train_B.
  Коло 3 (--round2 --motion): якщо камера майже нерухома (медіанний зсув < 5 px за 1 с), кандидат
     з ≥ 10 % рухомих пікселів у боксі (різниця трьох кадрів відео, Δ = 1/6 с) — теж якір.
  4. train_B — val: мітки GT v2 і зони ігнорування v2 (лише для вибору checkpoint, не для навчання);
     на B той самий вчитель міряється проти GT v2 для перевірки.

Результат: <out>/labels/<відео>/<кадр>.txt, <out>/ignore.json, <out>/teacher_boxes.csv, <out>/car_score.json.

Приклад:
  python scripts/exp_round1_labels.py
  python scripts/exp_round1_labels.py --round2 --out data/exp_track/round2
  python scripts/exp_round1_labels.py --round2 --motion --out data/exp_track/round3
"""
import argparse
import json
import shutil
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--boxes", default="data/pseudo/merged_boxes_dist.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--videos", nargs="+", default=["train_A", "train_C", "train_D"])
    ap.add_argument("--scored-b", default="data/exp_track/methods/boxes_scored_train_B.csv")
    ap.add_argument("--emb-dir", default="data/exp_track/methods", help="кеш ембедингів DINOv2")
    ap.add_argument("--val-gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--val-ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--T", type=float, default=0.35, help="поріг car_score для слабких боксів")
    ap.add_argument("--min-sim", type=float, default=0.2)
    ap.add_argument("--overlap", type=float, default=0.3,
                    help="сіра зона відкидається, якщо накриває таку частку меншого бокса мітки")
    ap.add_argument("--round2", action="store_true", help="нормування carness, запасна модель, правило 1")
    ap.add_argument("--promote", nargs=2, type=float, default=[3, 0.7], metavar=("K", "C"),
                    help="коло 2: трек без якоря з ≥ K боксів і середнім car_score ≥ C стає якірним")
    ap.add_argument("--min-anchors", type=int, default=30,
                    help="коло 2: менше якорів з інших кадрів -> car_score без carness")
    ap.add_argument("--motion", action="store_true", help="коло 3: якорі руху для нерухомої камери")
    ap.add_argument("--videos-dir", default="data/videos")
    ap.add_argument("--out", default="data/exp_track/round1")
    args = ap.parse_args()

    setup("exp_round1_labels", keep_awake=True)
    import numpy as np
    import pandas as pd
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from vehdet import evaluate, track

    print("Параметри:", vars(args))
    out = Path(args.out)
    if (out / "labels").exists():
        shutil.rmtree(out / "labels")
    out.mkdir(parents=True, exist_ok=True)

    # --- 1. ваги car_score з усього B
    sb = pd.read_csv(args.scored_b)
    if args.round2:
        sb["carness"] = track.normalize_carness(sb.carness.values, sb.anchor.values.astype(bool))
    fit = sb[(sb.source == "dino_only") & sb.gt_status.isin(["car", "fp"])]
    F, y = track.car_features(fit).values, (fit.gt_status == "car").values
    lr = LogisticRegression(max_iter=1000).fit(F, y)
    weights = {"features": track.CAR_FEATS, "coef": lr.coef_[0].tolist(),
               "intercept": float(lr.intercept_[0]), "fit_on": "train_B, GT v2", "n": len(fit),
               "carness": "мінус медіана якорів" if args.round2 else "top5"}
    fallback = None
    if args.round2:
        lf = LogisticRegression(max_iter=1000).fit(F[:, :2], y)
        fallback = {"features": track.CAR_FEATS[:2], "coef": lf.coef_[0].tolist(),
                    "intercept": float(lf.intercept_[0])}
        weights["fallback"] = fallback
    (out / "car_score.json").write_text(json.dumps(weights, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Ваги car_score:", dict(zip(track.CAR_FEATS, np.round(weights["coef"], 3))),
          "зсув", round(weights["intercept"], 3))
    if fallback:
        print("Запасна модель (без carness):", dict(zip(track.CAR_FEATS[:2], np.round(fallback["coef"], 3))),
              "зсув", round(fallback["intercept"], 3))
    r2 = dict(normalize=True, fallback=fallback, min_anchors=args.min_anchors,
              promote=(int(args.promote[0]), args.promote[1])) if args.round2 else {}

    boxes = pd.read_csv(args.boxes)
    cols = ["x1", "y1", "x2", "y2"]

    def run(video):
        b = boxes[boxes.video == video]
        return track.teacher_tracks(b, args.frames, Path(args.emb_dir) / f"dinov2_{video}.npz", weights,
                                    T=args.T, min_sim=args.min_sim, **r2,
                                    motion_video=Path(args.videos_dir) / f"{video}.mp4" if args.motion else None)

    # --- перевірка вчителя на B (ваги підібрано на B — оцінка трохи оптимістична)
    gt, _ = evaluate.load_gt(args.val_gt, ["train_B"])
    ign_v2 = evaluate.load_ignore(args.val_ignore)
    bb = run("train_B")
    r = track.report(bb.assign(anchor=bb.role == "car"), "вчитель на train_B", gt, ign_v2, args.T)
    print("\nПеревірка на train_B проти GT v2:", {k: r[k] for k in
          ("треків з якорем", "без якоря", "боксів", "TP", "стрибки (FP)", "precision", "recall",
           "P 0–400", "R 0–400")})
    grey_b = bb[bb.role == "grey"]
    lab = track.label_boxes(grey_b, gt, ignore=ign_v2)
    print(f"Сірі зони на B: {len(grey_b)} боксів, з них авто GT v2: {(lab.gt_status == 'car').sum()}")

    # --- 2–3. розмітка A, C, D
    ignore, rows, stats = {}, [], []
    for video in args.videos:
        b = run(video)
        b["video"] = video
        rows.append(b)
        frames = sorted(p.stem for p in (Path(args.frames) / video).glob("*.jpg"))
        (out / "labels" / video).mkdir(parents=True, exist_ok=True)
        n_drop = 0
        for f in frames:
            W, H = Image.open(Path(args.frames) / video / f"{f}.jpg").size
            fb = b[b.frame == f]
            car = fb[fb.role == "car"][cols].values
            grey = fb[fb.role == "grey"][cols].values
            if len(car) and len(grey):
                iw = (np.minimum(grey[:, None, 2], car[None, :, 2]) - np.maximum(grey[:, None, 0], car[None, :, 0])).clip(0)
                ih = (np.minimum(grey[:, None, 3], car[None, :, 3]) - np.maximum(grey[:, None, 1], car[None, :, 1])).clip(0)
                area = lambda a: (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
                inter = iw * ih / np.minimum(area(grey)[:, None], area(car)[None, :]).clip(1e-6)
                keep = inter.max(1) < args.overlap
                n_drop += int((~keep).sum())
                grey = grey[keep]
            if len(grey):
                ignore[f] = np.round(grey, 1).tolist()
            with open(out / "labels" / video / f"{f}.txt", "w") as fh:
                for x1, y1, x2, y2 in car:
                    fh.write(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                             f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        stats.append({"відео": video, "кадрів": len(frames), "кандидатів": len(b),
                      "треків-міток": b[b.role == "car"].track.nunique(),
                      "з них прийнято правилом 1": b[b.promoted].track.nunique(),
                      "міток авто": int((b.role == "car").sum()),
                      "сірих зон": int((b.role == "grey").sum()) - n_drop,
                      "сірих відкинуто (накривають мітку)": n_drop,
                      "якорів": int(b.anchor.sum()),
                      "з них за рухом": int(((b.moving >= 0.1) & ~((b.source == "both") & (b.conf_dino >= 0.4))).sum())})

    # --- 4. val = train_B з GT v2
    shutil.copytree(Path(args.val_gt) / "train_B", out / "labels" / "train_B")
    for f, z in json.loads(Path(args.val_ignore).read_text(encoding="utf-8")).items():
        ignore.setdefault(f, []).extend(z)
    (out / "ignore.json").write_text(json.dumps(ignore, indent=1), encoding="utf-8")
    pd.concat(rows).to_csv(out / "teacher_boxes.csv", index=False)

    pd.set_option("display.width", 300)
    print("\nРозмітка вчителя:")
    print(pd.DataFrame(stats).to_string(index=False))
    print(f"\nЗбережено в {out}")


if __name__ == "__main__":
    main()
