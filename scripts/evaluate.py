"""Метрики детектора на eval (розділ 9.5 ноутбука) або на val (8.5-8.7) з терміналу.

Що робить:
  1. витягує кадри eval з кроком 3 с у data/frames_eval (наявні не змінюються)
  2. запускає детектор на повних кадрах тайлами 640 -> runs/<модель>/eval_preds.csv
  3. метрики по відео й смугах: detection rate, precision, FA/min (обидва варіанти), TTFD
     з 95% інтервалами -> runs/<модель>/eval_metrics.csv; плюс mAP@0.5 по смугах і разом
  4. з --twopass: також експеримент 9.6 (другий прохід на кадрі x0.5, бокси >= 200 px)

Модель і поріг не обираються тут, їх зафіксовано на val (train_B): версія 1 — trunc, conf 0.35
(за замовчуванням), версія 2 — --model v2 --conf 0.45 (README).
--split val перераховує той самий вибір на val (потрібні кадри train з кроком 1 с:
python scripts/pseudo_label.py --interval 1 --steps frames).

Приклад (після python scripts/download_videos.py eval_E eval_F):
  python scripts/evaluate.py
  python scripts/evaluate.py --model v2 --conf 0.45
  python scripts/evaluate.py --twopass
  python scripts/evaluate.py --split val
"""
import argparse
import time
from pathlib import Path

from _common import elapsed, setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["eval", "val"], default="eval")
    ap.add_argument("--model", default="trunc")
    ap.add_argument("--weights", default=None, help="за замовчуванням runs/<model>/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35, help="поріг, обраний на val")
    ap.add_argument("--twopass", action="store_true", help="експеримент 9.6 (лише після eval)")
    ap.add_argument("--cached", action="store_true",
                    help="не запускати детектор, якщо є збережені передбачення (*_preds.csv)")
    args = ap.parse_args()

    setup(f"evaluate_{args.split}", keep_awake=True)
    import pandas as pd
    from vehdet import evaluate, frames

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("Параметри:", vars(args))
    t_all = time.time()
    weights = Path(args.weights or f"runs/{args.model}/weights/best.pt")
    run_dir = Path(f"runs/{args.model}")

    if args.split == "eval":
        videos, interval = ["eval_E", "eval_F"], 3.0
        frames_dir, labels_dir = Path("data/frames_eval"), "data/labels_eval"
        ignore = evaluate.load_ignore("data/review/eval/ignore_eval.json")
    else:
        videos, interval = ["train_B"], 1.0
        frames_dir, labels_dir = Path("data/frames"), "data/labels"
        ignore = None

    for v in videos:
        video = Path("data/videos") / f"{v}.mp4"
        if not (frames_dir / v).exists():
            if not video.exists():
                raise SystemExit(f"Немає {video}: python scripts/download_videos.py {v}")
            print(v, "кадрів:", frames.extract_frames(video, frames_dir, interval))

    gt, frm = evaluate.load_gt(labels_dir, videos)
    paths = [frames_dir / f.video / f"{f.frame}.jpg" for f in frm.itertuples()]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"Немає {len(missing)} кадрів, напр. {missing[0]}")
    tracks = evaluate.link_tracks(gt, frames_dir)
    print(f"{args.split}: {len(frm)} кадрів, {len(gt)} авто, {tracks.track.nunique()} треків")

    def predict(scale=1.0):
        suffix = "" if scale == 1.0 else f"_x{str(scale).replace('0.', '0')}"
        csv = run_dir / f"{args.split}_preds{suffix}.csv"
        if args.cached and csv.exists():
            print("передбачення з", csv)
            return pd.read_csv(csv)
        p = evaluate.predict_frames(weights, paths, scale=scale)
        p.to_csv(csv, index=False)
        return p

    def report(preds, name, out_csv=None):
        res = evaluate.metrics(preds, gt, frm, conf=args.conf, tracks=tracks, ignore=ignore)
        # FA/min у формулі завдання: FP * 60 / N_frames (тобто ніби кадр щосекунди)
        res.insert(res.columns.get_loc("fa_per_min") + 1, "fa_task_formula",
                   res.fp * 60 / res.frames)
        if out_csv:
            res.to_csv(out_csv, index=False)
        print(f"\n== {name}, conf {args.conf}" + (f" -> {out_csv}" if out_csv else ""))
        print(res.round(3).to_string(index=False))
        ap50 = evaluate.ap50(preds, gt, frm, ignore=ignore)
        print("mAP@0.5:", {k: round(v, 3) for k, v in ap50.items()})
        return res

    preds = predict()
    if args.split == "val":
        print("\n== Поріг conf на val (усі смуги 0-400 м разом)")
        print(evaluate.pooled_sweep(preds, gt, frm, confs=(0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5))
              .round(3).to_string(index=False))
    report(preds, f"{args.model}, 1 прохід",
           run_dir / "eval_metrics.csv" if args.split == "eval" else None)

    if args.twopass:
        two = evaluate.combine_passes(preds, predict(0.5), conf=args.conf, min_size=200)
        report(two, f"{args.model}, 2 проходи (експеримент)",
               run_dir / "eval_metrics_twopass.csv" if args.split == "eval" else None)

    print(f"\nГотово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
