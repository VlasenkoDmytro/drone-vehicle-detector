"""Псевдорозмітка нових кадрів з терміналу (довгий крок, зручно запускати на ніч).

Кроки (за замовчуванням усі, по черзі):
  frames  витягує кадри train-відео з кроком --interval (наявні кадри не змінюються)
  yolo    YOLO11x + SAHI для кадрів, де ще немає розмітки
  dino    Grounding DINO для кадрів, де немає розмітки з тими самими параметрами
  merge   злиття YOLO + DINO -> data/pseudo/merged_boxes.csv і merged_boxes_dist.csv
          (з --eval усе пишеться в data/frames_eval і data/pseudo_eval)

Уже пораховані кадри пропускаються, тож перерваний запуск можна просто повторити.
Параметри за замовчуванням ті самі, що в ноутбуці (розділи 2, 3, 5, 6).
Після запуску: перевірка нових кадрів у ноутбуці, розділ 7 (перевірені кадри в чергу не йдуть).

Приклад (кадр щосекунди, усі кроки):
  python scripts/pseudo_label.py --interval 1
Лише DINO і злиття:
  python scripts/pseudo_label.py --steps dino merge
Eval (eval_*.mp4, крок 3 с, окремі папки data/frames_eval і data/pseudo_eval, ті самі параметри):
  python scripts/pseudo_label.py --eval
"""
import argparse
import time
from pathlib import Path

from _common import elapsed, setup

STEPS = ["frames", "yolo", "dino", "merge"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--eval", action="store_true",
                    help="eval-відео: data/frames_eval, data/pseudo_eval, за замовчуванням крок 3 с")
    ap.add_argument("--interval", type=float, default=None,
                    help="крок кадрів, с (за замовчуванням 9 для train, 3 для eval)")
    ap.add_argument("--videos", default=None,
                    help="шаблон імені відео в data/videos для кроку frames (train_* / eval_*)")
    ap.add_argument("--yolo-conf", type=float, default=0.15)
    ap.add_argument("--dino-model", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--dino-box-thr", type=float, default=0.25)
    ap.add_argument("--dino-text-thr", type=float, default=0.2)
    ap.add_argument("--dino-batch", type=int, default=8)
    ap.add_argument("--dino-min-conf", type=float, default=0.25, help="поріг DINO при злитті")
    ap.add_argument("--iou-thr", type=float, default=0.4, help="IoU для зіставлення YOLO і DINO")
    ap.add_argument("--no-keep-awake", action="store_true",
                    help="дозволити Windows засинати під час роботи")
    args = ap.parse_args()

    setup("pseudo_label", keep_awake=not args.no_keep_awake)
    from vehdet import distance, frames, merge, pseudo

    if args.interval is None:
        args.interval = 3.0 if args.eval else 9.0
    if args.videos is None:
        args.videos = "eval_*" if args.eval else "train_*"
    print("Параметри:", vars(args))
    video_dir = Path("data/videos")
    frames_dir = Path("data/frames_eval" if args.eval else "data/frames")
    pseudo_dir = Path("data/pseudo_eval" if args.eval else "data/pseudo")
    yolo_dir, dino_dir = pseudo_dir / "yolo", pseudo_dir / "dino"
    merged_csv = pseudo_dir / "merged_boxes.csv"
    t_all = time.time()

    if "frames" in args.steps:
        t0 = time.time()
        for p in sorted(video_dir.glob(f"{args.videos}.mp4")):
            print(f"{p.stem}: saved {frames.extract_frames(p, frames_dir, args.interval)} frames")
        print(f"[frames] {elapsed(t0)}")

    if "yolo" in args.steps:
        t0 = time.time()
        pseudo.run_yolo_sahi(frames_dir.rglob("*.jpg"), json_dir=yolo_dir,
                             txt_dir=None if args.eval else "data/labels_pseudo_yolo", model_path="yolo11x.pt",
                             conf=args.yolo_conf, slice_size=1280, overlap=0.2)
        print(f"[yolo] {elapsed(t0)}")

    if "dino" in args.steps:
        t0 = time.time()
        pseudo.run_dino(frames_dir.rglob("*.jpg"), out_dir=dino_dir, model_id=args.dino_model,
                        prompt="car . truck . bus . van .", box_thr=args.dino_box_thr,
                        text_thr=args.dino_text_thr, tile=640, overlap=0.2,
                        batch=args.dino_batch, merge_thr=0.6, max_box_frac=0.6)
        print(f"[dino] {elapsed(t0)}")

    if "merge" in args.steps:
        t0 = time.time()
        df = merge.merge_dirs(yolo_dir, dino_dir, pseudo_dir / "merged", merged_csv,
                              dino_min_conf=args.dino_min_conf, iou_thr=args.iou_thr)
        distance.add_distance(df).to_csv(pseudo_dir / "merged_boxes_dist.csv", index=False)
        n_frames = df[["video", "frame"]].drop_duplicates().shape[0]
        print(f"Злиття: {len(df)} боксів, {n_frames} кадрів -> {merged_csv}")
        print(df.groupby(["video", "source"]).size().unstack(fill_value=0).to_string())
        print(f"[merge] {elapsed(t0)}")

    print(f"Готово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
