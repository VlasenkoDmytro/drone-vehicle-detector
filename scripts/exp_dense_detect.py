"""Експеримент «трекінг для розмітки», етап 1: YOLO11x + SAHI і Grounding DINO на щільних кадрах.

Усе пишеться в окрему папку data/exp_track/ — здані дані (data/frames, data/pseudo, data/labels)
не змінюються. Кадри з цілою секундою вже пораховані в data/pseudo: їхні JSON копіюються,
рахуються лише нові кадри. Параметри моделей — ті самі, що в scripts/pseudo_label.py.

Приклад:
  python scripts/exp_dense_detect.py                      # train_B, крок 0.5 с
  python scripts/exp_dense_detect.py --videos train_A train_C train_D
"""
import argparse
import shutil
import time
from pathlib import Path

from _common import elapsed, setup

OUT = Path("data/exp_track")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", default=["train_B"])
    ap.add_argument("--interval", type=float, default=0.5)
    args = ap.parse_args()

    setup("exp_dense_detect", keep_awake=True)
    from vehdet import distance, frames, merge, pseudo

    print("Параметри:", vars(args))
    t_all = time.time()
    frames_dir, pseudo_dir = OUT / "frames", OUT / "pseudo"
    yolo_dir, dino_dir = pseudo_dir / "yolo", pseudo_dir / "dino"

    for v in args.videos:
        n = frames.extract_frames(Path("data/videos") / f"{v}.mp4", frames_dir, args.interval)
        copied = 0
        for kind, dst in (("yolo", yolo_dir), ("dino", dino_dir)):
            (dst / v).mkdir(parents=True, exist_ok=True)
            for p in (frames_dir / v).glob("*.jpg"):
                src = Path("data/pseudo") / kind / v / f"{p.stem}.json"
                if src.exists() and not (dst / v / src.name).exists():
                    shutil.copy2(src, dst / v / src.name)
                    copied += 1
        print(f"{v}: {n} кадрів, скопійовано готових JSON: {copied}")

    paths = [p for v in args.videos for p in (frames_dir / v).glob("*.jpg")]
    t0 = time.time()
    pseudo.run_yolo_sahi(paths, json_dir=yolo_dir, txt_dir=None, model_path="yolo11x.pt",
                         conf=0.15, slice_size=1280, overlap=0.2)
    print(f"[yolo] {elapsed(t0)}")
    t0 = time.time()
    pseudo.run_dino(paths, out_dir=dino_dir, model_id="IDEA-Research/grounding-dino-tiny",
                    prompt="car . truck . bus . van .", box_thr=0.25, text_thr=0.2,
                    tile=640, overlap=0.2, batch=8, merge_thr=0.6, max_box_frac=0.6)
    print(f"[dino] {elapsed(t0)}")

    df = merge.merge_dirs(yolo_dir, dino_dir, pseudo_dir / "merged", pseudo_dir / "merged_boxes.csv",
                          dino_min_conf=0.25, iou_thr=0.4)
    distance.add_distance(df).to_csv(pseudo_dir / "merged_boxes_dist.csv", index=False)
    print(f"Злиття: {len(df)} боксів, {df[['video', 'frame']].drop_duplicates().shape[0]} кадрів")
    print(df.groupby(["video", "source"]).size().unstack(fill_value=0).to_string())
    print(f"Готово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
