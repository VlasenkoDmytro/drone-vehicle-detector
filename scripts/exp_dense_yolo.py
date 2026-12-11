"""Експеримент «трекінг для розмітки», спосіб 4: лише YOLO11x + SAHI на щільних кадрах (для ByteTrack).

Grounding DINO на всіх кадрах на CPU нереальний (~4 хв/кадр), тому на щільних кадрах — лише YOLO
з низьким порогом (слабкі бокси потрібні ByteTrack для другого етапу); DINO лишається на ключових
кадрах з кроком 1 с (data/pseudo), звідки беруться якорі.

Усе пишеться в окремі папки data/exp_track/frames_dense і data/exp_track/pseudo_dense:
кадри з кроком 0.5 с (data/exp_track/frames) і здані дані не змінюються.

Приклад:
  python scripts/exp_dense_yolo.py                       # train_B, 6 кадрів/с (~35 хв на CPU)
  python scripts/exp_dense_yolo.py --videos train_A train_C train_D
"""
import argparse
import time
from pathlib import Path

from _common import elapsed, setup

OUT = Path("data/exp_track")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", default=["train_B"])
    ap.add_argument("--fps", type=float, default=6.0, help="кадрів на секунду (крок 1/fps с)")
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()

    setup("exp_dense_yolo", keep_awake=True)
    from vehdet import frames, pseudo

    print("Параметри:", vars(args))
    t_all = time.time()
    frames_dir, yolo_dir = OUT / "frames_dense", OUT / "pseudo_dense" / "yolo"
    for v in args.videos:
        n = frames.extract_frames(Path("data/videos") / f"{v}.mp4", frames_dir, 1.0 / args.fps)
        print(f"{v}: {n} кадрів")
    paths = [p for v in args.videos for p in (frames_dir / v).glob("*.jpg")]
    pseudo.run_yolo_sahi(paths, json_dir=yolo_dir, txt_dir=None, model_path="yolo11x.pt",
                         conf=args.conf, slice_size=1280, overlap=0.2)
    print(f"Готово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
