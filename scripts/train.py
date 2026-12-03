"""Навчання кандидатів детектора < 500k з терміналу.

Що робить (як розділ 8 ноутбука):
  1. стартові ваги trunc (шари 0-6 з yolo26n.pt), якщо їх ще немає
  2. перебудовує data/tiles з виправленої розмітки data/labels (val = --val-videos)
  3. навчає кожну модель з --models з однаковими налаштуваннями (vehdet/train.py)
  4. друкує порівняння на val; eval не використовується

Кількість епох фіксуємо заздалегідь: у YOLO26 вага loss переходить до голови для борту
за графіком, прив'язаним до epochs, тому ранньої зупинки немає.

Приклад:
  python scripts/train.py --epochs 30
  python scripts/train.py --models slim --epochs 100
"""
import argparse
import time
from pathlib import Path

from _common import elapsed, setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["slim", "trunc"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--val-videos", nargs="+", default=["train_B"])
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--no-keep-awake", action="store_true",
                    help="дозволити Windows засинати під час роботи")
    args = ap.parse_args()

    setup("train", keep_awake=not args.no_keep_awake)
    from vehdet import tiles, train

    unknown = set(args.models) - set(train.CANDIDATES)
    if unknown:
        raise SystemExit(f"Невідомі моделі {sorted(unknown)}; є: {sorted(train.CANDIDATES)}")
    print("Параметри:", vars(args))
    t_all = time.time()

    print(train.model_table({k: train.CANDIDATES[k] for k in args.models}).to_string())
    for name in args.models:
        init = train.CANDIDATES[name]["pretrained"]
        if init and init != train.COCO_WEIGHTS and not Path(init).exists():
            train.make_init_weights(train.CANDIDATES[name]["cfg"], train.COCO_WEIGHTS,
                                    train.COCO_LAYERS, init)

    data_yaml, ts = tiles.build_tiles(val_videos=args.val_videos)
    print("Тайлів:", ts.groupby("split").tile.nunique().to_dict(), "| val-відео:", args.val_videos)
    print(ts.groupby(["split", "band"]).size().unstack(fill_value=0).to_string())

    for name in args.models:
        t0 = time.time()
        m = train.CANDIDATES[name]
        train.train(name, m["cfg"], data_yaml, args.epochs, runs_dir=args.runs_dir,
                    pretrained=m["pretrained"])
        print(f"[{name}] {elapsed(t0)}")

    print(train.compare_runs(args.models, runs_dir=args.runs_dir).to_string())
    print(f"Готово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
