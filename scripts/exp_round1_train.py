"""Вчитель → учень, коло 1: навчання учня на автоматичній розмітці A, C, D.

Та сама модель і ті самі налаштування, що у v1 (vehdet/train.py, як scripts/train.py),
лише розмітка інша: мітки вчителя (scripts/exp_round1_labels.py) і сірі зони — сумнівне
замальовується сірим (vehdet.tiles.build_tiles, ignore). val — train_B з GT v2 і зонами
ігнорування v2. Тайли й результати — в <round>/tiles і <round>/runs, data/tiles не змінюється.

Приклад:
  python scripts/exp_round1_train.py
  python scripts/exp_round1_train.py --models trunc slim --epochs 30
  python scripts/exp_round1_train.py --round data/exp_track/round3 --runs runs_epochs --save-period 1
  python scripts/exp_round1_train.py --data-yaml data/tiles/vehicle.yaml --round data/exp_track/v1_epochs --save-period 1
"""
import argparse
import json
import time
from pathlib import Path

from _common import elapsed, setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", default="data/exp_track/round1", help="папка кола з labels/ і ignore.json")
    ap.add_argument("--models", nargs="+", default=["trunc"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--runs", default="runs", help="підпапка кола для результатів навчання")
    ap.add_argument("--save-period", type=int, default=-1,
                    help="зберігати ваги кожні N епох (1 — кожну); -1 — лише best і last")
    ap.add_argument("--data-yaml", default=None,
                    help="готовий vehicle.yaml (тайли не будуються, лише читаються), напр. data/tiles/vehicle.yaml для v1")
    ap.add_argument("--val-videos", nargs="+", default=["train_B"])
    ap.add_argument("--no-keep-awake", action="store_true",
                    help="дозволити Windows засинати під час роботи")
    args = ap.parse_args()

    setup("exp_round1_train", keep_awake=not args.no_keep_awake)
    from vehdet import tiles, train

    print("Параметри:", vars(args))
    t_all = time.time()
    rd = Path(args.round)
    for name in args.models:
        init = train.CANDIDATES[name]["pretrained"]
        if init and init != train.COCO_WEIGHTS and not Path(init).exists():
            train.make_init_weights(train.CANDIDATES[name]["cfg"], train.COCO_WEIGHTS,
                                    train.COCO_LAYERS, init)

    if args.data_yaml:
        data_yaml = Path(args.data_yaml)
        print("Готові тайли:", data_yaml)
    else:
        ignore = json.loads((rd / "ignore.json").read_text(encoding="utf-8"))
        data_yaml, ts = tiles.build_tiles(labels_dir=rd / "labels", out_dir=rd / "tiles",
                                          val_videos=args.val_videos, ignore=ignore)
        print("Тайлів:", ts.groupby("split").tile.nunique().to_dict(), "| val-відео:", args.val_videos)
        print(ts.groupby(["split", "band"]).size().unstack(fill_value=0).to_string())

    for name in args.models:
        t0 = time.time()
        m = train.CANDIDATES[name]
        train.train(name, m["cfg"], data_yaml, args.epochs, runs_dir=rd / args.runs, pretrained=m["pretrained"],
                    save_period=args.save_period)
        print(f"[{name}] {elapsed(t0)}")

    print(train.compare_runs(args.models, runs_dir=rd / args.runs).to_string())
    print(f"Готово за {elapsed(t_all)}")


if __name__ == "__main__":
    main()
