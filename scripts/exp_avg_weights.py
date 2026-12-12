"""Усереднення ваг епох без mosaic (як SWA): одна модель замість вибору епохи за B.

Документ: docs/experiments/track_assisted_labeling.uk.md, «Усереднення ваг епох без mosaic».

Береться прогін, навчений із save_period: 1 (ваги кожної епохи, epochN.pt нумеруються з 0).
Усереднюються ваги EMA останніх close_mosaic епох (з args.yaml прогону; 10 → епохи 21–30)
з рівними вагами, у float32, потім назад у fp16. Статистики BatchNorm усереднюються так само
і не перераховуються; num_batches_tracked — з останньої епохи. Результат — <out>/weights/best.pt
(структура як у чекпойнта ultralytics, без стану оптимізатора), тож його читають
scripts/exp_round1_eval.py і scripts/exp_round_ci.py.

Приклад:
  python scripts/exp_avg_weights.py --run data/exp_track/round3/runs_epochs/trunc --out data/exp_track/round3/avg
  python scripts/exp_avg_weights.py --run data/exp_track/v1_epochs/runs/trunc --out data/exp_track/v1_epochs/avg
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="прогін з weights/epochN.pt")
    ap.add_argument("--out", required=True, help="куди записати weights/best.pt")
    args = ap.parse_args()

    setup("exp_avg_weights", keep_awake=False)
    import copy

    import torch
    import yaml

    print("Параметри:", vars(args))
    run = Path(args.run)
    train_args = yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8"))
    epochs, close = int(train_args["epochs"]), int(train_args["close_mosaic"])
    files = [run / "weights" / f"epoch{e - 1}.pt" for e in range(epochs - close + 1, epochs + 1)]
    print(f"Епохи {epochs - close + 1}–{epochs} (без mosaic):", ", ".join(f.name for f in files))

    acc, last = None, None
    for f in files:
        last = torch.load(f, map_location="cpu", weights_only=False)
        sd = last["ema"].state_dict()
        if acc is None:
            acc = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k] += v.float()
                else:
                    acc[k] = v.clone()  # num_batches_tracked — з останньої епохи
    n = len(files)
    model = copy.deepcopy(last["ema"])
    ref = model.state_dict()
    model.load_state_dict({k: (v / n).to(ref[k].dtype) if v.is_floating_point() else v for k, v in acc.items()})

    diff = max((model.state_dict()[k].float() - last["ema"].state_dict()[k].float()).abs().max().item()
               for k in ref if ref[k].is_floating_point())
    print(f"Усереднено {n} епох; max |середнє − остання епоха| = {diff:.4f}")

    ckpt = {**last, "ema": model, "optimizer": None, "scaler": None, "best_fitness": None,
            "avg_of": [f.name for f in files]}
    out = Path(args.out) / "weights" / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    print("Збережено в", out)


if __name__ == "__main__":
    main()
