"""Детектор < 500k параметрів: підрахунок параметрів, стартові ваги, навчання, порівняння."""
import contextlib
import copy
import io
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import get_flops

PARAM_LIMIT = 500_000

# Кандидати детектора (спільні для ноутбука й scripts/train.py)
COCO_WEIGHTS = "yolo26n.pt"     # джерело ваг COCO для trunc
COCO_LAYERS = range(7)          # шари 0-6 (до P4) мають ту саму форму, що в yolo26n
CANDIDATES = {
    "slim":  {"cfg": "models/vehdet_slim.yaml",  "pretrained": False},
    "trunc": {"cfg": "models/vehdet_trunc.yaml", "pretrained": "models/vehdet_trunc_init.pt"},
}


class NoDVCTrainer(DetectionTrainer):
    """Звичайний DetectionTrainer без колбеків DVCLive.
    В оточенні встановлено dvclive, ultralytics вмикає його автоматично, але DVC-репозиторію
    немає, і наприкінці навчання колбек падає. Глобальні налаштування ultralytics не чіпаємо."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for event, fns in self.callbacks.items():
            self.callbacks[event] = [f for f in fns if "dvc" not in getattr(f, "__module__", "")]

# Налаштування навчання, спільні для всіх кандидатів
TRAIN_DEFAULTS = dict(
    imgsz=640,
    patience=0,         # без ранньої зупинки: у YOLO26 one2one-голова дотреновується наприкінці графіка
    batch=16,
    workers=0,          # Windows + Jupyter: без окремих процесів-завантажувачів
    seed=0,
    deterministic=True,
    exist_ok=True,
    flipud=0.5,         # вид згори: вертикальне віддзеркалення таке саме правдоподібне, як горизонтальне
    scale=0.25,         # слабше масштабування (за замовчуванням 0.5), щоб не стискати й так дрібні авто
    plots=True,
)


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def count_params(model):
    """(усього під час навчання, у детекторі для борту).
    Для борту рахуємо так само, як ultralytics перед експортом: fuse() видаляє гілку
    one2many і зливає BatchNorm у згортки."""
    total = sum(p.numel() for p in model.parameters())
    fused = _quiet(lambda: copy.deepcopy(model).fuse(verbose=False))
    return total, sum(p.numel() for p in fused.parameters())


def model_table(models, imgsz=640):
    rows = []
    for name, m in models.items():
        model = _quiet(YOLO, m["cfg"]).model
        train_p, deploy_p = count_params(model)
        rows.append({"model": name, "params_train": train_p, "params_deploy": deploy_p,
                     "under_limit": deploy_p < PARAM_LIMIT,
                     "GFLOPs@640": round(get_flops(model, imgsz), 2)})
    return pd.DataFrame(rows).set_index("model")


def make_init_weights(cfg, coco_weights, layers, out_path):
    """Стартові ваги: шари `layers` з coco_weights, решта випадкова.
    Автоматичне перенесення ultralytics бере всі тензори зі збіжною формою й може
    зачепити шари, які в джерелі зовсім інші, тому переносимо явно."""
    src = _quiet(YOLO, coco_weights).model.state_dict()
    model = _quiet(YOLO, cfg).model
    dst = model.state_dict()
    layers = set(layers)
    take = {k: v for k, v in src.items()
            if k in dst and int(k.split(".")[1]) in layers and v.shape == dst[k].shape}
    missed = [k for k in dst if int(k.split(".")[1]) in layers and k not in take]
    assert not missed, f"не перенеслись: {missed[:5]}"
    model.load_state_dict({**dst, **take})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model, "epoch": -1}, out_path)
    print(f"{cfg}: з {coco_weights} перенесено {len(take)} тензорів шарів {sorted(layers)} "
          f"({sum(v.numel() for v in take.values()):,} значень) -> {out_path}")
    return out_path


def train(name, cfg, data_yaml, epochs, runs_dir="runs", pretrained=False, **overrides):
    """Навчання одного кандидата; результати в runs_dir/name."""
    args = {**TRAIN_DEFAULTS, **overrides}
    args.setdefault("device", 0 if torch.cuda.is_available() else "cpu")
    print(f"=== {name}: {cfg}, pretrained={pretrained} ===")
    return YOLO(cfg).train(data=str(Path(data_yaml).resolve()), epochs=epochs, name=name,
                           project=str(Path(runs_dir).resolve()), pretrained=pretrained,
                           trainer=NoDVCTrainer, **args)


def compare_runs(names, runs_dir="runs"):
    """Метрики на val (відкладене train-відео) для кожного прогону."""
    rows = []
    for name in names:
        res = Path(runs_dir) / name / "results.csv"
        if not res.exists():
            print(f"{name}: результатів немає")
            continue
        r = pd.read_csv(res)
        r.columns = r.columns.str.strip()
        best, last = r.loc[r["metrics/mAP50(B)"].idxmax()], r.iloc[-1]
        model = _quiet(YOLO, Path(runs_dir) / name / "weights" / "last.pt").model
        rows.append({
            "model": name,
            "params_deploy": count_params(model)[1],
            "epochs": int(last["epoch"]),
            "mAP50 (остання)": round(last["metrics/mAP50(B)"], 3),
            "recall (остання)": round(last["metrics/recall(B)"], 3),
            "precision (остання)": round(last["metrics/precision(B)"], 3),
            "mAP50 (найкраща)": round(best["metrics/mAP50(B)"], 3),
            "найкраща епоха": int(best["epoch"]),
        })
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()
