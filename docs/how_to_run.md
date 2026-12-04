# How to run

**English** · [Українська](how_to_run.uk.md)

Python 3.12. Run all commands from the repository root.

```
pip install -r requirements.txt      # better install torch separately for your CUDA version
```

The repo has everything except the videos and frames: reviewed labels (`data/labels`, `data/labels_eval`), raw boxes from both pseudo-labeling models (`data/pseudo*`), review decisions (`data/review/**/decisions.json`, `manual_eval.json`, `ignore_eval.json`), weights (`runs/trunc/weights/best.pt`), predictions and metrics (`runs/trunc/*.csv`), logs (`logs/`). The videos are downloaded from Pexels by a script, and frames are extracted from them deterministically, with the same names.

## 1. Eval metrics (~1 min of detection on CPU)

```
python scripts/download_videos.py eval_E eval_F     # ~640 MB
python scripts/evaluate.py                          # frames every 3 s -> detection -> metrics
```

Prints the video × range table (detection rate, precision, FA/min in both variants, TTFD, 95% intervals) and mAP@0.5, and writes `runs/trunc/eval_metrics.csv`. It should match the README. `--twopass` adds the two-pass experiment (`eval_metrics_twopass.csv`); `--cached` uses the saved predictions instead of running the detector.

## 2. Model and threshold selection on val

```
python scripts/download_videos.py train_B
python scripts/evaluate.py --split val             # frames every 1 s -> detection -> metrics
```

`trunc` metrics on val (`train_B`) and the F1-by-conf-threshold table that 0.35 was chosen from.

## 3. Training

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
python scripts/train.py --models trunc --epochs 30   # tiles from data/labels -> runs/trunc
```

`--models slim trunc` trains both candidates. trunc takes ~3 h on CPU. GPU training is not bit-for-bit deterministic, so the best checkpoint's epoch and the metrics may differ slightly.

## 4. The whole pipeline from scratch, including labeling

1. `python scripts/pseudo_label.py --interval 1` — YOLO11x + SAHI and Grounding DINO on train frames, merging, distance. The raw boxes are already in the repo, so computed frames are skipped; to recompute, delete `data/pseudo/`. DINO on CPU takes ~3 min per 4K frame.
2. Notebook [vehicle_det.ipynb](../vehicle_det.ipynb), section 7: the review widget reads `data/review/boxes/decisions.json`, so our decisions are reproduced without clicks; 7.4 exports `data/labels`.
3. `python scripts/pseudo_label.py --eval`, then section 9 of the notebook (9.3–9.4 — eval review and export, 9.5 — metrics).

The notebook text and code comments are in Ukrainian. Notebook sections and result files are described in the report [REPORT.md](../REPORT.md), section 10.
