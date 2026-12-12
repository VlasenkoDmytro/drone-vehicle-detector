# How to run

**English** · [Українська](how_to_run.uk.md)

Python 3.12. Run all commands from the repository root.

```
pip install -r requirements.txt      # better install torch separately for your CUDA version
```

The repo has everything except the videos and frames: version 2 and version 1 weights (`runs/v2/weights/best.pt`, `runs/trunc/weights/best.pt`), predictions and metrics (`runs/v2/*.csv`, `runs/trunc/*.csv`), the teacher's labels (`data/labels_auto`), the version 2 manual val labels (`data/labels_v2`), the reviewed version 1 labels (`data/labels`, `data/labels_eval`), raw boxes from both pseudo-labeling models (`data/pseudo*`), review decisions (`data/review/**/decisions.json`, `manual_eval.json`, `ignore_eval.json`), logs (`logs/`). The videos are downloaded from Pexels by a script, and frames are extracted from them deterministically, with the same names.

## 1. Eval metrics (~1 min of detection on CPU)

```
python scripts/download_videos.py eval_E eval_F                 # ~640 MB
python scripts/evaluate.py --model v2 --conf 0.45               # version 2: frames every 3 s -> detection -> metrics
python scripts/evaluate.py                                      # version 1 (runs/trunc, conf 0.35)
```

Prints the video × range table (detection rate, precision, FA/min in both variants, TTFD, 95% intervals) and mAP@0.5, and writes `runs/<model>/eval_metrics.csv`. Version 2 should match the README, version 1 the report, section 6. `--twopass` adds the two-pass experiment (`eval_metrics_twopass.csv`); `--cached` uses the saved predictions instead of running the detector.

## 2. Version 2: teacher and training

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
```

Then section 10 of the notebook [vehicle_det.ipynb](../vehicle_det.ipynb) (it needs variables from sections 0, 9.1, 9.5, 9.6):
1. **10.2** — DINOv2 embeddings and car score weights on `train_B` against `data/labels_v2` (`scripts/exp_track_methods.py`; the first run is long, later runs use the cache).
2. **10.3** — teacher → `data/labels_auto` (`scripts/exp_round1_labels.py --round2 --motion`; ~1 min with cached embeddings). The output is byte-identical to the labels in the repo.
3. **10.4** — tiles with the teacher's labels and grey zones, `trunc` training for 30 epochs → `runs/v2` (~3 h on CPU). The cell skips training if `runs/v2/weights/best.pt` already exists: to retrain, move `runs/v2` elsewhere.
4. **10.5** — conf threshold on val (GT v2 with ignore zones), **10.6** — eval with intervals and the comparison with version 1, **10.7** — videos.

CPU training is deterministic (`seed 0`): epoch 24 and the metrics reproduce exactly. GPU training is not bit-for-bit deterministic, so the best checkpoint's epoch and the metrics may differ slightly.

## 3. Version 1: model and threshold selection on val

```
python scripts/download_videos.py train_B
python scripts/evaluate.py --split val             # frames every 1 s -> detection -> metrics
```

`trunc` metrics on val (`train_B`, version 1 labels) and the F1-by-conf-threshold table that 0.35 was chosen from.

## 4. Version 1: training

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
python scripts/train.py --models trunc --epochs 30   # tiles from data/labels -> runs/trunc
```

`--models slim trunc` trains both candidates. trunc takes ~3 h on CPU. GPU training is not bit-for-bit deterministic, so the best checkpoint's epoch and the metrics may differ slightly.

## 5. Version 1: the whole pipeline from scratch, including labeling

1. `python scripts/pseudo_label.py --interval 1` — YOLO11x + SAHI and Grounding DINO on train frames, merging, distance. The raw boxes are already in the repo, so computed frames are skipped; to recompute, delete `data/pseudo/`. DINO on CPU takes ~3 min per 4K frame. This step is shared with version 2: the teacher uses the same candidates.
2. Notebook [vehicle_det.ipynb](../vehicle_det.ipynb), section 7: the review widget reads `data/review/boxes/decisions.json`, so our decisions are reproduced without clicks; 7.4 exports `data/labels`.
3. `python scripts/pseudo_label.py --eval`, then section 9 of the notebook (9.3–9.4 — eval review and export, 9.5 — metrics).

The notebook text and code comments are in Ukrainian. Notebook sections and result files are described in the report [REPORT.md](../REPORT.md), section 11.
