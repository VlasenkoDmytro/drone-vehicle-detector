# Drone vehicle detector — report

**English** · [Українська](REPORT.uk.md)

A detailed description of what was done and how: data, labels, model, measurement, results and next steps. The short overview is in [README.md](README.md), how to run it in [docs/how_to_run.md](docs/how_to_run.md), every step with code and output in the notebook [vehicle_det.ipynb](vehicle_det.ipynb), and the code in the [vehdet/](vehdet/) package.

**Task.** A one-class (`vehicle`) detector for drone video, under 500k parameters, with metrics reported separately for the 0–200 m and 200–400 m distance ranges. Labels must start from model output and be checked, no aerial datasets may be used, and every decision must be made on training data, not on eval.

**Result in short.** The `trunc` model (truncated yolo26n, 488,882 parameters) finds 77–82% of vehicles on the highway clip (`eval_F`) in both ranges with almost no false positives. On `eval_E` (shot from above at 30–40 m) it fails, because train has almost no large, close vehicles. Separately, as a clearly labeled post-eval experiment, a second pass on a downscaled frame raises detection rate on `eval_E` from 0.17 to 0.72.

**Version 2** (after submission, [section 7](#7-version-2-training-labels-without-manual-review)): the same model trained on labels from an automatic teacher, with no manual review of the training clips, is on par with version 1 on eval, not better.

**Contents:** [1. Data](#1-data) · [2. Labels](#2-labels) · [3. Labels: quality control](#3-labels-quality-control) · [4. Training](#4-training) · [5. Eval setup](#5-eval-setup) · [6. Results](#6-results) · [7. Version 2](#7-version-2-training-labels-without-manual-review) · [8. What next](#8-what-next) · [9. What we decided not to do](#9-what-we-decided-not-to-do) · [10. Use of AI](#10-use-of-ai) · [11. Where things are](#11-where-things-are)

## 1. Data

### Videos

We used the 4 train clips and the eval clip from the task (Pexels). In the original eval clip vehicles are only about 30–40 m away, so the 200–400 m range is not represented. Since metrics are required for both ranges, we added a separate vertical Pexels clip with vehicles farther away to the eval set (`eval_F`, see below).

| video | Pexels | role | frame | duration | frames (step) | vehicles: 0–200 / 200–400 / >400 m |
|---|---|---|---|---|---|---|
| `train_A` | [8968356](https://www.pexels.com/video/8968356/) | train | 1920×1080 | 19 s | 20 (1 s) | 39 / 474 / 347 |
| `train_B` | [5382494](https://www.pexels.com/video/5382494/) | **val** | 3840×2160 | 31 s | 32 (1 s) | 102 / 178 / 170 |
| `train_C` | [8457857](https://www.pexels.com/video/8457857/) | train | 3840×2160 | 17 s | 17 (1 s) | 337 / 176 / 11 |
| `train_D` | [3405804](https://www.pexels.com/video/3405804/) | train | 3840×2160 | 25 s | 25 (1 s) | 1129 / 277 / 36 |
| `eval_E` | [32179597](https://www.pexels.com/video/32179597/) | eval, original | 2160×3840 | 31 s | 11 (3 s) | 29 / 0 / 0 |
| `eval_F` | [30106963](https://www.pexels.com/video/30106963/) | eval, added | 2160×3840 | 50 s | 17 (3 s) | 105 / 123 / 408 |

Train frames were first sampled sparsely (every 9 s) to check new videos and the pipeline quickly, then densified to one frame per second (94 frames). Eval is sampled every 3 s (28 frames): every eval frame is fully reviewed by hand (section 2), and Grounding DINO pseudo-labeling on CPU takes ~3 min per 4K frame.

### Why `eval_F` was added

In the original eval clip (`eval_E`) vehicles are only 30–40 m away, so the 200–400 m range is empty, while metrics are required for both ranges (rule 4). `eval_F` is a similar vertical Pexels clip with a free license, showing a highway with vehicles farther away (105 / 123 vehicles in the 0–200 / 200–400 m ranges). It complements the original clip rather than replacing it and, like `eval_E`, takes no part in any model decision.

### Val is the whole `train_B` video

Val is a whole held-out video, not random frames. Neighboring frames and overlapping tiles are nearly identical, so a random split would leak train into val. `train_B` contains both ranges. The model, checkpoint, number of epochs and conf threshold are chosen on it only (rule 1).

### Distance to a vehicle

Distance is estimated from box size (pinhole model):

`D = f_px · L / size_px`, where `f_px = (long side / 2) / tan(FOV / 2)`.

Assumptions:
- **FOV along the long side ≈ 76°** — a typical drone with a 24 mm equivalent lens. There is no camera metadata in the files or on Pexels. Sensitivity to FOV is computed in the notebook (section 6).
- **Vehicle length L = 4.6 m** for all vehicles. Trucks and buses are longer, so their distance is underestimated. This is a limitation of a one-class model.
- **Distance is slant range** along the line of sight, not ground distance.
- **The videos are not cropped** relative to the original frame.
- **A box's range** is determined by its longer side.

### Pixel budget: why the frame cannot be downscaled

All videos were used at the highest available resolution: a vehicle 400 m away is about 28 × 11 px in a 3840 px wide frame. Downscaling the frame to 640 px would shrink it to about 5 × 2 px, which makes reliable detection of small objects very hard. So both training of the YOLO-based model and detection run on 640 × 640 px tiles cut from frames at the original resolution. Small objects are detected by the P3 level (stride 8).

Calculation: at FOV 76°, `f_px ≈ 2457` for a 3840 px frame and `f_px ≈ 1229` for 1920 px (`train_A`). Vehicle: 4.6 × 1.8 m.

| frame | distance | full resolution | downscaled to 1280 | downscaled to 640 |
|---|---|---|---|---|
| 3840 px (B–D, eval) | 200 m | 57 × 22 px | 19 × 7 px | 9 × 4 px |
| 3840 px (B–D, eval) | 400 m | 28 × 11 px | 9 × 4 px | 5 × 2 px |
| 1920 px (A) | 200 m | 28 × 11 px | 19 × 7 px | 9 × 4 px |
| 1920 px (A) | 400 m | 14 × 6 px | 9 × 4 px | 5 × 2 px |

The finest cell of the YOLO detector grid is 8 px (level P3). The model practically cannot see an object narrower than that. Hence:
- **The smallest object we look for** is a vehicle at 400 m in a 3840 px frame, ≈ 28 × 11 px. Depending on FOV (65–85°) this is 24–35 px long and 9–14 px wide, i.e. about one P3 cell across its short side. Even at full resolution we are at the limit.
- **The frame cannot be downscaled:** at 640 px on the long side, a vehicle at 400 m covers 5 × 2 px, and the 200–400 m range simply disappears.
- **Both training and detection run on 640 × 640 tiles from the frame at full resolution**, with 0.2 overlap. A 3840 × 2160 frame gives 32 tiles. This costs more than a single pass, but without it there is no 200–400 m range.
- **The P3 level (stride 8) is mandatory in the detector**, while P5 (stride 32) is hardly needed for our objects.
- `train_A` (1920 px) gives only 14 × 6 px at 400 m, below this limit. Such vehicles stay in the labels as hard examples. The eval clips (3840 px) do not have this problem.
- **The downside of this architecture choice** is weaker detection of very large, close vehicles because the P5 branch (stride 32) is removed: without P5 and without such examples in train, the model sees them in pieces (`eval_E`, see section 6).

### External models (rule 3)

External pretrained models: YOLO11x (COCO weights), YOLO26n (COCO weights that `trunc` starts from), and the open-vocabulary detector Grounding DINO, used as a helper to generate initial labels. Aerial datasets (VisDrone, AU-AIR, UAVDT, etc.) are used neither for training nor for labeling. The results from a computer vision course mentioned in sections 4 and 7 were obtained on VisDrone outside this project; they are used only as an argument when choosing the approach, not in training.

## 2. Labels

### Automatic pseudo-labeling

Initial boxes came from two independent models: YOLO11x with COCO weights combined with SAHI, and the open-vocabulary detector Grounding DINO. Both models worked on tiles, but with different tile sizes and their own confidence thresholds. For YOLO we kept the classes `car`, `motorcycle`, `bus` and `truck` and merged them into one class, `vehicle`. Grounding DINO received a text prompt with vehicle names. The outputs of the two models were matched by IoU (intersection over union of two boxes), so every box fell into one of three groups: `both` — the models agree, `yolo_only` — found only by YOLO, `dino_only` — found only by Grounding DINO.

Parameters:

1. **YOLO11x (COCO) + SAHI** (tiled detection with merging of results): 1280 tiles, 0.2 overlap, conf (model confidence) ≥ 0.15; the classes car / motorcycle / bus / truck are merged into one class.
2. **Grounding DINO tiny** on 640 tiles, text prompt `car . truck . bus . van .`, box threshold 0.25 and text threshold 0.2. The thresholds were tuned on train frames by comparison with YOLO (notebook, section 4).
3. **Merging at IoU ≥ 0.4.** For `both`, the geometry comes from YOLO: it is more precise on small vehicles.
4. **Distance and range** are computed for every merged box. They are used to order the review: an implausible distance marks a suspicious box.

### Manual review

Review was done in an interactive widget showing object crops with surrounding context; a click accepts or rejects a vehicle. Boxes found by both models (`both`) were accepted automatically, and boxes the models disagreed on were reviewed by hand. The most suspicious cases came first: implausible shape or size, low model confidence, and objects in the far range, where errors matter most.

Details:

- **The widget** is in the notebook, section 7. Decisions are written to `data/review/boxes/decisions.json`, so the review is reproducible without clicks. Missed vehicles and corrected coordinates are entered by hand from a full-frame view with a coordinate grid.
- **Queue:** implausible distance or shape means a box of a size impossible for a car; "low confidence" means conf near the model's threshold; the far range is 200–400 m, where metrics are most sensitive to label errors. Within a frame, crops are ordered from lowest conf.
- **The first 12 frames** were reviewed with DINO threshold 0.25 (195 of 599 boxes rejected) and frozen: they never re-enter the queue. A copy is in `data/review/v1_dino025/`.
- `snapshot.csv` records each frame's boxes at review time. If the boxes of an already-reviewed frame change (e.g. because of a different threshold), the export refuses to run.

### Faster review: kNN hints

To find similar examples we used crop embeddings from YOLO11x. For each disputed box we looked up the nearest already-reviewed crops from other frames (kNN, cosine similarity). If most of them were marked "not a vehicle", the box could be rejected without looking at it. This sped up labeling but risked dropping real vehicles too. So in the validation video (`train_B`) every box rejected by this hint was later reviewed by hand.

Details: the 5 most similar crops are used (YOLO11x embeddings after centering, `vehdet/similar.py`); a box is rejected if the share of vehicles among them is < 0.3. The "Show all" button shows such boxes too.

The threshold was chosen on already-reviewed frames (notebook, 7.3a). It hides ~25% of disputed boxes, of which ~12% are real vehicles, i.e. ~5% of vehicles among disputed boxes are lost. Missing a few vehicles is acceptable for the speed gain. Hints are recorded in `decisions.json` (`hinted`), and the export counts separately how many boxes were rejected by a hint.

In val, the second look covered 408 boxes, and 16 of them were restored as vehicles: the labels the model is selected on must be fully checked by a human.

### Second review of validation

Error analysis of the trained model showed false boxes in the labels, mostly generated by Grounding DINO: roofs, windows, billboards and air conditioners. Some errors came from a flaw in the widget itself: on a narrow screen its right column of crops was cut off. After fixing the widget, all accepted validation boxes in the target distance ranges, including those both models agreed on, were reviewed again. Boxes were selected by distance, not by model detections, which avoided fitting the validation labels to the model's errors.

Numbers: all accepted val boxes in 0–400 m were reviewed — 359, of which 79 (22%) were rejected.

### Stricter review of the test set

In the test set every box was reviewed by hand, including those both models agreed on. Review shortcuts were not used, because these are the ground truth (GT) labels for the metrics. A full-frame view with a grid was added to find missed vehicles that cannot be spotted when reviewing single crops, but this took more time and there was not enough of it to go through every frame, so the test labels may still miss some objects. Duplicates and partial boxes covering a small part of a vehicle were also removed: a box ≥ 70% inside another one, invisible in single crops; 66 removed.

Both pseudo-labeling models struggled with large vehicles shot almost from above (`eval_E`, ~180×380 px). They could miss such objects, outline only part of them, or cut the box at a tile border (DINO). So such vehicles were added by hand and wrong boxes were fixed.

**Ignore zones.** For two ambiguous objects behind bushes, where it was impossible to tell confidently whether they are vehicles, **ignore zones** were created. These areas are not included in the labels as positive objects, and detections inside them count neither as correct detections nor as false positives. Both objects are in `eval_F`: 34 zones in 17 frames (`data/review/eval/ignore_eval.json`).

### What counts as `vehicle`

Any motorized wheeled vehicle, including golf carts and motorcycles. Partly visible vehicles are labeled too: hidden by trees, shade, building roofs or other vehicles — for example, a van with only part of its body visible. Train has few such examples, and they are hard to recognize even for a human, so the model will probably often miss them.

## 3. Labels: quality control

### Label edits (rule 2)

A large share of the errors found were boxes proposed only by Grounding DINO, and some were rejected by kNN hints without visual review. Vehicles missed by both models were not searched for in train, so small and distant objects may be undercounted.

Train + val — 94 frames, eval — 28.

| video | candidates | `both`: accepted | `yolo_only`: accepted / removed | `dino_only`: accepted / removed | of removed — by hint without review | added | fixed | final |
|---|---|---|---|---|---|---|---|---|
| `train_A` | 1124 | 54 | 1 / 0 | 805 / 264 | 98 | 0 | 0 | 860 |
| `train_B` (val) | 1231 | 191 | 13 / 17 | 246 / 752 | 0 (408 reviewed, 16 restored) | 0 | 0 | 450 |
| `train_C` | 602 | 360 | 98 / 21 | 66 / 57 | 22 | 0 | 0 | 524 |
| `train_D` | 1830 | 517 | 244 / 51 | 681 / 337 | 94 | 0 | 0 | 1442 |
| **total** | **4787** | **1122** | **356 / 89** | **1798 / 1410** | **214** | **0** | **0** | **3276** |
| eval (`E` + `F`) | 934 | 473 (9 removed) | 24 / 37 | 164 / 227 | — | 4 | 8 | 665 |

In train + val, 1511 boxes were removed (32%): 1410 of them DINO-only, 12 `both` (only in val, where `both` was reviewed). No boxes were added or fixed in train: the review focused on false boxes, and vehicles missed by both models were not searched for systematically. So the train labels may undercount vehicles no model saw, most likely small and distant ones.

### Train audit after training

Error analysis on val showed that some false detections are rectangular objects: windows, billboards, signs and containers. So we additionally checked whether such objects had been wrongly included in the training labels. The audit found such cases in the training data, among others red curb stripes, road signs against grass and traffic cones.

In `train_A`, `train_C`, `train_D` we reviewed accepted boxes whose 5 most similar crops (kNN, train only) are mostly "not a vehicle" (vehicle share < 0.3). This was done in two rounds (notebook, 7.3c and 7.3d): 105 boxes, then another 149.

**Result: 254 reviewed, 147 not vehicles** (5% of these videos' labels): `both` 23 of 62, `dino_only` 114 of 170, `yolo_only` 10 of 22. Examples: red curb stripes in `train_D` (`both`, accepted without review), road signs against grass in `train_A`, traffic cones in `train_C`. 124 of them are `dino_only` / `yolo_only` accepted during the first review: a human looking at single crops also misses non-vehicles.

This showed that agreement between two models does not guarantee correct labels: both can fail on the same kinds of objects. Some errors also survived the first manual review of single crops. Importantly, the audit was done after training: the fixes were not applied to `data/labels` and did not affect the training results. The audit decisions are stored separately in `decisions.json` (key `susp_reviewed`).

The sample of kNN-suspicious boxes is biased, so it cannot be used to estimate error rates. The next subsection does that.

### When to auto-accept boxes: when two models' agreement can be trusted

A further analysis of val and eval labels showed that a joint YOLO + Grounding DINO decision can be trusted only when DINO is confident enough. With lower DINO confidence, especially for large boxes, both models often failed on the same rectangular objects. So for future labeling, `both` boxes with low DINO confidence should be reviewed, and boxes proposed by a single model should always be checked by hand. Full manual review remains the most reliable option for eval.

Computed only where a human saw every box: val (all accepted 0–400 m boxes reviewed twice) and eval (everything reviewed). 2068 boxes in total, notebook 7.5.

| box source | boxes | not a vehicle | conclusion |
|---|---|---|---|
| `both`, DINO conf ≥ 0.4 | 579 | 4 (0.7%) | can be accepted without review (89% of all `both`) |
| `both`, DINO conf < 0.4 | 73 | 16 (22%) | review |
| `dino_only`, conf ≥ 0.5 | 88 | 7 (8%) | review |
| `dino_only`, conf < 0.5 | 1269 | 944 (74%) | review; most are not vehicles |
| `yolo_only` | 59 | 24 (41%) | review |

Both models fail together on the same rectangular objects (roofs, windows, billboards, curbs), and then DINO is unsure: of the 23 rejected `both` boxes in train, 21 had DINO conf < 0.4.

**Size matters too, contrary to expectation:** the larger the box, the more often it is not a vehicle. `both` boxes < 100 px are wrong in 1% of cases, ≥ 100 px in 18%, and with DINO < 0.4 in 52%.

Share of "not a vehicle" by box size (longer side):

| source | < 20 px | 20–30 | 30–50 | 50–100 | 100–200 | ≥ 200 px |
|---|---|---|---|---|---|---|
| `both` | 1% | 0% | 1% | 3% | 16% | 20% |
| `dino_only` | 29% | 58% | 76% | 87% | 95% | 94% |
| `yolo_only` | 0 of 4 | 0 of 3 | 25% | 43% | 43% | 57% |

`both`, size × DINO conf:

| size | DINO < 0.4 | DINO ≥ 0.4 |
|---|---|---|
| < 30 px | 0 of 13 | 2 of 271 (1%) |
| 30–100 px | 4 of 37 (11%) | 1 of 257 (0.4%) |
| ≥ 100 px | 12 of 23 (52%) | 1 of 51 (2%) |

Part of the size effect is the scene: large boxes are mostly in val (suburbs with houses).

**Auto-accept thresholds for `both`.** There are 43 known `both` errors (20 in val + eval, 23 from the train audit). The highest conf among them: DINO 0.53, YOLO 0.64.

| `both` auto-accept rule | auto-accepted (val + eval) | errors among accepted | to review in train |
|---|---|---|---|
| DINO ≥ 0.4 | 89% | 4 of 579 (0.7%) | ~390 of 931 |
| DINO ≥ 0.5 | 63% | 1 of 410 | ~630 of 931 |
| DINO ≥ 0.55 or YOLO ≥ 0.65 | 53% | 0 (and 0 in the train audit) | ~450 of 931 |
| DINO ≥ 0.55 only | 44% | 0 | ~700 of 931 |

Going from "DINO ≥ 0.4" to the zero-error rule costs another 232 reviews on val + eval for 4 errors, about one per 58 reviews. "Zero errors" means zero among the known ones: the thresholds sit just above the highest values found, and another scene may have an error at DINO 0.56.

**Conclusions for future labeling:**
- Review `both` only with DINO < 0.4: that is 11% of `both`, and it finds 16 of 20 errors. Adding "≥ 30 px" would save another 13 reviews (among `both` < 30 px with DINO < 0.4 there are 0 errors of 13), but we leave it out for simplicity.
- For train, DINO ≥ 0.4 is a reasonable compromise; for eval labels, full review.
- Always review single-model boxes. Exception: `dino_only` ≥ 100 px can be rejected without review (95% are not vehicles; 5% of such vehicles are lost).
- We, however, accepted all `both` without review. In train there are still ~350 unreviewed ones with DINO < 0.4 (241 of them ≥ 100 px, mostly `train_D`), with 75–140 non-vehicles expected among them.

The post-training train audit found label errors that, for lack of time, were not fixed in the set used to train the model. This may have affected the metrics. So the first next step should be fixing the labels, retraining the model and recomputing the metrics.

### Ideas on review prioritization and active learning

**Used now, without our own model:**
- disagreement between two models (`yolo_only` / `dino_only`) — query-by-committee with two members;
- distance and shape anomalies;
- uncertainty: conf near the threshold;
- higher priority for the 200–400 m range.

**After a first small model:**
- cross-validation by video: train on three train videos, run on the fourth; boxes where the model confidently disagrees with the labels (high-conf FP, FN) go first in the queue;
- iterate "fix → retrain → take the largest disagreements again" until new fixes barely change the metrics on the held-out video.

**After densifying frames:**
- temporal consistency: a vehicle on frames t−1 and t+1 but not on t → likely FN; a box that appears on one frame and disappears → likely FP;
- tracking of pseudo-labels (e.g. ByteTrack): one decision per track instead of per frame;
- pick new frames not uniformly, but where the models disagree most or the scene changes.

All of this is for train only (rule 1). Eval is labeled with the same tools (YOLO + DINO + manual review), but without the model we train.

## 4. Training

### Candidates

We tried two compact YOLO26-based architectures, both without the P5 output level: detection only on levels P3 + P4 (stride 8 and 16), because P5 (stride 32) is hardly needed for 10–60 px vehicles. The main idea of `slim` is to shrink the network width uniformly to get a lighter and potentially faster model. `trunc` instead keeps the early YOLO26 layers with COCO weights, but uses a simplified head and neck.

| | `slim` ([yaml](models/vehdet_slim.yaml)) | `trunc` ([yaml](models/vehdet_trunc.yaml), chosen) |
|---|---|---|
| Idea | yolo26n scaled down uniformly | yolo26n truncated at P4 |
| Changes vs yolo26n | width 0.25 → 0.125 (half the channels), P5 output removed | layers 0–6 as in yolo26n, P5 removed entirely, light neck P4 → P3 → P4 |
| Start | from scratch | layers 0–6 from COCO (`yolo26n.pt`, 58% of parameters), the rest from scratch |
| **Deployed parameters** (after `fuse`) | **438,894** | **488,882** |
| Parameters during training | 467,908 | 534,324 |
| GFLOPs per 640 tile | 1.3 | 3.3 |

Both models fit the parameter limit. Deployed parameters are counted the way ultralytics prepares a model for export (`fuse`): the one2many branch, needed only during training, is removed, and BatchNorm is folded into the convolutions. For comparison: one-class yolo26n has 2.5M.

### Why YOLO26 and not YOLO11

- **No NMS on the board.** YOLO11 outputs a cloud of boxes around each vehicle, and duplicates are removed by NMS (non-maximum suppression) — separate code after the network. It has to be implemented by hand or baked into the graph at export; its runtime grows with the number of boxes (dense highway); it has its own IoU threshold that can "eat" one of two neighboring vehicles; and it is often not supported by the board's neural processor (NPU), so it falls back to the CPU. YOLO26 outputs one box per vehicle directly: after the network only the conf threshold remains.
- **Smaller head.** `reg_max=1` (direct box regression instead of DFL) is the default and removes a third of the head's parameters, with no limit on box size.
- **The cost is harder training.** During training there are two heads: one2many (up to 10 predictions per vehicle, rich signal, learns fast) and one2one (exactly one prediction, the one deployed). The loss weight shifts linearly from one2many (0.8 → 0.1) to one2one (0.2 → 0.9) on a schedule tied to `epochs`. So the number of epochs is fixed in advance, early stopping is off (`patience=0`), and val metrics mid-training are underestimated.

> **Note (added in version 3).** In the ultralytics version used (8.4.215), inference goes through the one2many head with NMS (IoU 0.7) unless the one2one head is requested explicitly; `end2end: True` in the model config does not request it. So:
> - all version 1 and 2 metrics in this report were computed with the one2many head and NMS;
> - `fuse` removes the one2one branch, not the one2many one. The parameter count stays the same, 488,882, because the two branches have the same structure.
>
> The NMS-free one2one head is trained but not yet evaluated. Its scores are lower (0.28 vs 0.48 for the same box on a test tile), so it needs its own threshold chosen on val. See [README, version 3](README.md#version-3-inference-on-the-board).

### Why a small architecture rather than pruning a large one

To fit under 500k, about 80% of yolo26n's parameters (2.57M) would have to go. An experiment from a computer vision course (YOLO26s fine-tuned on VisDrone; this dataset is not used in our training) shows that heavy pruning loses to a small architecture of the same cost:

| model (from the course) | parameters | GMACs | epochs | mAP50-95 |
|---|---|---|---|---|
| YOLO26s, baseline | 9.96M | 11.2 | 12 | 0.207 |
| YOLO26s, −69% channels (MACs as yolo26n) | 2.82M | 3.0 | 50 fine-tuning | 0.097 (47% of baseline) |
| yolo26n from COCO weights, trained normally | 2.54M | 2.9 | 60 | **0.166** |

mAP50-95 is average precision averaged over IoU thresholds 0.5–0.95; MACs are multiply-accumulate operations. The same experiments showed that the high-resolution layers (P2/P3) are the most sensitive to pruning and P5 the least. That is why `trunc` drops P5 and takes exactly the early layers from COCO.

### Training settings

- **640 × 640 tiles from full resolution**, 0.2 overlap. A box goes into a tile if ≥ 40% of its area is visible. 30% of empty tiles are kept as background. In total 1071 train tiles, 534 val.
- **Split by video:** train = `train_A`, `train_C`, `train_D`; val = `train_B`.
- **30 epochs**, the same settings for both candidates.
- **Augmentations** — online, a new random variant every epoch:
  - `flipud=0.5` — vertical flip: in top-down footage there is no "up", so vehicle orientation is arbitrary;
  - `scale=0.25` — random scale 0.75–1.25 instead of the default 0.5–1.5, so distant 10 px vehicles do not shrink to 5 px, smaller than the detector's finest cell (8 px). The downside: zoom-in is limited too, so almost no examples of large, close vehicles were added (see section 6, `eval_E`);
  - **mosaic** (ultralytics default): 4 random tiles stitched into a 2 × 2 grid for every sample (`mosaic=1.0`) — more scenes and more vehicles cut by the edge in one sample; switched off for the last 10 epochs (`close_mosaic=10`) so the model finishes on plain tiles, as at detection time. The chosen best.pt (epoch 16) was still trained with mosaic.
- **CPU time:** slim 1 h 55 min, trunc 2 h 46 min.

### Selection on val

Training ran for a fixed number of epochs with the same settings for both candidates. The `best.pt` checkpoint and the `conf = 0.35` threshold were chosen by maximum F1 on val (`train_B`) over 0–400 m. `slim` needs less compute, but training from scratch on three training scenes did not generalize well enough: its val metrics were much worse. So `trunc`, which did better thanks to pretrained features, was chosen for evaluation.

Selection uses the same task metrics as eval (section 5): the detector on full `train_B` frames in 640 tiles, 32 frames, 450 vehicles.

On val tiles, `slim` mAP50 (average precision at IoU ≥ 0.5) ≈ 0.02 vs 0.22 for `trunc`.

| conf 0.35, val | detection rate 0–200 m | detection rate 200–400 m | precision 0–200 m | precision 200–400 m | max F1, 0–400 m |
|---|---|---|---|---|---|
| `slim` | 0.01 | 0.00 | 0.02 | — | 0.06 |
| **`trunc`** | **0.12** | **0.41** | **0.18** | **0.53** | **0.35** |

`slim` did not meet expectations on quality in this experiment, but remains a promising direction: its lower compute may be useful on the board after better training or architecture changes (see What next).

**Conf threshold = 0.35, checkpoint best.pt (epoch 16).** The criterion is maximum F1 (harmonic mean of detection rate and precision) over 0–400 m together, since the task values detection rate and precision with no priority of one over the other. The threshold was chosen on the final val labels; before the second val review the maximum was at 0.30 with almost the same F1. last.pt (epoch 30) has a lower F1 (0.31).

<img src="docs/conf_sweep_val.png" alt="Choosing the conf threshold on val: detection rate, precision, F1 and false boxes per frame vs conf" width="560">

## 5. Eval setup

- **Model, threshold and checkpoint are fixed on val**; nothing is chosen on eval (rule 1).
- **The detector runs on full frames in 640 tiles**, as on the board; duplicates from overlapping tiles are merged.
- **Ambiguous objects are ignore zones** (section 2).
- **Everything is computed separately for each video and range**, with 95% confidence intervals. Definitions are in the docstring of [vehdet/evaluate.py](vehdet/evaluate.py).

| metric | how it is computed |
|---|---|
| detection rate | found vehicles / all vehicles in the range. A vehicle is found if a box is matched to it with IoU ≥ 0.3 (0.3 because for 10–30 px boxes a few pixels of shift lower IoU sharply). Vehicle–box pairs are one-to-one with the maximum total IoU per frame (Hungarian algorithm), so in dense traffic a box cannot "take" a neighboring vehicle. The range is set by the size of the labeled vehicle. |
| precision | correct boxes (matched to a vehicle as in detection rate) / all model boxes in the range. The range is set by the size of the model box: a false positive lands where it "looks like" a vehicle at that distance. |
| false alarms / min (FA/min) | false positives (FP — boxes with no vehicle; every box on every frame) / (frames × step / 60), i.e. per minute when the detector runs once per sampling step (3 s here). |
| time to first detection (TTFD) | labeled vehicles are linked into tracks across frames: a box continues a track if its center, after correcting for camera motion (phase correlation between frames), moved by no more than 1.5 box sizes; otherwise a new track starts. Per track — time from first appearance to first detection; the track's range is taken at first appearance. Median and maximum over found tracks, plus the number never found. Resolution = frame step (3 s). |

**Confidence intervals.**
- For detection rate and precision — the Wilson interval. It is valid with few vehicles and with proportions near 0 or 1, where the plain "± 1.96 σ" goes outside [0, 1].
- For FA/min — the exact Poisson interval (Garwood's method, 1936: bounds from χ² quantiles). False positives are a count of events, and there can be few of them (in `eval_F` — 1 and 5 false boxes); then the normal approximation k ± 1.96·√k gives a negative lower bound, while the exact interval is valid for any count, even zero.

**The task's FA/min formula** (FP × 60 / N_frames) matches ours at a 1 s step (val). On eval the step is 3 s, and the task formula gives a value three times higher. Both are written to `runs/trunc/eval_metrics.csv` (column `fa_task_formula`).

**TTFD is unreliable in our measurement, although the metric matters.** At a 3 s step a vehicle on the highway travels ~80 m between frames, i.e. dozens of its own lengths, so tracks break: half are a single frame. This was checked in the code (an unmatched box always starts a new track) and visually on 8 random single-frame tracks: the vehicle is still in the frame but moved more than 10 of its lengths. There was no time for one-second frames: Grounding DINO pseudo-labeling on CPU takes ~3 min per 4K frame, and every eval frame is also reviewed by hand.

## 6. Results

Model `trunc`, best.pt, conf 0.35, full eval frames in 640 tiles, single pass. In brackets — 95% intervals.

| video | range | vehicles | detection rate | precision | false alarms / min | vehicles found at least once (tracks) | TTFD median / max |
|---|---|---|---|---|---|---|---|
| `eval_E` | 0–200 m | 29 | 0.17 [0.08, 0.35] | 0.08 [0.04, 0.18] | 100 [75, 130] | 5 of 15 | 0 / 0 s |
| `eval_E` | 200–400 m | 0 | — | 0 of 20 boxes | 36 [22, 56] | — | — |
| `eval_F` | 0–200 m | 105 | 0.77 [0.68, 0.84] | 0.94 [0.87, 0.97] | 5.9 [1.9, 13.7] | 45 of 52 | 0 / 15 s |
| `eval_F` | 200–400 m | 123 | 0.82 [0.74, 0.88] | 0.99 [0.95, 1.00] | 1.2 [0.0, 6.6] | 41 of 45 | 0 / 3 s |

- **FA/min by the task formula** (FP × 60 / N_frames): `eval_E` 300 / 109, `eval_F` 17.6 / 3.5 (0–200 / 200–400 m).
- **mAP@0.5** (both ranges together): `eval_F` 0.73 (0–200 m 0.69, 200–400 m 0.69), `eval_E` 0.02; on val 0.25.
- **Frames with predictions and ground truth** (green — found, red — false positive, yellow — missed vehicle, gray — ignore zone):

  [eval_E](docs/eval_frames_eval_E_0009.00s.jpg) · [eval_F](docs/eval_frames_eval_F_0015.00s.jpg)

- **Detector video:** [docs/eval_detector.mp4](docs/eval_detector.mp4) — 15 s of each eval clip, every 5th frame (6 fps), downscaled to 1080 px for viewing (detection runs on the full frame). Box color is the distance range by box size. The two-pass version (experiment below): [docs/eval_detector_twopass.mp4](docs/eval_detector_twopass.mp4).

### Analysis

**Highway (`eval_F`) — good in both ranges:** 77–82% of vehicles are found with almost no false positives. The scene is close to train (`train_C`, `train_D`: roads seen at an angle from above).

**`eval_E` — a failure due to scale.** Shot straight down from 30–40 m: 72% of vehicles are larger than 300 px, vs 3% in train and none in val, so selection on val could not see this. It is not about cutting into tiles: of the vehicles lying entirely within one tile, 4 of 16 were found. Without P5 and without such examples, the model sees a large vehicle in pieces: 26 of the 83 false boxes lie inside a real vehicle. The other false boxes are poles, signs, manhole covers and speed bumps on a bright street unlike anything in train.

| vehicle size in frame, % of boxes | < 50 px | 50–100 | 100–200 | 200–300 | > 300 px |
|---|---|---|---|---|---|
| train (`A`, `C`, `D`) | 43 | 23 | 24 | 6 | 3 |
| val (`B`) | 72 | 24 | 4 | 0 | 0 |
| `eval_E` | 0 | 0 | 7 | 21 | 72 |
| `eval_F` | 81 | 11 | 5 | 2 | 2 |

**False boxes on val are rectangular objects** (windows, billboards, signs, containers), and the `eval_E` video also shows road signs. This led to the train label audit (section 3): we had taught the model some of these objects as vehicles ourselves.

**Post-eval experiment — two passes.** This is not the main result, because the idea came from analyzing eval errors:
- One more pass of the same detector over the frame downscaled by half: +8 tiles to the 32, ≈ +25% compute.
- From the second pass only boxes ≥ 200 px are taken, and first-pass pieces inside them are removed (`evaluate.combine_passes`); same conf.
- Parameters were fixed in advance and checked on val, without eval. Val has no vehicles > 200 px, so the check was only that small and distant vehicles are not hurt: F1 0.348 → 0.343.
- One run on eval:
  - `eval_E` 0–200 m: detection rate 0.17 → **0.72** [0.54, 0.85], precision 0.08 → 0.34;
  - `eval_F` 0–200 m: 0.77 → **0.87**, precision 0.94 → 0.99;
  - 200–400 m unchanged (`runs/trunc/eval_metrics_twopass.csv`).

**Val is weaker than `eval_F`.** On val (`train_B`, suburbs at an angle) detection rate is 0.12 / 0.41: the difference between scenes is larger than between ranges. The metrics describe these specific scenes, not quality in general.

**TTFD.** Found tracks are mostly found on the very first frame (median 0 s at a 3 s step); the longest wait is 15 s. But tracks often break (section 5), so TTFD is most likely underestimated and the track count overestimated.

**The first run** (`runs/trunc/eval_metrics_run1.csv`) was computed before fixing 11 label defects in `eval_E` / `eval_F` found during error analysis: vehicles cut by a DINO tile border, a 1 px strip, a billboard, two houses. The model and threshold did not change. `eval_F` barely changed, while `eval_E` 0–200 m detection rate dropped from 0.22 to 0.17: earlier, vehicle pieces in the labels matched vehicle pieces in the predictions.

## 7. Version 2: training labels without manual review

Done after submission. In version 1 every training box was reviewed by hand (sections 2–3), and that took most of the time. Version 2 checks whether this review can be replaced by an automatic teacher. The training clips (`train_A`, `train_C`, `train_D`) are labeled with no human decisions. The student is the same `trunc` model with the same training settings, so any difference comes from the labels. **Answer: on eval the student is on par with version 1, not better.** Every step is in the notebook, section 10; a summary of all measurements, including rejected variants, is in [docs/experiments/track_assisted_labeling.md](docs/experiments/track_assisted_labeling.md) (full notes in Ukrainian).

### Manual labeling: version 1 vs version 2

| | version 1 | version 2 |
|---|---|---|
| training clips (`train_A`, `train_C`, `train_D`) | a human reviewed crops of YOLO11x and Grounding DINO candidates: `both` accepted automatically, the rest by hand; disputed boxes could be rejected on a kNN hint (YOLO11x embeddings); audit after training (sections 2–3) | no manual labeling: the teacher only |
| val (`train_B`) | the same crops; boxes rejected by the hint and all accepted boxes in 0–400 m reviewed again (GT v1, 450 boxes) | full review of the frames, GT v2 (below) |
| eval | every box by hand, missed vehicles searched on the full frame | unchanged |

**How GT v2 was made.** The version 1 labels were not re-checked box by box: the task was to find what is missing or wrong. The tool (`scripts/exp_relabel.py`) splits a 4K frame into 4 × 3 overlapping tiles and zooms each to the screen, with the GT v1 boxes drawn on top. A human adds missed vehicles, fixes boxes, removes non-vehicles and duplicates (duplicates are highlighted), and marks ambiguous objects as ignore zones. The tool remembers the decisions and carries them to the next frames with camera motion compensated, so static ambiguous objects (roofs, parking lots) don't have to be decided on every frame again. No kNN hints are used. Result: of the 450 GT v1 boxes, 37 non-vehicles and 3 duplicates removed, 30 turned ambiguous, 27 missed vehicles added, 10 boxes fixed → **407 vehicles and 33 ignore zones** on the same 32 frames. GT v1 is unchanged: the version 1 model and threshold were chosen on it.

**What the human labels do in version 2.** Val sets the checkpoint and the threshold, as in version 1, fits the car score weights, and every teacher change was checked on it. Eval only gives metrics. So "without manual review" applies to the training clips: human decisions in version 2 are on the 32 val frames only, in version 1 on every train and val frame. Version 1 was not labeled from scratch either: a human reviewed model candidates.

### Teacher

Candidates are the same YOLO11x and Grounding DINO boxes as in version 1 (section 2), on the same key frames.
1. **Anchors** — `both` boxes with DINO confidence ≥ 0.4. If the camera barely moves (median shift < 5 px per second; of our clips only `train_A`), a candidate with ≥ 10% moving pixels (three-frame difference, Δ = 1/6 s) is also an anchor.
2. **Tracks** grow from anchors forward and backward in time, with camera motion compensated and DINOv2 crop similarity (a self-supervised model from Meta; unlike the Grounding DINO detector, it finds nothing in the frame and only gives an appearance feature vector of a crop); weak `dino_only` boxes join only when very close. Boxes on anchored tracks become vehicle labels.
3. **Car score** — logistic regression on Grounding DINO confidence, log box size and "carness": DINOv2 similarity of the crop to anchors from other frames, minus the median over the clip's anchors (so the scale does not depend on how many anchors a clip has). The weights are fitted on val.
4. **Promoting unanchored tracks:** a track without an anchor, with ≥ 3 boxes and a mean car score ≥ 0.7, also becomes labels.
5. **Grey ignore zones** — all other candidates. On the training tiles they are painted grey (114, the letterbox fill), so the model is neither rewarded nor penalized there. Without them, every vehicle the teacher was unsure about would become background.

### Rounds

Each round changes only the teacher; the student and its settings stay the same. Teacher on val — precision / recall against GT v2; student — F1 for 0–400 m, one pass, threshold chosen on val.

| round | teacher change | labels A + C + D | teacher on val | F1 eval | F1 `eval_F` | `eval_F` > 400 m found (of 408) |
|---|---|---|---|---|---|---|
| version 1 | manual review | 2826 | — | 0.716 | 0.875 | 231 |
| 1 | anchors, tracks, grey zones | 1242 | 0.92 / 0.64 | 0.651 | 0.739 | 1 |
| 2 | carness normalization, promoting unanchored tracks | 1461 | 0.92 / 0.74 | 0.698 | 0.813 | 10 |
| 3 | motion anchors (`train_A`) | 2111 | 0.92 / 0.74 | **0.785** | 0.864 | 95 |

- **More labels at the same precision.** Motion anchors raised `train_A` from 185 to 835 labels: small moving vehicles that the two models had seen only weakly. Caveat: round 3 is invisible on val (the `train_B` camera moves, so the B labels are the same as in round 2; for reference, against the version 1 labels on `train_A` — precision 0.91, recall 0.21 → 0.89), and the round 3 student's gain on eval came largely from the epoch choice (below). The link "more labels → better student" is cleaner between rounds 1 and 2.
- **Rejected:** (a) the round 3 student as the second model instead of YOLO11x — the teacher on val gets worse (precision / recall 0.81 / 0.40): on its own training clips the student confirms its own labels; (b) YOLO11x or the student — more anchors, but precision drops to 0.83.

### Result: version 2 = the round 3 student

Round 3 is the last planned round; on val its student is not better than the round 2 student (F1 0.360 vs 0.380, within noise), and the eval results of the rounds were already known at the time of the choice (section 9). `trunc`, `best.pt` (epoch 24 of 30, chosen on val), conf 0.45 (maximum F1 on val), full eval frames in 640 tiles, single pass. Same format as section 6; in brackets — 95% intervals.

| video | range | vehicles | detection rate | precision | false alarms / min | vehicles found at least once (tracks) | TTFD median / max |
|---|---|---|---|---|---|---|---|
| `eval_E` | 0–200 m | 29 | 0.52 [0.34, 0.69] | 0.31 [0.20, 0.45] | 60 [41, 84] | 9 of 15 | 0 / 6 s |
| `eval_E` | 200–400 m | 0 | — | 0 of 4 boxes | 7.3 [2.0, 18.6] | — | — |
| `eval_F` | 0–200 m | 105 | 0.81 [0.72, 0.87] | 0.91 [0.83, 0.95] | 9.4 [4.1, 18.5] | 47 of 52 | 0 / 15 s |
| `eval_F` | 200–400 m | 123 | 0.78 [0.70, 0.84] | 0.98 [0.93, 0.99] | 2.4 [0.3, 8.5] | 40 of 45 | 0 / 3 s |

- **FA/min by the task formula:** `eval_E` 180 / 22, `eval_F` 28 / 7.1 (0–200 / 200–400 m).
- **mAP@0.5** (0–400 m): all eval 0.71 vs 0.62 for version 1; `eval_F` 0.78 vs 0.73.
- **Beyond 400 m** (`eval_F`): 95 of 408 vehicles vs 231, but precision 0.98 vs 0.87 (false alarms / min 2.4 vs 39).
- **Video:** [docs/eval_detector_v2.mp4](docs/eval_detector_v2.mp4); two passes — [docs/eval_detector_v2_twopass.mp4](docs/eval_detector_v2_twopass.mp4); frames with predictions and ground truth — [eval_E](docs/eval_frames_eval_E_0009.00s_v2.jpg), [eval_F](docs/eval_frames_eval_F_0015.00s_v2.jpg).

Comparison with version 1, F1 for 0–400 m (in brackets — 95% interval of the difference, bootstrap over frames, 2000 resamples):

| video | pass | version 1 | version 2 | v2 − v1 |
|---|---|---|---|---|
| `eval_E` | one | 0.09 | 0.37 | +0.28 [0.18, 0.38] |
| `eval_E` | two | 0.38 | 0.65 | +0.27 [0.13, 0.42] |
| `eval_F` | one | 0.875 | 0.864 | −0.011 [−0.034, 0.012] |
| `eval_F` | two | 0.910 | 0.884 | −0.026 [−0.045, −0.011] |
| all | one | 0.716 | 0.785 | +0.069 [0.022, 0.124] |
| all | two | 0.802 | 0.847 | +0.045 [−0.007, 0.111] |

### Why `eval_E` jumped: checkpoint selection, not labels

- **Not the labels.** Rounds 2 and 3 differ only in small boxes on `train_A` (< 80 px), while `eval_E` vehicles are large (median 372 px). **Not the threshold** either: at the same conf 0.25, `eval_E` recall is 0.28 for version 1 and 0.83 for version 2.
- **The last weights** (epoch 30) of every model see `eval_E` vehicles: recall at conf 0.25 is 0.83–0.90 for version 1 and all rounds. `best.pt` is chosen on val, which has no large vehicles: version 1 got epoch 16, version 2 epoch 24. Only version 2's epoch falls into the last 10 epochs, where mosaic is off (`close_mosaic: 10`) and the model sees vehicles whole, not cut by mosaic tiles.
- **Every epoch saved.** Both models were retrained saving every epoch; training reproduced exactly. With mosaic, `eval_E` recall of version 2 jumps from epoch to epoch (0.24–0.86 at conf 0.25); without mosaic it is stable (0.76–0.86). On val F1 is almost flat from epoch 4 (0.35–0.38), so choosing between neighboring epochs on val is essentially random.
- **The same rule for both models** — best val fitness among epochs 21–30 (no mosaic): version 2 keeps epoch 24, version 1 gets epoch 26. Difference v2 − v1: all eval +0.024 [−0.005, 0.056]; `eval_E` +0.08 [−0.02, 0.16] with one pass and +0.12 [0.05, 0.20] with two; `eval_F` −0.011 [−0.033, 0.010] and −0.019 [−0.035, −0.003].
- **Weights averaged over epochs 21–30** (no epoch choice at all) gave nothing for version 2: within noise of epoch 24. With averaging for both models the differences vanish: all eval −0.006 [−0.031, 0.021], `eval_F` −0.013 / −0.003 (one / two passes).
- The epoch rule was suggested by `eval_E`, so these comparisons are experiments, not the main result.

### Conclusion

- **Without manual review of the training labels, the detector is on par with version 1.** On the main clip `eval_F` the difference is within noise or small (−0.01…−0.03 F1); the `eval_E` gain comes mostly from checkpoint selection.
- **Cost.** Candidates are the same as in version 1 (YOLO11x + Grounding DINO); the teacher itself takes about a minute with cached DINOv2 embeddings. Hours of review of training boxes are gone; val still needs human labels, as in version 1.
- **Weak spots:** fewer vehicles beyond 400 m (95 vs 231 of 408), and val cannot choose a checkpoint for scenes unlike it (no large vehicles).

## 8. What next

- **Raise the teacher's recall.** On val it is 0.74; the student finds 95 far vehicles (> 400 m, `eval_F`) vs 231 in version 1. In particular: motion anchors with camera motion compensated (now only for a static camera, i.e. only `train_A`) and a val clip on which they can be measured.
- **Per-track review on top of version 2:** one human decision per doubtful track instead of one per box — only for unanchored tracks where the teacher is unsure. Worth it if it gives a visible gain on val.
- **Zoom-in scale augmentation.** The root of the `eval_E` failure is too few large vehicles in training (72% of `eval_E` vehicles are larger than 300 px, 3% in train). Zoom-in-only scale (e.g. 1.0–2.0 instead of the symmetric 0.75–1.25; needs a custom augmentation in ultralytics), so the model sees large vehicles without shrinking small ones. Compare with `scale=0.5` on val. Gains are expected on close scenes, risks on distant ones.
- **Make checkpoint selection stable.** Version 2 showed that val (one scene without large vehicles) cannot tell neighboring epochs apart: val F1 is flat from epoch 4, while on eval the epochs differ more than the versions do (section 7). Options: rotate the val video (leave-one-video-out) — four trainings with a different held-out video will show whether the choice of model, epochs and threshold is stable (~16–20 h on CPU, ~1 h on GPU); or a rule fixed in advance, e.g. averaging the weights of the no-mosaic epochs.
- **More eval scenes and several seeds.** The 200–400 m range is represented by one video (`eval_F`), 0–200 m by two very different scenes; eval describes them, not quality in general. For a reliable estimate — 5–10 clips per range, and for reliable TTFD — labeled frames every second. **Several trainings with different seeds:** each model is now trained once, and the ±2 F1 point difference between the versions (+0.024 with the same epoch rule, −0.006 with averaged weights) is within noise that the frame bootstrap does not capture.
- **Confirm two passes properly:** add a close top-down scene to train/val, choose the scale and size threshold on val, and check on a new eval clip. An alternative or complement is bringing back a light P5.
- **Version 1: retrain on the corrected labels.** Export the audit decisions (−147 non-vehicles), review ~350 train `both` boxes with DINO conf < 0.4, retrain `trunc` with the same settings, choose the threshold on val again and measure eval once. Plus hard negative mining: instead of random background tiles, tiles with the model's false boxes on train (signs, windows, curbs).
- **Version 1: search for missed vehicles in the train labels** (0 added so far): the grid view is already in the widget; there was no time to go through it.
- **Slim without the P5 branch on more data.** `slim` still has a P5 branch in the backbone — 57% of its parameters, though small vehicles hardly need it. Without it, with the parameters moved to P2–P4, on more scenes and with stronger augmentations. Slim was rejected for the current data, not as an approach: it is 2.5 times cheaper than `trunc`, which matters on the board.
- **Backbone with ImageNet weights** — a separate candidate alongside slim without P5 (the task allows general ImageNet weights; on small data transferred weights often help). Light timm backbones up to stride 16 only (levels P3 + P4, as in `trunc`): MobileNetV3-small ×0.5 — 272k parameters, LCNet ×0.5 — 271k, MobileNetV4-conv-small ×0.5 — 341k, MobileNetV3-small ×0.75 — 573k (already too many). With the YOLO26 neck and head (~150–200k), the ×0.5 variants fit under 500k. Requires wrapping the timm backbone as an ultralytics module or a custom trainer.
- **Light structured pruning** — if more headroom in parameters or speed on the board is needed. In the same course's experiments (on VisDrone), −30% channels with P2/P3 kept gave almost no loss (99% of mAP after 12 epochs of fine-tuning). Requires Torch-Pruning, replacing `chunk` in C3k2, and a trainer that does not rebuild the model from yaml.

## 9. What we decided not to do

- **Distillation** (teacher — a larger model fine-tuned on our data). In the same course, yolo26n with a yolo26s or yolo26m teacher did not beat normal training: mAP50-95 0.129 vs 0.136 at 12 epochs (3 runs) and 0.160–0.165 vs 0.166 at 60 epochs.
- **Smoothing detections with a tracker.** A tracker links boxes across neighboring frames, filters out one-off detections and fills in gaps — on the board this reduces false positives. But we measure the detector itself: a tracker would improve the numbers and hide the model's weaknesses. Also, at the 3 s eval step tracks break anyway, so smoothing cannot be tuned or evaluated honestly.
- **Denser eval frames** — because every eval frame is fully reviewed by hand, and DINO pseudo-labeling on CPU takes ~3 min per 4K frame. The cost is 3 s TTFD resolution and broken tracks.
- **Retraining on the corrected labels.** The new model would have to be selected on val again and measured on eval again. It is the first item in What next.
- **Manual labeling from scratch.** Rule 2: labeling starts from model output; a human only corrects it.
- **Any choice on eval.** That is why two passes are only a labeled experiment, not the main result. Caveat for version 2: round 3 was not chosen on val (on val the round 2 student had F1 0.380 vs 0.360, within noise) but as the last planned round, when the eval results of the rounds were already known; so the choice of round is not fully independent of eval (section 7).

## 10. Use of AI

The package and script code, the error analysis and text drafts were done together with Claude (Anthropic) in VS Code. Mine: the problem framing; the choice of research directions (what to try next, including track-based labeling and the teacher–student approach in version 2); decisions based on the data and error analysis (what to keep, what to drop, which model and threshold to choose); manual labeling.

## 11. Where things are

| what | where |
|---|---|
| Every step with output | [vehicle_det.ipynb](vehicle_det.ipynb): 1–2 videos and frames, 3–6 pseudo-labels and distance, 7 label review, 8 detector and selection on val, 9 eval, 10 version 2 |
| Code | [vehdet/](vehdet/) (pipeline), [scripts/](scripts/) (long steps from the terminal) |
| Model configs | [models/vehdet_slim.yaml](models/vehdet_slim.yaml), [models/vehdet_trunc.yaml](models/vehdet_trunc.yaml), `trunc` starting weights — `models/vehdet_trunc_init.pt` |
| Weights of the chosen model | `runs/trunc/weights/best.pt` |
| Reviewed labels | `data/labels/` (train + val), `data/labels_eval/` (eval) |
| Raw pseudo-label boxes | `data/pseudo/`, `data/pseudo_eval/` |
| Review decisions | `data/review/boxes/decisions.json`, `data/review/eval/decisions.json`, `manual_eval.json`, `ignore_eval.json` |
| Metrics and predictions | `runs/trunc/eval_metrics.csv`, `eval_metrics_twopass.csv`, `eval_metrics_run1.csv`, `eval_preds.csv`, `val_preds.csv` |
| Threshold selection | `docs/conf_sweep_val.csv`, `docs/conf_sweep_val.png` |
| Eval frames and video | `docs/eval_frames_*.jpg`, `docs/eval_detector*.mp4` |
| Version 2 | weights and metrics — `runs/v2/` (`best.pt`, `eval_metrics*.csv`, `ci_f1*.csv`); teacher labels — `data/labels_auto/`; val GT v2 — `data/labels_v2/`; experiment scripts — `scripts/exp_*.py`; notes — [docs/experiments/track_assisted_labeling.md](docs/experiments/track_assisted_labeling.md) (summary; full notes in Ukrainian) |
| Run logs | `logs/` |
