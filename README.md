# Drone vehicle detector

**English** · [Українська](README.uk.md)

> **Two versions.** Version 1 is the submitted one (tag [`submission-v1`](https://github.com/VlasenkoDmytro/drone-vehicle-detector/tree/submission-v1)): its training labels were reviewed by hand. Version 2 was done after submission: the same detector trained on labels from an automatic teacher, with no manual review of the training clips — see [Version 2](#version-2-training-labels-without-manual-review). The sections before it describe version 1.

A vehicle detector (one class, `vehicle`, < 500k parameters) for drone video, with metrics reported separately for the 0–200 m and 200–400 m distance ranges. Every step is in the notebook [vehicle_det.ipynb](vehicle_det.ipynb); the code is in the [vehdet/](vehdet/) package. A detailed description of all steps, tables and reasoning is in the report [REPORT.md](REPORT.md); how to run it is in [docs/how_to_run.md](docs/how_to_run.md).

**In the repo:** weights — [runs/trunc/weights/best.pt](runs/trunc/weights/best.pt) (version 2: [runs/v2/weights/best.pt](runs/v2/weights/best.pt)); eval frames with predictions and ground truth — [eval_E](docs/eval_frames_eval_E_0009.00s.jpg), [eval_F](docs/eval_frames_eval_F_0015.00s.jpg); detector video — [docs/eval_detector.mp4](docs/eval_detector.mp4) (15 s of each eval clip, every 5th frame, downscaled to 1080 px; detection runs on the full frame; version 2: [docs/eval_detector_v2.mp4](docs/eval_detector_v2.mp4)).

The work was done under tight time constraints. The result is a proof of concept: it shows the approach works but needs further improvement.

**AI.** The package and script code, the error analysis and text drafts were done together with Claude (Anthropic) in VS Code. The problem framing, the labeling and model decisions, and the check of every box are mine.

## Data

We used the 4 train clips and the eval clip from the task (Pexels). In the original eval clip vehicles are only 30–40 m away, so the 200–400 m range is empty; to cover it, we added a vertical Pexels clip with vehicles farther away to eval.

External pretrained models: YOLO11x (COCO weights), YOLO26n, and the open-vocabulary detector Grounding DINO, used as a helper to generate the initial labels.

## Labels

**Automatic pseudo-labeling.** Initial boxes came from two independent models: YOLO11x with COCO weights and the open-vocabulary detector Grounding DINO. For YOLO we kept the classes `car`, `motorcycle`, `bus` and `truck` and merged them into one class, `vehicle`. The outputs of the two models were matched by IoU (intersection over union of two boxes), so every box fell into one of three groups: `both` — the models agree, `yolo_only` — found only by YOLO, `dino_only` — found only by Grounding DINO.

**Manual review.** Review was done in an interactive widget showing object crops with surrounding context; a click accepts or rejects a vehicle. Boxes found by both models (`both`) were accepted automatically; boxes the models disagreed on were reviewed by hand. The most suspicious cases came first: implausible shape or size, low model confidence, and objects in the far range, where errors matter most.

**Faster review.** To find similar examples we used crop embeddings from YOLO11x. For each disputed box we looked up the nearest already-reviewed crops from other frames (kNN, cosine similarity). If most of them were marked "not a vehicle", the box could be rejected without looking at it. Because this can also drop real vehicles, in the validation video (`train_B`) every box rejected this way was later reviewed by hand.

**Second review of validation.** Error analysis of the trained model showed false boxes in val, mostly from Grounding DINO (roofs, windows, billboards, air conditioners); some had slipped through because a column of the widget was cut off on a narrow screen. So all accepted val boxes in 0–400 m, `both` included, were reviewed again. Boxes were selected by distance, not by model errors, so as not to fit val to the model.

**Stricter review of the test set.** In eval every box was reviewed by hand, including the ones both models agreed on, and no review shortcuts were used. Vehicles missed in single crops were searched for on the full frame with a grid, but there was no time to go through every frame, so eval labels may miss some vehicles. Duplicates and partial boxes covering a small part of a vehicle were removed.

Both pseudo-labeling models struggled with large vehicles shot almost from above: they missed them, outlined only part of them, or cut the box at a tile border. Such vehicles were added by hand and wrong boxes were fixed.

## Labels: quality control

**Label edits.** Train + val: of 4787 candidates, 1511 were removed (32%; 1410 were DINO-only, 214 were rejected by the kNN hint without review); 0 added or fixed → 3276 vehicles. Eval: of 934, 273 removed, 4 added, 8 fixed → 665. Vehicles missed by both models were not searched for in train, so small and distant vehicles may be undercounted.

**Train audit after training.** Error analysis on val showed that some false detections are rectangular objects: windows, billboards, signs and containers. So we checked whether such objects had made it into the training labels. The audit found them: red curb stripes, road signs against grass and traffic cones, among others.

This showed that agreement between two models does not guarantee correct labels: both can fail on the same kinds of objects. Some errors also survived the first manual review of single crops. The audit was done after training: the model was trained on the labels before these fixes.

**When to auto-accept boxes.** A further analysis of val and eval labels showed that a joint YOLO + Grounding DINO decision can be trusted only when DINO is confident enough. With lower DINO confidence, especially for large boxes, both models often failed on the same rectangular objects. So for future labeling, `both` boxes with low DINO confidence should be reviewed, and boxes proposed by a single model should always be checked by hand. Full manual review remains the most reliable option for eval. Details are in [section 3 of the report](REPORT.md#3-labels-quality-control).

## Training

We tried two compact YOLO26-based architectures, both without the P5 output level: `slim` — yolo26n scaled down uniformly (width 0.25 → 0.125), trained from scratch, **438,894** parameters; `trunc` — yolo26n layers 0–6 with COCO weights plus a simplified head and neck, **488,882** parameters (both counted after `fuse`, as deployed on the board).

Both were trained for 30 epochs with the same settings; the model, the `best.pt` checkpoint and the `conf = 0.35` threshold were chosen by maximum F1 on val (`train_B`, 0–400 m). `slim` trained from scratch on three scenes did not generalize (F1 0.06 vs 0.35), so `trunc` was chosen; `slim` is still promising for the board because it needs less compute. Details are in [section 4 of the report](REPORT.md#4-training).

## Eval setup

The model, checkpoint and confidence threshold were fixed on val; nothing is tuned on eval.

| metric | how it is computed |
|---|---|
| detection rate | Found vehicles / all labeled vehicles in the range. A vehicle counts as found if a model box is matched to it with IoU ≥ 0.3. This threshold reflects how small the vehicles are: for 10–30 px boxes, a shift of a few pixels lowers IoU sharply. Matching is one-to-one with the maximum total IoU per frame (Hungarian algorithm), so one box cannot be credited to several neighboring vehicles. The distance range is set by the size of the labeled vehicle. |
| precision | Correct boxes / all model boxes. A box is correct if it is matched to a vehicle by the same IoU rule as for detection rate. The distance range is set by the size of the model box: a false positive is counted where its size matches a vehicle at that distance. |
| false alarms / min (FA/min) | False positives (FP — boxes with no vehicle) per minute of video. Every false box on every frame counts. Eval frames are processed every 3 s, so FP is divided by the actual sampled duration: FP × 60 / (N_frames × 3). The task formula FP × 60 / N_frames assumes a 1 s step, as on val; on eval it gives a value three times higher. |
| time to first detection (TTFD) | Labeled vehicles are linked into tracks across frames. A box continues a track if, after compensating for camera motion, its center moved by no more than 1.5 box sizes; otherwise a new track starts. TTFD is the time from a vehicle's first appearance to its first correct detection. The range is set by the vehicle size at first appearance. We report the median and maximum over found tracks (the number of tracks never found is in the [report](REPORT.md#6-results)). |

## Results

Model `trunc`, checkpoint `best.pt`, threshold conf = 0.35. Detection ran on full eval frames in 640 × 640 tiles. In brackets: 95% confidence intervals — Wilson for detection rate and precision, exact Poisson for false alarms / min.

| video | range | vehicles | detection rate | precision | false alarms / min | TTFD median / max |
|---|---|---|---|---|---|---|
| `eval_E` | 0–200 m | 29 | 0.17 [0.08, 0.35] | 0.08 [0.04, 0.18] | 100 [75, 130] | 0 / 0 s |
| `eval_E` | 200–400 m | 0 | — | 0 of 20 boxes | 36 [22, 56] | — |
| `eval_F` | 0–200 m | 105 | 0.77 [0.68, 0.84] | 0.94 [0.87, 0.97] | 5.9 [1.9, 13.7] | 0 / 15 s |
| `eval_F` | 200–400 m | 123 | 0.82 [0.74, 0.88] | 0.99 [0.95, 1.00] | 1.2 [0.0, 6.6] | 0 / 3 s |

FA/min by the task formula (FP × 60 / N_frames): `eval_E` — 300 / 109, `eval_F` — 17.6 / 3.5 for the 0–200 m and 200–400 m ranges respectively.

**mAP@0.5** (both ranges together): `eval_F` — 0.73 (0–200 m — 0.69, 200–400 m — 0.69), `eval_E` — 0.02; on val — 0.25.

**Post-eval experiment (not the main result).** The failure on `eval_E` is about scale: 72% of vehicles there are larger than 300 px, while only 3% are in train. A second pass of the same detector on the frame downscaled by half (parameters fixed on val) raises detection rate on `eval_E` from 0.17 to 0.72 and precision from 0.08 to 0.34. The idea came from analyzing eval, so this is only an experiment. Video: [docs/eval_detector_twopass.mp4](docs/eval_detector_twopass.mp4); details in [section 6 of the report](REPORT.md#6-results).

**TTFD limitations.** The metric matters in practice, but these values should not be trusted: in the 3 s between frames a vehicle on the highway travels ~80 m (dozens of its own lengths), so tracks break — about half are a single frame — and TTFD resolution is limited to the same 3 s. I did not have time for denser frames and better tracking (see What next).

**Evaluation limitations.** These metrics are preliminary and may change after further review and labeling of eval: some missed vehicles or errors in existing boxes may remain undetected. Also, the post-training train audit found errors in the training labels; after fixing them and retraining, the model may perform differently. So the current numbers should be read as the outcome of this experiment, not as a final characterization of the model.

## Version 2: training labels without manual review

Done after submission. Version 1 was trained on pseudo-labels reviewed by hand. In version 2 the training clips (`train_A`, `train_C`, `train_D`) are labeled only by an automatic teacher; the student is the same `trunc` model with the same training settings. Human labels are used only for selection and evaluation: val (`train_B`, re-labeled by hand) sets the checkpoint, the threshold conf = 0.45 and the weights of the car score below; eval only gives metrics. Code — [notebook section 10](vehicle_det.ipynb); details — [report, section 7](REPORT.md#7-version-2-training-labels-without-manual-review); notes (in Ukrainian) — [docs/experiments/track_assisted_labeling.uk.md](docs/experiments/track_assisted_labeling.uk.md).

**Teacher.**
1. Anchors: boxes found by both YOLO11x and Grounding DINO, with DINO confidence ≥ 0.4; on the static-camera clip `train_A`, also candidates that move between frames.
2. Tracks are grown from anchors across frames (with camera motion compensated); their boxes become vehicle labels.
3. A track without an anchor also becomes labels if it has ≥ 3 boxes and a mean car score ≥ 0.7 (logistic regression on DINO confidence, box size and DINOv2 crop similarity to the anchors).
4. All other candidates become grey ignore zones: they are painted out on the training tiles, so they count neither as vehicles nor as background.

On val the teacher reaches precision 0.92 and recall 0.74 against the manual labels. It was refined over three rounds, each checked on val. A fourth round, with the student as the second model, was rejected: on its own training clips it confirms its own labels.

**Results on eval** (one pass; v1 → v2):

| video | range | vehicles | detection rate | precision | false alarms / min |
|---|---|---|---|---|---|
| `eval_E` | 0–200 m | 29 | 0.17 → 0.52 | 0.08 → 0.31 | 100 → 60 |
| `eval_E` | 200–400 m | 0 | — | 0 of 20 → 0 of 4 boxes | 36 → 7.3 |
| `eval_F` | 0–200 m | 105 | 0.77 → 0.81 | 0.94 → 0.91 | 5.9 → 9.4 |
| `eval_F` | 200–400 m | 123 | 0.82 → 0.78 | 0.99 → 0.98 | 1.2 → 2.4 |
| `eval_F` | > 400 m | 408 | 0.57 → 0.23 | 0.87 → 0.98 | 39 → 2.4 |

F1 for 0–400 m, v2 − v1 with 95% bootstrap intervals: `eval_F` −0.011 [−0.034, 0.012], `eval_E` +0.28 [0.18, 0.38]. The `eval_E` gain comes mostly from which epoch became `best.pt`, not from the labels: val cannot tell neighboring epochs apart. With the same epoch rule for both models, or with weights averaged over the last 10 epochs, the differences are within noise (all eval: −0.006 [−0.031, 0.021]). Beyond 400 m, v2 finds fewer vehicles but with far fewer false alarms. **Bottom line:** without manual review of the training labels, the detector is on par with version 1, not better.

## What next

- Retrain the model on the corrected labels
- Improve recall of the train labels (find missed vehicles)
- Make checkpoint selection stable (in version 2, val could not tell neighboring epochs apart)
- Confirm performance on top-down scenes
- Improve scale augmentation
- Extend the eval set
- Improve the time-to-first-detection (TTFD) measurement
- Improve tracking
- Keep exploring compact architectures
- Try a backbone with ImageNet weights
- Consider structured pruning

Experiment details, limitations and possible directions are in the [report, sections 8–9](REPORT.md#8-what-next).
