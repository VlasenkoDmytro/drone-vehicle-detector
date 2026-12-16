# Drone vehicle detector

**English** · [Українська](README.uk.md)

> **Versions.** This README describes version 2: the training clips are labeled by an automatic teacher, with no manual labeling. Version 1 is the submitted one (tag [`submission-v1`](https://github.com/VlasenkoDmytro/drone-vehicle-detector/tree/submission-v1)): the same detector trained on pseudo-labels reviewed by hand. It is described in the [report, sections 2–6](REPORT.md#2-labels); the versions are compared in [section 7](REPORT.md#7-version-2-training-labels-without-manual-review) and in the [results](#comparison-with-version-1) below. Version 3 keeps the version 2 model and prepares it for the board: ONNX and INT8 runtimes, speed and tracking ([below](#version-3-inference-on-the-board)).

A vehicle detector (one class, `vehicle`, < 500k parameters) for drone video, with metrics reported separately for the 0–200 m and 200–400 m distance ranges. Every step is in the notebook [vehicle_det.ipynb](vehicle_det.ipynb) (version 2 — section 10); the code is in the [vehdet/](vehdet/) package. A detailed description of all steps, tables and reasoning is in the report [REPORT.md](REPORT.md); how to run it is in [docs/how_to_run.md](docs/how_to_run.md); the version 2 experiment summary is in [docs/experiments/track_assisted_labeling.md](docs/experiments/track_assisted_labeling.md) (full notes in Ukrainian).

**In the repo:** weights — [runs/v2/weights/best.pt](runs/v2/weights/best.pt) (version 1: [runs/trunc/weights/best.pt](runs/trunc/weights/best.pt)); detector video — [docs/eval_detector_v2.mp4](docs/eval_detector_v2.mp4) (15 s of each eval clip, every 5th frame, downscaled to 1080 px; detection runs on the full frame; version 1: [docs/eval_detector.mp4](docs/eval_detector.mp4)); with two passes — [docs/eval_detector_v2_twopass.mp4](docs/eval_detector_v2_twopass.mp4) (version 1: [docs/eval_detector_twopass.mp4](docs/eval_detector_twopass.mp4)); eval frames with predictions and ground truth — [eval_E](docs/eval_frames_eval_E_0009.00s_v2.jpg), [eval_F](docs/eval_frames_eval_F_0015.00s_v2.jpg) (version 1: [eval_E](docs/eval_frames_eval_E_0009.00s.jpg), [eval_F](docs/eval_frames_eval_F_0015.00s.jpg)).

The work was done under tight time constraints. The result is a proof of concept: it shows the approach works but needs further improvement.

**AI.** The package and script code, the error analysis and text drafts were done together with Claude (Anthropic) in VS Code. Mine: the problem framing; the choice of research directions (what to try next, including track-based labeling and the teacher–student approach in version 2); decisions based on the data and error analysis (what to keep, what to drop, which model and threshold to choose); manual labeling.

## Data

We used the 4 train clips and the eval clip from the task (Pexels). In the original eval clip vehicles are only 30–40 m away, so the 200–400 m range is empty; to cover it, we added a vertical Pexels clip with vehicles farther away to eval. Training clips — `train_A`, `train_C`, `train_D`; val — `train_B`.

External pretrained models: YOLO11x (COCO weights) and the open-vocabulary detector Grounding DINO find label candidates; DINOv2 detects nothing and only turns a box crop into a feature vector; YOLO26n is the base of the detector.

## Labels

**Candidates.** Two independent models find boxes on key frames: YOLO11x (classes `car`, `motorcycle`, `bus` and `truck` merged into `vehicle`) and Grounding DINO. The boxes of the two models are matched by IoU (intersection over union of two boxes), and each falls into one of three groups: `both` — the models agree, `yolo_only` — found only by YOLO, `dino_only` — found only by Grounding DINO.

**The teacher** decides, with no human, which candidates become labels:
1. **Anchors** — `both` boxes with Grounding DINO confidence ≥ 0.4. On the clip with an almost static camera (`train_A`), a candidate that moves between frames also becomes an anchor.
2. **Tracks.** Tracks are grown from anchors across frames with camera motion compensated; a box joins if it is close and looks similar (DINOv2). Boxes on anchored tracks become vehicle labels.
3. **Tracks without an anchor** also become labels if the track has ≥ 3 boxes and a mean car score ≥ 0.7. The score is a logistic regression on Grounding DINO confidence, box size and the crop's similarity to anchors from other frames.
4. **Grey ignore zones** — all other candidates: the teacher is not sure whether they are vehicles. They are painted grey on the training tiles, so they count neither as vehicles nor as background.

**Manual labeling** is needed only to select and evaluate the model:
- **val** (`train_B`) was reviewed in full on the whole frame: 407 vehicles and 33 ignore zones on 32 frames. The checkpoint, threshold and car score weights were chosen on it, and the teacher changes were checked on it;
- **eval** — every box reviewed by hand, missed vehicles searched for on the full frame (but not on every frame, so some may be missing): 665 vehicles. Eval only gives metrics.

How manual labeling differs from version 1 — [report, section 7](REPORT.md#manual-labeling-version-1-vs-version-2).

**Label edits** (rule 2). Train (`train_A`, `train_C`, `train_D`): of 3556 candidates the teacher accepted 2111 as vehicles, 1445 became grey zones; a human added or fixed nothing. Val: version 1 labels + edits — 37 non-vehicles and 3 duplicates removed, 30 turned ambiguous, 27 vehicles added, 10 boxes fixed → 407 vehicles in total. Eval unchanged: of 934 candidates, 273 removed, 4 added, 8 fixed → 665 in total.

## Labels: quality control

On val the teacher reaches precision 0.92 and recall 0.74 against the manual labels. It was refined over three rounds: the precision is the same in all of them, while the number of labels on the training clips grew to 2111 from 1242 (version 1 — 2826). The third round (motion anchors) only fires on the clip with a static camera (`train_A`), so it is invisible on val. A fourth round, with the student as the second model instead of YOLO11x, was rejected: on its own training clips the student confirms its own labels, and the teacher gets worse on val. Details are in the [report, section 7](REPORT.md#rounds).

## Training

The architecture was chosen in version 1. We tried two compact YOLO26-based architectures, both without the P5 output level: the `slim` model — yolo26n scaled down uniformly (width 0.25 → 0.125), trained from scratch, **438,894** parameters; the `trunc` model — yolo26n layers 0–6 with COCO weights plus a simplified head and neck, **488,882** parameters (both counted after `fuse`, as deployed on the board). `slim` trained from scratch on three scenes did not generalize (F1 on val 0.06 vs 0.35), so `trunc` was chosen; `slim` is still promising for the board because it needs less compute. Details are in [section 4 of the report](REPORT.md#4-training).

Version 2 is the same `trunc` model with the same settings (30 epochs), trained on the teacher's labels. The `best.pt` checkpoint (epoch 24) and the `conf = 0.45` threshold were chosen by maximum F1 on val (`train_B`, 0–400 m).

## Eval setup

The model, checkpoint and confidence threshold were fixed on val; nothing is tuned on eval (see the caveat on the choice of teacher round in "Evaluation limitations"). Ambiguous objects (two behind bushes in `eval_F`) are ignore zones: detections in them count neither as hits nor as false alarms.

| metric | how it is computed |
|---|---|
| detection rate | Found vehicles / all labeled vehicles in the range. A vehicle counts as found if a model box is matched to it with IoU ≥ 0.3. This threshold reflects how small the vehicles are: for 10–30 px boxes, a shift of a few pixels lowers IoU sharply. Matching is one-to-one with the maximum total IoU per frame (Hungarian algorithm), so one box cannot be credited to several neighboring vehicles. The distance range is set by the size of the labeled vehicle. |
| precision | Correct boxes / all model boxes. A box is correct if it is matched to a vehicle by the same IoU rule as for detection rate. The distance range is set by the size of the model box: a false positive is counted where its size matches a vehicle at that distance. |
| false alarms / min (FA/min) | False positives (FP — boxes with no vehicle) per minute of video. Every false box on every frame counts. Eval frames are processed every 3 s, so FP is divided by the actual sampled duration: FP × 60 / (N_frames × 3). The task formula FP × 60 / N_frames assumes a 1 s step, as on val; on eval it gives a value three times higher. |
| time to first detection (TTFD) | Labeled vehicles are linked into tracks across frames. A box continues a track if, after compensating for camera motion, its center moved by no more than 1.5 box sizes; otherwise a new track starts. TTFD is the time from a vehicle's first appearance to its first correct detection. The range is set by the vehicle size at first appearance. We report the median and maximum over found tracks (the number of tracks never found is in the [report](REPORT.md#result-version-2--the-round-3-student)). |

## Results

Version 2 `trunc` model, checkpoint `best.pt`, threshold conf = 0.45. Detection ran on full eval frames in 640 × 640 tiles, single pass. In brackets: 95% confidence intervals — Wilson for detection rate and precision, exact Poisson for false alarms / min.

| video | range | vehicles | detection rate | precision | false alarms / min | TTFD median / max |
|---|---|---|---|---|---|---|
| `eval_E` | 0–200 m | 29 | 0.52 [0.34, 0.69] | 0.31 [0.20, 0.45] | 60 [41, 84] | 0 / 6 s |
| `eval_E` | 200–400 m | 0 | — | 0 of 4 boxes | 7.3 [2.0, 18.6] | — |
| `eval_F` | 0–200 m | 105 | 0.81 [0.72, 0.87] | 0.91 [0.83, 0.95] | 9.4 [4.1, 18.5] | 0 / 15 s |
| `eval_F` | 200–400 m | 123 | 0.78 [0.70, 0.84] | 0.98 [0.93, 0.99] | 2.4 [0.3, 8.5] | 0 / 3 s |

FA/min by the task formula (FP × 60 / N_frames): `eval_E` — 180 / 22, `eval_F` — 28 / 7.1 for the 0–200 m and 200–400 m ranges respectively.

**mAP@0.5** (0–400 m): all eval — 0.71, `eval_F` — 0.78.

### Comparison with version 1

F1 in 0–400 m; in brackets — the 95% interval of the difference (frame bootstrap, 2000 resamples). Version 1 — threshold conf = 0.35, chosen on val (version 1 labels).

| video | version 1 | version 2 | v2 − v1 |
|---|---|---|---|
| `eval_E` | 0.09 | 0.37 | +0.28 [0.18, 0.38] |
| `eval_F` | 0.875 | 0.864 | −0.011 [−0.034, 0.012] |
| all | 0.716 | 0.785 | +0.069 [0.022, 0.124] |

- **On the main clip `eval_F`** the difference is within noise.
- **The `eval_E` gain** comes mostly from which epoch became `best.pt`, not from the labels. The `eval_E` vehicles are large (72% are larger than 300 px), val has no large vehicles, and val cannot tell neighboring epochs apart. Only the version 2 epoch (24) fell into the last 10 epochs, where mosaic is off and the model sees vehicles whole; for version 1 it is epoch 16. With the same epoch rule for both models, or with weights averaged over the last 10 epochs, the differences are within noise (all eval: −0.006 [−0.031, 0.021]).
- **Beyond 400 m** (`eval_F`, 408 vehicles) version 2 finds fewer vehicles (95 vs 231) but with far fewer false alarms (precision 0.98 vs 0.87, false alarms / min 2.4 vs 39).

**Bottom line:** without manual labeling of the training clips, the detector is on par with version 1, not better. Reviewing the training boxes is no longer needed; but, as in version 1, val needs human labels.

**Post-eval experiment (not the main result).** The failure on `eval_E` is about scale. A second pass of the same detector on the frame downscaled by half (parameters fixed on val) raises F1 on `eval_E` from 0.37 to 0.65 (version 1: from 0.09 to 0.38); on `eval_F` from 0.864 to 0.884. The idea came from analyzing the version 1 eval, so this is only an experiment. Two-pass video: [docs/eval_detector_v2_twopass.mp4](docs/eval_detector_v2_twopass.mp4) (version 1: [docs/eval_detector_twopass.mp4](docs/eval_detector_twopass.mp4)); details in [sections 6–7 of the report](REPORT.md#6-results).

**TTFD limitations.** The metric matters in practice, but these values should not be trusted: in the 3 s between frames a vehicle on the highway travels ~80 m (dozens of its own lengths), so tracks break — about half are a single frame — and TTFD resolution is limited to the same 3 s. I did not have time for denser frames and better tracking (see What next).

**Evaluation limitations.** These metrics are preliminary and may change after further review and labeling of eval: some missed vehicles or errors in existing boxes may remain undetected. Also, val (one scene without large vehicles) cannot reliably choose the checkpoint for dissimilar scenes. Round 3 was chosen as version 2 not on val (on val the round 2 student had F1 0.380 vs 0.360, within noise) but as the last planned round; the eval results of the rounds' students were already known by then, so the choice of round is not fully independent of eval. So the current numbers should be read as the outcome of this experiment, not as a final characterization of the model.

## What next

- Raise the teacher's recall. On val it is 0.74; far vehicles: 95 vs 231 in version 1. In particular: motion anchors with camera motion compensated (now only for a static camera) and a val clip on which they can be measured
- Add per-track review on top of version 2: one human decision per doubtful track instead of one per box
- Zoom-in scale augmentation. The root of the `eval_E` failure is too few large vehicles in training
- Make checkpoint selection stable: val cannot tell neighboring epochs apart. Options — leave-one-video-out or a rule fixed in advance (e.g. weight averaging)
- Extend the eval set and repeat training with several seeds: the ±2 F1 point difference between the versions is now within noise
- Confirm performance on top-down scenes (two passes)
- Improve the TTFD measurement and tracking
- Keep exploring compact architectures
- Try a backbone with ImageNet weights
- Consider structured pruning

Experiment details, limitations and possible directions are in the [report, sections 8–9](REPORT.md#8-what-next).

## Version 3: inference on the board

Version 3 takes the version 2 detector, unchanged, toward the board: the final project's "Tracking on Edge" direction. The course requirement: compare FPS and mAP with the native PyTorch model, target ×2–3 FPS without a substantial loss of accuracy. The script [scripts/track4.py](scripts/track4.py) exports the model, quantizes it to INT8, measures speed and accuracy and renders the tracking demo; its outputs are in [runs/v2/track4/](runs/v2/track4/).

**Variants.**
- **ONNX FP32** with the same head the metrics were computed with:
  - YOLO26 trains two heads: one2one (one box per vehicle, no NMS) and one2many (several boxes, duplicates removed by NMS);
  - in ultralytics 8.4.215, inference uses one2many with NMS (IoU 0.7) unless one2one is requested explicitly, so all version 1 and 2 metrics are for one2many ([report note](REPORT.md#why-yolo26-and-not-yolo11));
  - the ONNX model keeps one2many and does the NMS in code, so its predictions match PyTorch.
- **INT8**, static quantization calibrated on 128 tiles from the training clips (never eval):
  - ONNX Runtime: QDQ, Conv only, per-channel weights, the 4 output convolutions of the head kept in float;
  - OpenVINO with NNCF: the same tiles, the same head convolutions kept in float.
- **OpenVINO FP32** for comparison.

The threshold is conf = 0.45 from val for all variants; nothing is tuned on eval.

**Speed.** The time of one 1080p frame (6 tiles of 640 × 640), network only, on a laptop CPU Intel i5-1345U with 4 threads. The tiles are fed in two ways: 6 runs with batch 1, or one run with batch 6. There were 3 repeats of 100 frames, each after 10 warm-up frames; in each of the 10 rounds of a repeat the order of the variants is shuffled.

| variant | 6 × batch 1, ms | batch 6, ms | gain from batch 6 | faster mode | FPS | × PyTorch | file, MB |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 349 [305–351] | 400 [354–402] | 0.87 [0.86–0.87] | 6 × batch 1 | 2.9 | 1.00 | 1.28 |
| **ONNX Runtime FP32** | **139** [124–141] | 154 [139–156] | 0.89 [0.89–0.92] | 6 × batch 1 | **7.2** | **2.47** [2.46–2.52] | 2.17 |
| ONNX Runtime INT8 | 315 [283–325] | 366 [334–368] | 0.86 [0.85–0.88] | 6 × batch 1 | 3.2 | 1.08 [1.07–1.11] | 0.83 |
| OpenVINO FP32 | 195 [179–196] | 171 [157–171] | 1.14 [1.14–1.15] | batch 6 | 5.9 | 2.04 [1.95–2.05] | 2.22 |
| OpenVINO INT8 | 144 [134–144] | **114** [108–118] | 1.24 [1.22–1.26] | batch 6 | **8.8** | **2.98** [2.82–3.05] | 0.94 |

- The values are medians over the 3 repeats. In brackets is the [min–max] range over the repeats. It is a range, not a confidence interval: 3 repeats are too few for one.
- "× PyTorch" compares the faster mode of the variant with the faster mode of PyTorch (6 × batch 1) within the same repeat.
- The ratios are stable between repeats. The absolute times change by 10–15 % with the state of the laptop.
- An earlier single measurement per tile, with batch 1 and a fixed order ([speed_t4.csv](runs/v2/track4/speed_t4.csv)), gave the same ranking: ONNX Runtime FP32 ×2.1, OpenVINO INT8 ×2.0.

**Accuracy.** Measured on eval with the same code as the main results, threshold 0.45.
- The 200–400 m range is taken over all of eval. All such vehicles are in `eval_F`; precision is lower than in the main table because `eval_E` adds false boxes of that size.
- In brackets are 95% intervals: Wilson for detection rate and precision. For mAP and for the differences from PyTorch, a paired bootstrap over the 28 eval frames (2000 resamples, the same frames for all variants).

| variant | mAP@0.5, 0–400 m | Δ mAP vs PyTorch | detection rate 200–400 m | Δ vs PyTorch | precision 200–400 m | Δ vs PyTorch |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 0.710 [0.636, 0.765] | — | 0.78 [0.70, 0.84] | — | 0.95 [0.89, 0.97] | — |
| **ONNX Runtime FP32** | 0.716 [0.641, 0.771] | +0.006 [0.000, 0.013] | 0.78 [0.70, 0.84] | 0 | 0.95 [0.89, 0.97] | 0 |
| ONNX Runtime INT8 | 0.689 [0.608, 0.750] | −0.021 [−0.056, 0.011] | 0.79 [0.71, 0.85] | +0.008 [0.000, 0.028] | 0.93 [0.87, 0.97] | −0.012 [−0.049, 0.016] |
| OpenVINO FP32 | 0.716 [0.641, 0.771] | +0.006 [0.000, 0.013] | 0.78 [0.70, 0.84] | 0 | 0.95 [0.89, 0.97] | 0 |
| OpenVINO INT8 | 0.675 [0.603, 0.733] | **−0.035 [−0.067, −0.005]** | 0.70 [0.61, 0.77] | **−0.081 [−0.137, −0.033]** | 0.98 [0.92, 0.99] | +0.031 [0.001, 0.075] |

The intervals of the values themselves are wide and overlap: eval is small. So the conclusions rest on the paired differences: the same frames for both variants make them much narrower.

- **The target is met by ONNX Runtime FP32:** ×2.5 with no loss of accuracy.
  - At the 0.45 threshold its detections are the same as PyTorch's: the differences in detection rate and precision are 0.
  - mAP differs by +0.006 [0.000, 0.013], only in low-confidence boxes.
- **The speed-up comes from the runtime, not from INT8.**
  - ONNX Runtime INT8 gives only ×1.1 to PyTorch.
  - OpenVINO INT8 with batch 6 is the fastest variant (×3.0), but it is the only one with a proven loss of accuracy: mAP −0.035 [−0.067, −0.005], and that interval excludes zero.
  - The mAP drop of ONNX Runtime INT8 (−0.021) is within noise.
- **Batch 6 helps only OpenVINO:** ×1.14 for FP32, ×1.24 for INT8. PyTorch and ONNX Runtime are 11–14 % slower with it. A likely reason: they already spread one tile over the 4 threads, and the intermediate data of 6 tiles no longer fits in the CPU cache. This explanation has not been verified.
- **OpenVINO INT8 lowers the confidence scores.** At the same threshold, detection rate at 200–400 m changes by −0.08 [−0.14, −0.03] and precision by +0.03 [0.00, 0.08]. Re-choosing the threshold on val would restore the balance between found vehicles and false alarms, but not mAP: mAP does not depend on the threshold. This has not been done yet.
- **The INT8 models for batch 6 were quantized separately.** The batch size is fixed in the graph, so the batch 1 model could not simply take 6 tiles. Calibration used the same tiles, in groups of 6. Their scores differ from the batch 1 models by up to 0.19 at some positions, and their accuracy on eval has not been measured. The speed table holds for them; the accuracy table is for the batch 1 models.
- **Whether INT8 pays off on the board depends on the hardware.** On a GPU or NPU with INT8 support it has to be measured separately.

**Tracking demo:** ONNX Runtime FP32 + ByteTrack on 15 s of `eval_F` at 10 Hz. The number is the track ID; the line is the track's trail (its last 15 centers). Full video: [docs/track4_demo_eval_F.mp4](docs/track4_demo_eval_F.mp4).

![Highway from above: far vehicles in boxes with track IDs and colored trails; large vehicles in the foreground without boxes](docs/track4_demo_eval_F.webp)

- ByteTrack thresholds: a track starts and is matched first at the detector threshold 0.45; boxes down to 0.1 are matched in the second stage; a lost track is kept for 1 s.
- The `eval_F` frame is vertical 4K, i.e. 32 tiles, so detection + tracking take 1.1 s per frame (p50) on the laptop. With a 1080p camera (6 tiles) it would be ≈ 0.19 s.
- IDs hold on far vehicles. Large near vehicles are missed: the same scale problem as on `eval_E`.

**Presentation** of the project (in Ukrainian): [docs/presentation/presentation.pdf](docs/presentation/presentation.pdf), speaker notes: [docs/presentation/speaker_notes.md](docs/presentation/speaker_notes.md).

**How to run** (results go to `runs/v2/track4/`, the demo to `docs/`):

```
python scripts/track4.py                                  # export, INT8, speed, eval, demo
python scripts/track4.py --steps speed --threads 2
python scripts/track4.py --steps demo --demo-video eval_F --demo-start 10 --demo-len 15
```

**What next for version 3:**
- choose the onboard computer and repeat the measurements on it;
- re-choose the INT8 threshold on val;
- evaluate the NMS-free one2one head with its own threshold chosen on val. If it is not worse, the board needs no NMS.
