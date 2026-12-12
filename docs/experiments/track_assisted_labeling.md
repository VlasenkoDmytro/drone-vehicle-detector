# Experiment: track-assisted labeling → version 2 (summary)

**English** · [Українська — full notes](track_assisted_labeling.uk.md)

This is a summary of the experiment notes. All measurements, rejected variants and intermediate decisions are in the Ukrainian notes; the final result is in [REPORT, section 7](../../REPORT.md#7-version-2-training-labels-without-manual-review).

Branched off [`submission-v1`](https://github.com/VlasenkoDmytro/drone-vehicle-detector/tree/submission-v1); version 1 data is only read, all new data is written to `data/exp_track/` (not in git). The outcome is version 2 (tag [`v2`](https://github.com/VlasenkoDmytro/drone-vehicle-detector/tree/v2)).

**Terms.** **v1 model** — the submitted model (`runs/trunc`), trained on the hand-reviewed version 1 labels. **GT v1** — version 1 labels; **GT v2** — `train_B` (val) relabeled in this experiment. **Anchor** — a box both YOLO11x and Grounding DINO found, with DINO confidence ≥ 0.4. **Round N** — the N-th teacher → student iteration.

## 1. Goal and hypothesis

In version 1 every box was accepted or rejected by hand. The label audit showed that a `both` box with confident DINO (≥ 0.4) is almost always a vehicle (4 errors in 579). Hypothesis: if boxes of neighboring frames are linked into tracks, one anchor can confirm the whole track. Expected: higher recall of automatic labels than anchors alone, several times fewer human decisions, and boxes for vehicles the models missed on single frames.

## 2. Tracks on val (MVP)

Own tracker (`vehdet/track.py`): camera motion by optical flow + RANSAC affine, Hungarian matching by center distance in box sizes, gap filling by interpolation. On `train_B` at a 1 s step, against GT v1:

| accept rule | precision | recall |
|---|---|---|
| all candidates | 0.37 | 1.00 |
| each anchor alone | 0.99 | 0.34 |
| **whole track with an anchor** | 0.85 | 0.60 (0–400 m: 0.74) |

- Tracks roughly double recall in 0–400 m, but precision 0.85 is too low for fully automatic labels: false boxes are tracks "jumping" to a nearby DINO-only box when the vehicle is not found on a frame.
- A 0.5 s step gave nothing over 1 s and doubled the DINO cost (~4 min per 4K frame on CPU). Matching parameters only trade precision for recall.
- Far vehicles seen only by DINO get no anchor; tracks do not help them.

## 3. Relabeling val (GT v2)

GT v1 had no vehicles missed by both models, so the tracker's recall could only be measured against what the models had already found. `train_B` was relabeled on the full frame in a new OpenCV tool (`scripts/exp_relabel.py`): 4 × 3 zoomed tiles, decision memory carried across frames with camera motion, duplicate highlighting. GT v1 itself is unchanged (the v1 model and threshold were chosen on it).

Result: of 450 GT v1 boxes, 37 non-vehicles and 3 duplicates removed, 30 turned ambiguous, 27 missed vehicles added, 10 boxes fixed → **407 vehicles and 33 ignore zones** on 32 frames. Among all candidates of both models, 391 of the 407 have a box with IoU ≥ 0.5.

## 4. How to build tracks

Four methods compared on `train_B` against GT v2 (1 s step):

| method | jumps (FP) | precision | recall | human decisions |
|---|---|---|---|---|
| 1. link all candidates (baseline) | 43 | 0.863 | 0.666 | 238 |
| 2. tracklets + stitching | 44 | 0.855 | 0.636 | 206 |
| **3. grown from anchors, appearance similarity ≥ 0.2, weak boxes only very close** | **22** | **0.922** | 0.639 | 208 |
| 4. YOLO on 6 fps frames + ByteTrack / BoT-SORT | 7–15 | 0.92–0.96 | 0.40–0.46 | 241–260 |

- **Method 3 is chosen.** Method 4 is capped by YOLO11x itself: with COCO weights it finds only 239 of 407 vehicles even at conf ≥ 0.05 (top-down, small vehicles), and DINO is too slow for dense frames.
- **Appearance:** DINOv2-small crop embeddings (crop ×2, 112 px) beat YOLO11x embeddings and HSV histograms (AUC "is it a vehicle" 0.84 vs 0.76 / 0.78). DINOv2 detects nothing; it only describes a crop.
- **Car score** for DINO-only boxes: logistic regression on DINO confidence, log box size and similarity to anchors of other frames — AUC 0.91 (confidence alone 0.78). Weights are fitted on `train_B`.

## 5. Teacher → student rounds

Since a COCO detector cannot be the dense-frame tracker, the setup became self-training: a slow, high-recall **teacher** (YOLO11x + Grounding DINO + method 3 tracks) labels the key frames of `train_A`, `train_C`, `train_D` with no human decisions; the **student** is the same `trunc` model with the same settings as version 1, so any difference comes from the labels. Candidates the teacher is not sure about become **grey ignore zones**, painted grey on the training tiles, so an unconfirmed vehicle never becomes background.

| round | teacher change | labels A + C + D | teacher on val (P / R) | student F1 on val | F1 eval | F1 `eval_F` | `eval_F` > 400 m found (of 408) |
|---|---|---|---|---|---|---|---|
| v1 | hand review | 2826 | — | 0.34 | 0.716 | 0.875 | 231 |
| 1 | anchors, tracks, grey zones | 1242 | 0.92 / 0.64 | 0.37 | 0.651 | 0.739 | 1 |
| 2 | normalized car score, unanchored track promotion | 1461 | 0.92 / 0.74 | 0.38 | 0.698 | 0.813 | 10 |
| 3 | motion anchors (static camera only, `train_A`) | 2111 | 0.92 / 0.74 | 0.36 | 0.785 | 0.864 | 95 |

F1 in 0–400 m, single pass; the threshold of each student is chosen on val.

- **Round 1:** clean but incomplete labels (43% of GT v1 vehicles confirmed; on `train_A` only 15%, because YOLO11x barely sees its small vehicles). The student is precise but misses a lot.
- **Round 2:** a track without an anchor with ≥ 3 boxes and mean car score ≥ 0.7 becomes labels (+10 points of teacher recall on val at the same precision); the car score scale is normalized by the clip's anchors so it does not depend on how many anchors a clip has. On `eval_F` the student was still significantly behind v1 (−0.063 [−0.093, −0.035]).
- **Round 3:** on a static camera, a candidate with ≥ 10% moving pixels (three-frame difference) also becomes an anchor. Labels on `train_A` 185 → 835; for reference against GT v1 on `train_A`: precision 0.91, recall 0.21 → 0.89. `train_B` has a moving camera, so **round 3 is invisible on val**: the val labels are identical to round 2.
- **Rejected on val with criteria fixed in advance:** a per-clip anchor threshold (quantile of DINO confidence), anchor vetting by car score, and **round 4** — the round 3 student as the second anchor model instead of YOLO11x (teacher on val 0.81 / 0.40) or in addition to it (0.83 / 0.75). On its own training clips the student confirms its own labels; on val it adds mostly false anchors.

## 6. Why `eval_E` jumped: checkpoint selection

The round 3 student looked much better than v1 on `eval_E` (F1 0.09 → 0.37). The labels cannot explain it: round 3 changed only small boxes on `train_A`, while `eval_E` vehicles are large (median 372 px).

- The last weights (epoch 30) of **all** models see the `eval_E` vehicles (recall 0.83–0.90 at conf 0.25). `best.pt` is chosen on val, which has no large vehicles: v1 epoch 16, rounds 1–2 epochs 11 and 7, round 3 epoch 24. Only round 3 landed in the last 10 epochs, where mosaic is off.
- Both models were retrained saving every epoch; training reproduced exactly (CPU, seed 0). With mosaic, `eval_E` recall jumps between epochs (0.24–0.86); without it, it is stable (0.76–0.86). Val F1 is flat from epoch 4 (0.35–0.38), so val cannot tell neighboring epochs apart.
- **Same rule for both models** (best val fitness among the no-mosaic epochs 21–30): v1 gets epoch 26 and improves by itself (+0.045 [0.013, 0.085]); v2 − v1 becomes +0.024 [−0.005, 0.056] overall.
- **Weights averaged over epochs 21–30** (no epoch choice at all): v2 − v1 = −0.006 [−0.031, 0.021]. Averaging did not improve the round 3 student, so version 2 is the round 3 student as is.
- The rule was suggested by `eval_E`, so these comparisons are labeled as an experiment, not the main result.

## 7. Version 2 and its caveats

**Version 2 = the round 3 student:** `trunc`, epoch 24, conf 0.45 (`runs/v2`), teacher labels in `data/labels_auto`, GT v2 in `data/labels_v2`, notebook section 10. On eval it is **on par with version 1, not better**; it finds fewer far vehicles (95 vs 231 of 408) but with far fewer false alarms beyond 400 m.

- **"Without manual labeling" applies to the training clips.** The teacher is tuned on human labels of val (car score weights, anchor threshold, promotion rule), and val chooses the checkpoint and threshold, as in version 1. Version 1 was not labeled from scratch either: a human reviewed model candidates.
- **Round 3 was not chosen on val:** on val the round 2 student had F1 0.38 vs 0.36 (within noise); round 3 was the last planned round, and the eval results of earlier rounds were already known. The choice of round is therefore not fully independent of eval.
- **One training per model.** The frame bootstrap does not capture seed or epoch variance, which is of the same size as the differences between versions (±2 F1 points).

## 8. Not done

- Per-track review in a widget: one human decision per doubtful track, with track cutting.
- SAM 2 for one-click additions propagated through the video and for filling track gaps.
- Motion anchors with camera motion compensated (now static camera only), and a val clip where they can be measured.
- A stable checkpoint rule (leave-one-video-out or a rule fixed in advance), several seeds, more eval scenes.

## Files

| what | where |
|---|---|
| tracker, rules, comparison with GT | `vehdet/track.py`, `scripts/exp_track.py` |
| GT v2 relabeling tool | `scripts/exp_relabel.py`, `vehdet/relabel.py` |
| track methods 1–3, car score | `scripts/exp_track_methods.py` |
| method 4 (dense YOLO + ByteTrack) | `scripts/exp_dense_yolo.py`, `scripts/exp_track_dense.py` |
| teacher (rounds 1–3) | `scripts/exp_round1_labels.py` (`--round2`, `--motion`) |
| student training and evaluation | `scripts/exp_round1_train.py`, `scripts/exp_round1_eval.py`, `scripts/exp_round_ci.py` |
| round 4 candidates | `scripts/exp_round4_candidates.py` |
| per-epoch analysis, weight averaging | `scripts/exp_epochs.py`, `scripts/exp_avg_weights.py` |
| version 2 end to end | notebook [vehicle_det.ipynb](../../vehicle_det.ipynb), section 10; [docs/how_to_run.md](../how_to_run.md), section 2 |
