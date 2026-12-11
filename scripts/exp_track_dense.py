"""Експеримент «трекінг для розмітки», спосіб 4: ByteTrack / BoT-SORT на щільних кадрах YOLO.

Вхід:
  - детекції YOLO на щільних кадрах (scripts/exp_dense_yolo.py → data/exp_track/pseudo_dense/yolo);
  - кандидати обох моделей на ключових кадрах з кроком 1 с з оцінкою «авто»
    (scripts/exp_track_methods.py → data/exp_track/methods/boxes_scored_<відео>.csv).

Треки будує ByteTrack по всіх щільних кадрах. На ключових кадрах бокс треку, що збігається
з якорем (IoU >= 0.5), робить трек треком з якорем; якір без бокса треку — окремий трек з якорем.
Бокси dino_only ключових кадрів, яких не покрив жоден трек, зв'язуються link() (як у способі 1):
це треки без якоря для рішення людини. Оцінка — та сама, що для способів 1–3 (track.report).

Приклад:
  python scripts/exp_track_dense.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="train_B")
    ap.add_argument("--dense-frames", default="data/exp_track/frames_dense")
    ap.add_argument("--dense-yolo", default="data/exp_track/pseudo_dense/yolo")
    ap.add_argument("--fps", type=float, default=6.0)
    ap.add_argument("--scored", default="data/exp_track/methods/boxes_scored_{video}.csv")
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--T", type=float, default=0.35, help="поріг car_score для слабких боксів dino_only")
    ap.add_argument("--out", default="data/exp_track/methods")
    args = ap.parse_args()

    setup("exp_track_dense", keep_awake=False)
    import json

    import numpy as np
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    from vehdet import evaluate, track
    from vehdet.evaluate import iou_matrix

    print("Параметри:", vars(args))
    rows = []
    for p in sorted((Path(args.dense_yolo) / args.video).glob("*.json")):
        for b in json.loads(p.read_text(encoding="utf-8"))["boxes"]:
            rows.append(dict(video=args.video, frame=p.stem, conf=b["conf"], cls=b["cls"],
                             x1=b["xyxy"][0], y1=b["xyxy"][1], x2=b["xyxy"][2], y2=b["xyxy"][3]))
    dets = pd.DataFrame(rows)
    n_frames = len(list((Path(args.dense_frames) / args.video).glob("*.jpg")))
    print(f"Щільні кадри: {n_frames}, детекцій YOLO: {len(dets)} (conf ≥ {dets.conf.min():.2f})")

    cand = pd.read_csv(args.scored.format(video=args.video))
    keyframes = set(cand.frame)
    gt, _ = evaluate.load_gt(args.gt, [args.video])
    ign = evaluate.load_ignore(args.ignore)
    motion = track.video_motion(cand, args.frames)

    def build(tracked):
        """Бокси ключових кадрів: треки ByteTrack + якорі + решта dino_only через link()."""
        kb = tracked[tracked.frame.isin(keyframes)].copy()
        kb["source"], kb["anchor"], kb["car_score"] = "yolo_dense", False, np.nan
        anchors = cand[cand.anchor]
        used = set()
        for f, af in anchors.groupby("frame"):
            kf = kb[kb.frame == f]
            if kf.empty:
                continue
            m = iou_matrix(kf[["x1", "y1", "x2", "y2"]].values, af[["x1", "y1", "x2", "y2"]].values)
            r, c = linear_sum_assignment(-m)
            ok = m[r, c] >= 0.5
            kb.loc[kf.index[r[ok]], "anchor"] = True
            used |= set(af.index[c[ok]])
        anchor_tracks = set(kb.track[kb.anchor])
        kb["anchor"] = kb.track.isin(anchor_tracks)
        nxt = int(kb.track.max()) + 1 if len(kb) else 0
        lone = anchors[~anchors.index.isin(used)].copy()
        lone["track"] = np.arange(nxt, nxt + len(lone))
        nxt += len(lone)
        # dino_only, не покриті жодним боксом треку чи якорем (IoU >= 0.5)
        cover = pd.concat([kb, lone])
        dn = cand[(cand.source == "dino_only") & ~cand.anchor].copy()
        keep = []
        for f, g in dn.groupby("frame"):
            cf = cover[cover.frame == f]
            if cf.empty:
                keep += list(g.index)
                continue
            m = iou_matrix(g[["x1", "y1", "x2", "y2"]].values, cf[["x1", "y1", "x2", "y2"]].values)
            keep += list(g.index[m.max(1) < 0.5])
        dn = dn.loc[keep].assign(weak=lambda d: d.car_score < args.T)
        if len(dn):
            dl, _ = track.link(dn, None, motion=motion, weak_shift=0.5)
            dl["track"] += nxt
        cols = ["video", "frame", "x1", "y1", "x2", "y2", "track", "anchor", "source", "car_score"]
        return pd.concat([kb[cols], lone.assign(anchor=True)[cols], dl[cols] if len(dn) else None],
                         ignore_index=True)

    res = []
    # fuse_score вимкнено: інакше IoU множиться на conf YOLO (у наших авто медіана ~0.37),
    # і навіть пари з IoU 0.6 не проходять поріг зіставлення — треки рвуться
    for tracker in ("bytetrack", "botsort"):
        for high, low in ((0.25, 0.1), (0.1, 0.05)):
            tracked = track.bytetrack(dets, args.dense_frames, args.video, tracker=tracker, fps=args.fps,
                                      track_high_thresh=high, track_low_thresh=low, new_track_thresh=high,
                                      fuse_score=False)
            b = build(tracked)
            res.append(track.report(b, f"4: {tracker}, high {high}, low {low}", gt, ign, args.T))
    res = pd.DataFrame(res)
    pd.set_option("display.width", 300)
    print(f"\nТрек з якорем проти GT v2 ({len(gt)} авто; IoU ≥ 0.5), T = {args.T}:")
    print(res.to_string(index=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"methods_dense_{args.video}.csv", index=False)


if __name__ == "__main__":
    main()
