"""Коротке відео детектора на eval-кліпах -> docs/eval_detector.mp4.

Той самий детектор і поріг, що в метриках (trunc best.pt, conf 0.35, 1 прохід, повна роздільність
тайлами 640). Колір бокса — смуга відстані за його розміром. Щоб відео було коротким і легким:
лише фрагменти кліпів, кожен --step-й кадр, кадр зменшено до --long-side px для показу
(детекція — на повному кадрі). Розмітки на відео немає: GT є лише на кадрах кожні 3 с
(див. docs/eval_frames_*.jpg).

Приклад:
  python scripts/render_video.py
  python scripts/render_video.py --twopass       # експеримент з двома проходами
  python scripts/render_video.py --segments eval_E:0:31 --step 3
  python scripts/render_video.py --weights runs/v2/weights/best.pt --conf 0.45 --label "v2 (trunc, auto labels)" --out docs/eval_detector_v2.mp4
  python scripts/render_video.py --twopass --weights runs/v2/weights/best.pt --conf 0.45 --label "v2 (trunc, auto labels)" --out docs/eval_detector_v2_twopass.mp4
"""
import argparse
import time
from pathlib import Path

from _common import elapsed, setup

# BGR; підписи англійською, бо шрифт OpenCV не має кирилиці
BANDS = {"0-200": ((40, 160, 255), "0-200 m"),
         "200-400": ((255, 170, 40), "200-400 m"),
         ">400": ((190, 190, 190), ">400 m")}


def put(img, text, org, scale=0.6):
    import cv2
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def shade(img, x1, y1, x2, y2, alpha=0.55):
    """Темна напівпрозора підкладка під текст."""
    img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * (1 - alpha)).astype(img.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", nargs="+", default=["eval_E:0:15", "eval_F:9:24"],
                    help="відео:від_с:до_с")
    ap.add_argument("--weights", default="runs/trunc/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--label", default="trunc", help="назва моделі на відео (латиницею: шрифт OpenCV без кирилиці)")
    ap.add_argument("--step", type=int, default=5, help="брати кожен N-й кадр")
    ap.add_argument("--long-side", type=int, default=1080, help="розмір кадру у відео, px")
    ap.add_argument("--twopass", action="store_true",
                    help="експеримент 9.6: + прохід на кадрі x0.5, бокси >= 200 px "
                         "(за замовчуванням --out docs/eval_detector_twopass.mp4)")
    ap.add_argument("--out", default=None, help="за замовчуванням docs/eval_detector.mp4")
    args = ap.parse_args()
    if args.out is None:
        args.out = "docs/eval_detector_twopass.mp4" if args.twopass else "docs/eval_detector.mp4"

    setup("render_video", keep_awake=True)
    import cv2
    import numpy as np
    import pandas as pd
    from tqdm import tqdm
    from ultralytics import YOLO
    from vehdet import distance, evaluate

    print("Параметри:", vars(args))
    t_all = time.time()
    model = YOLO(args.weights)
    writer = None
    for seg in args.segments:
        video, t0, t1 = seg.split(":")
        cap = cv2.VideoCapture(f"data/videos/{video}.mp4")
        fps = cap.get(cv2.CAP_PROP_FPS)
        i0, i1 = int(float(t0) * fps), int(float(t1) * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
        for i in tqdm(range(i0, i1), desc=seg):
            ok, img = cap.read()
            if not ok:
                break
            if (i - i0) % args.step:
                continue
            b, c = evaluate.predict_image(model, img)
            if args.twopass:     # той самий combine_passes, що в метриках (SCALE2 0.5, MIN_SIZE2 200)
                to_df = lambda bb, cc: pd.DataFrame(
                    {"video": video, "frame": str(i), "x1": bb[:, 0], "y1": bb[:, 1],
                     "x2": bb[:, 2], "y2": bb[:, 3], "conf": cc})
                b2, c2 = evaluate.predict_image(model, img, scale=0.5)
                d = evaluate.combine_passes(to_df(b, c), to_df(b2, c2), conf=args.conf, min_size=200)
                b = d[["x1", "y1", "x2", "y2"]].values
            else:
                b = b[c >= args.conf]
            s = args.long_side / max(img.shape[:2])
            out = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for x1, y1, x2, y2 in b:
                band = distance.band_of(video, max(x2 - x1, y2 - y1))
                cv2.rectangle(out, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)),
                              BANDS[band][0], 2, cv2.LINE_AA)
            shade(out, 0, 0, out.shape[1], 88)
            shade(out, 0, out.shape[0] - 84, 130, out.shape[0])
            put(out, f"{video}  t={i / fps:4.1f} s  boxes: {len(b)}", (10, 28))
            put(out, f"{args.label}, {'2 passes (post-eval experiment)' if args.twopass else '1 pass'}, conf {args.conf}", (10, 54), 0.5)
            put(out, f"every {args.step}th frame, downscaled from {max(img.shape[:2])} px", (10, 76), 0.5)
            y = out.shape[0] - 14
            for color, name in BANDS.values():
                cv2.rectangle(out, (10, y - 12), (26, y + 2), color, 2)
                put(out, name, (34, y), 0.5)
                y -= 24
            if writer is None:
                size = (out.shape[1], out.shape[0])
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"),
                                         round(fps / args.step), size)
            if (out.shape[1], out.shape[0]) != size:
                out = cv2.resize(out, size)
            writer.write(np.ascontiguousarray(out))
        cap.release()
    writer.release()
    print(f"{args.out}: {Path(args.out).stat().st_size / 2**20:.1f} МБ, {elapsed(t_all)}")


if __name__ == "__main__":
    main()
