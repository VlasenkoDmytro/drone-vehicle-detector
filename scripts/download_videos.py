"""Завантажує 6 відео з Pexels у data/videos під іменами, з якими працює код.

  train_A  pexels.com/video/8968356   1920x1080
  train_B  pexels.com/video/5382494   3840x2160
  train_C  pexels.com/video/8457857   3840x2160
  train_D  pexels.com/video/3405804   3840x2160
  eval_E   pexels.com/video/32179597  2160x3840  (eval-кліп із завдання)
  eval_F   pexels.com/video/30106963  2160x3840  (доданий eval-кліп для смуги 200-400 м, ~585 МБ)

Розмір файлу перевіряється: з іншою роздільністю зміниться оцінка відстані й імена кадрів.
Уже завантажені файли з правильним розміром пропускаються.

Приклад:
  python scripts/download_videos.py               # усі 6
  python scripts/download_videos.py eval_E eval_F # лише eval (достатньо для scripts/evaluate.py)
"""
import argparse
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ім'я: (Pexels id, розмір у байтах файлу, який Pexels віддає за замовчуванням)
VIDEOS = {
    "train_A": (8968356, 14294140),
    "train_B": (5382494, 92986869),
    "train_C": (8457857, 31082265),
    "train_D": (3405804, 75407559),
    "eval_E": (32179597, 58084895),
    "eval_F": (30106963, 584809336),
}


def download(name, out_dir):
    vid, size = VIDEOS[name]
    out = out_dir / f"{name}.mp4"
    if out.exists() and out.stat().st_size == size:
        print(f"{name}: вже є")
        return True
    url = f"https://www.pexels.com/download/video/{vid}/"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = out.with_suffix(".part")
    print(f"{name}: {url}")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    got = tmp.stat().st_size
    if got != size:
        print(f"  розмір {got} замість {size}: Pexels віддав інший файл. "
              f"Завантажте вручну оригінал з pexels.com/video/{vid} у {out}")
        return False
    tmp.replace(out)
    print(f"  {got / 2**20:.0f} МБ -> {out.relative_to(ROOT)}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", metavar="NAME",
                    help=f"які відео з {list(VIDEOS)} (за замовчуванням усі)")
    args = ap.parse_args()
    names = args.names or list(VIDEOS)
    if set(names) - set(VIDEOS):
        ap.error(f"невідомі імена {sorted(set(names) - set(VIDEOS))}; є: {list(VIDEOS)}")
    out_dir = ROOT / "data" / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    ok = [download(n, out_dir) for n in names]
    raise SystemExit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
