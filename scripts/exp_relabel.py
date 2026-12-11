"""Переразмітка val поверх попередньої версії: вікно OpenCV, кадр по тайлах зі збільшенням.

Попередні бокси (data/labels) показані зеленим; треба знайти авто без рамки. Правки
пишуться в --edits після кожної дії (vehdet/relabel.py, там і формат); попередня розмітка
не змінюється. Робота переривається будь-коли: наступний запуск продовжить з першого
непереглянутого тайла.

Миша:
  ЛКМ, протягнути     — додати авто; якщо бокс виділено — замінити його рамку (виправити)
  ЛКМ, клік           — виділити бокс / підказку й відкрити меню дій (клік по порожньому — закрити)
  ПКМ, протягнути     — додати сумнівну зону (не зрозуміло, авто чи ні)
  коліщатко           — зум до x4 у точці під курсором; W A S D — зсув у зумі; 0 — весь тайл
Клавіші (працюють і в українській розкладці; те саме є в меню):
  X / Delete — не авто / прибрати / сховати підказку    U — сумнівне    C — це авто
  Y — застосувати підказки з попередніх кадрів (усі у видимій області або виділену)
  1–9 — рядок меню    Z — скасувати    H — сховати рамки    Esc — закрити меню
  Пробіл / N — наступний тайл   B — попередній тайл   Q — зберегти й вийти

Підказки з попередніх кадрів: біла рамка — авто / сумнівна зона без бокса; пунктир навколо
зеленого бокса — там раніше було «не авто» (червоний) чи «сумнівне» (пурпуровий).
Бокс — лише видима частина авто (сховане за деревом — по видимому, обрізане краєм кадру — до краю).

Приклад:
  python scripts/exp_relabel.py                       # train_B, кадри кожну 1 с, сітка 4x3
  python scripts/exp_relabel.py --grid 6x4            # дрібніші тайли, більше збільшення
  python scripts/exp_relabel.py --export              # зібрати нову версію розмітки
"""
import argparse
import copy
import ctypes
import sys
from pathlib import Path

from _common import setup

COL = {"base": (0, 200, 0), "fix": (0, 165, 255), "drop": (0, 0, 255), "doubt": (255, 0, 255),
       "add": (255, 255, 0), "sel": (0, 255, 255), "prop": (255, 255, 255), "prop_doubt": (220, 170, 255),
       "hint_drop": (0, 0, 255), "hint_doubt": (255, 0, 255), "dup": (0, 0, 255)}
# клавіші за положенням на клавіатурі: українська / російська розкладка -> латиниця
LAYOUT = dict(zip("йцукенгшщзфівапролдячсмитьы", "qwertyuiopasdfghjklzxcvbnms"))
KNOWN = set(" nbqhzxuwasd0yc123456789")
DELETE_KEYS = (8, 3014656)          # Backspace, Delete (waitKeyEx у Windows)
MAX_AGE = 5                         # скільки кадрів рішення живе в пам'яті без підтвердження
MAX_BACK = 10                       # на скільки кадрів «це авто» простежує об'єкт назад
HELP = ("ЛКМ протягнути: додати / нова рамка виділеного | клік: меню | ПКМ протягнути: сумнівна зона | "
        "коліщатко: зум | Пробіл: далі  B: назад  Z: скасувати  H: рамки  Q: вихід")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="train_B")
    ap.add_argument("--frames", default="data/frames", help="кадри попередньої версії (крок 1 с)")
    ap.add_argument("--labels", default="data/labels", help="попередня версія розмітки")
    ap.add_argument("--edits", default="data/exp_track/relabel/manual_B_v2.json")
    ap.add_argument("--origin", default="manual",
                    help="позначка доданих боксів: manual (без підказок) / track (за підказками трекера)")
    ap.add_argument("--grid", default="4x3", help="тайлів по ширині x висоті")
    ap.add_argument("--export", action="store_true", help="лише зібрати нову версію в data/exp_track/relabel/")
    args = ap.parse_args()

    setup("exp_relabel", keep_awake=False)
    import cv2
    import numpy as np
    from vehdet import distance, evaluate, relabel, track

    frames = sorted((p.stem for p in (Path(args.frames) / args.video).glob("*.jpg")),
                    key=evaluate.frame_time)
    if args.export:
        out = Path(args.edits).parent / "labels_v2"
        stats = relabel.export(args.edits, out, frames, labels_dir=args.labels)
        print(f"{out}: {stats}")
        return

    edits = relabel.load_edits(args.edits, args.video, base=args.labels)
    W, H = distance.frame_size(args.video)
    cols, rows = map(int, args.grid.lower().split("x"))
    tiles = relabel.grid_tiles(W, H, cols, rows)
    user32 = ctypes.windll.user32
    user32.SetProcessDPIAware()
    sw, sh = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    bar = 52
    font = cv2.FontFace("sans")

    # перший непереглянутий тайл
    pos = next(((fi, ti) for fi, f in enumerate(frames) for ti in range(len(tiles))
                if ti not in edits["frames"].get(f, {}).get("seen", [])), (len(frames) - 1, len(tiles) - 1))
    st = dict(fi=pos[0], ti=pos[1], sel=None, drag=None, cur=None, hide=False, undo=[],
              zoom=1.0, vo=(0, 0), menu=None)
    images, grays, mats, memo, dismissed = {}, {}, {}, {}, {}
    auto_done = set()                   # тайли, на яких уже пробували автозастосування

    # ------------------------------------------------------------------ дані кадру
    def fe_of(fi):
        return relabel.frame_edits(edits, frames[fi])

    def base_of(fi):
        return relabel.load_base(args.labels, args.video, frames[fi])

    def save():
        relabel.save_edits(edits, args.edits)
        memo.clear()

    def snapshot():
        st["undo"].append((st["fi"], copy.deepcopy(edits["frames"])))
        st["undo"] = st["undo"][-50:]

    # ------------------------------------------------------------------ геометрія й зображення
    def image(fi):
        if fi not in images:
            images.clear()
            images[fi] = cv2.imread(str(Path(args.frames) / args.video / f"{frames[fi]}.jpg"))
        return images[fi]

    def gray(fi):
        if fi not in grays:
            if len(grays) > 3:
                grays.pop(next(iter(grays)))
            grays[fi] = cv2.imread(str(Path(args.frames) / args.video / f"{frames[fi]}.jpg"),
                                   cv2.IMREAD_GRAYSCALE)
        return grays[fi]

    def motion(fi):
        """Афінне перетворення кадр fi-1 -> fi (рух камери)."""
        if fi not in mats:
            mats[fi] = track.camera_motion(
                [Path(args.frames) / args.video / f"{frames[j]}.jpg" for j in (fi - 1, fi)])[1]
        return mats[fi]

    def warp(M, b):
        pts = ((b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3]))
        xs = [M[0, 0] * x + M[0, 1] * y + M[0, 2] for x, y in pts]
        ys = [M[1, 0] * x + M[1, 1] * y + M[1, 2] for x, y in pts]
        return [round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]

    def center_match(a, b):
        """Центри ближче за 1 розмір бокса (не менше 8 px)."""
        size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1], 8)
        return np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) <= size

    def refine(src, dst, b, w, thr=0.5):
        """Бокс b кадру src, прогноз w на кадрі dst -> уточнений бокс (template matching
        фрагмента b з полем ½ розміру у вікні ±3 розміри навколо w) або None."""
        g0, g1 = gray(src), gray(dst)
        bw, bh = b[2] - b[0], b[3] - b[1]
        pad = max(0.5 * max(bw, bh), 6)
        tx1, ty1 = int(max(b[0] - pad, 0)), int(max(b[1] - pad, 0))
        tx2, ty2 = int(min(b[2] + pad, g0.shape[1])), int(min(b[3] + pad, g0.shape[0]))
        tpl = g0[ty1:ty2, tx1:tx2]
        if tpl.size == 0 or tpl.std() < 1:
            return None
        r = max(3 * max(bw, bh), 30)
        px1, py1 = tx1 + (w[0] - b[0]), ty1 + (w[1] - b[1])
        sx1, sy1 = int(max(px1 - r, 0)), int(max(py1 - r, 0))
        sx2 = int(min(px1 + (tx2 - tx1) + r, g1.shape[1]))
        sy2 = int(min(py1 + (ty2 - ty1) + r, g1.shape[0]))
        win = g1[sy1:sy2, sx1:sx2]
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            return None
        _, score, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
        if score < thr:
            return None
        dx, dy = sx1 + mx - tx1, sy1 + my - ty1
        return [round(b[0] + dx), round(b[1] + dy), round(b[2] + dx), round(b[3] + dy)]

    # ------------------------------------------------------------------ пам'ять рішень
    def decisions(fi):
        """Рішення людини на кадрі fi: (kind, box), kind = car / doubt / notcar."""
        fe = edits["frames"].get(frames[fi], {})
        if not fe:
            return []
        base = base_of(fi)
        fx = lambda i: fe.get("fix", {}).get(str(i), base[i])
        out = [("car", a["box"]) for a in fe.get("add", [])]
        out += [("car", fx(i)) for i in fe.get("keep", [])]
        out += [("doubt", a["box"]) for a in fe.get("doubt_add", [])]
        out += [("notcar", fx(i)) for i in fe.get("drop", [])]
        out += [("doubt", fx(i)) for i in fe.get("doubt", [])]
        return out

    def memory(fi):
        """Рішення попередніх кадрів, перенесені на кадр fi (рух камери + уточнення): [kind, box, age]."""
        if fi == 0:
            return []
        if fi not in memo:
            src = [(k, b, 0) for k, b in decisions(fi - 1)] + memory(fi - 1)
            out = []
            for kind, b, age in sorted(src, key=lambda m: m[2]):      # свіжіші рішення першими
                if age + 1 > MAX_AGE:
                    continue
                w = refine(fi - 1, fi, b, warp(motion(fi), b))
                if w is None:
                    continue
                cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
                if not (0 <= cx < W and 0 <= cy < H) or any(center_match(w, o[1]) for o in out):
                    continue
                out.append([kind, w, age + 1])
            memo[fi] = out
        return memo[fi]

    def hints(fi):
        """Підказки з пам'яті: dict(kind=prop|hint, action, box, idx, key)."""
        fe, base = fe_of(fi), base_of(fi)
        out = []
        for kind, b, _ in memory(fi):
            if tuple(b) in dismissed.get(fi, set()):
                continue
            if any(center_match(b, a["box"]) for a in fe["add"] + fe["doubt_add"]):
                continue
            hit = [i for i, bb in enumerate(base) if center_match(b, bb)]
            if hit:
                i = hit[0]
                if i in fe["keep"] or i in fe["dup"]:
                    continue
                if kind == "notcar" and i not in fe["drop"]:
                    out.append(dict(kind="hint", action="drop", box=base[i], idx=i, key=tuple(b)))
                elif kind == "doubt" and i not in fe["doubt"] and i not in fe["drop"]:
                    out.append(dict(kind="hint", action="doubt", box=base[i], idx=i, key=tuple(b)))
            elif kind in ("car", "doubt"):
                out.append(dict(kind="prop", action="add" if kind == "car" else "doubt_add",
                                box=b, idx=None, key=tuple(b)))
        return out

    def items(fi):
        """Усі об'єкти кадру для показу й виділення: (kind, key, box, state)."""
        fe = fe_of(fi)
        out = []
        for i, b in enumerate(base_of(fi)):
            state = ("dup" if i in fe["dup"] else "drop" if i in fe["drop"] else "doubt" if i in fe["doubt"]
                     else "fix" if str(i) in fe["fix"] else "base")
            out.append(("base", i, fe["fix"].get(str(i), b), state))
        out += [("add", k, a["box"], "add") for k, a in enumerate(fe["add"])]
        out += [("doubt_add", k, a["box"], "doubt") for k, a in enumerate(fe["doubt_add"])]
        for k, h in enumerate(hints(fi)):
            state = (("prop" if h["action"] == "add" else "prop_doubt") if h["kind"] == "prop"
                     else "hint_" + h["action"])
            out.append((h["kind"], k, h["box"], state))
        return out

    def dup_pairs(fi):
        """Індекси зелених боксів, що майже збігаються з іншим (IoU >= 0.6) — можливі дублікати.
        Не IoS: бокс меншого авто всередині більшого — це різні авто, а не дублікат."""
        fe, base = fe_of(fi), base_of(fi)
        live = [(i, fe["fix"].get(str(i), b)) for i, b in enumerate(base)
                if i not in fe["drop"] and i not in fe["dup"]]
        flagged = set()
        for k, (i, a) in enumerate(live):
            for j, c in live[k + 1:]:
                iw = max(0, min(a[2], c[2]) - max(a[0], c[0]))
                ih = max(0, min(a[3], c[3]) - max(a[1], c[1]))
                union = (a[2] - a[0]) * (a[3] - a[1]) + (c[2] - c[0]) * (c[3] - c[1]) - iw * ih
                if union > 0 and iw * ih / union >= 0.6:
                    flagged |= {i, j}
        return flagged

    def iou(a, b):
        iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
        return iw * ih / u if u > 0 else 0.0

    def merge_refits(fi):
        """«Не авто» + доданий бокс на тому самому місці (IoU >= 0.3) -> виправлення рамки:
        інакше підсумок рахує авто як «не авто» + «додано», а пам'ять прибирала б це авто далі."""
        fe, base = fe_of(fi), base_of(fi)
        done = []
        for i in list(fe["drop"]):
            b = fe["fix"].get(str(i), base[i])
            match = [a for a in fe["add"] if iou(a["box"], b) >= 0.3]
            if match:
                a = max(match, key=lambda a: iou(a["box"], b))
                fe["add"].remove(a)
                fe["drop"].remove(i)
                fe["fix"][str(i)] = a["box"]
                done.append(i)
        if done:
            print(f"{frames[fi]}: «не авто» + новий бокс -> виправлення рамки, бокси {done}")
        return bool(done)

    def box_of(sel):
        return next(it[2] for it in items(st["fi"]) if it[:2] == sel)

    # ------------------------------------------------------------------ дії
    def toggle(lst, v, other=None):
        if v in lst:
            lst.remove(v)
        else:
            lst.append(v)
            if other is not None and v in other:
                other.remove(v)

    def apply_hint(fe, h, box=None):
        if h["kind"] == "prop":
            fe[h["action"]].append({"box": box or h["box"], "origin": "manual_prop"})
        else:
            other = fe["doubt" if h["action"] == "drop" else "drop"]
            if h["idx"] in other:
                other.remove(h["idx"])
            if h["idx"] not in fe[h["action"]]:
                fe[h["action"]].append(h["idx"])

    def retro_car(fi, box):
        """Простежує об'єкт назад і знімає «сумнівне» про нього на попередніх кадрах."""
        changed, b = [], box
        for j in range(fi - 1, max(fi - 1 - MAX_BACK, -1), -1):
            w = refine(j + 1, j, b, warp(cv2.invertAffineTransform(motion(j + 1)), b))
            if w is None:
                break
            b = w
            fe = edits["frames"].get(frames[j])
            if not fe:
                continue
            base = base_of(j)
            for i in list(fe.get("doubt", [])):
                if center_match(fe.get("fix", {}).get(str(i), base[i]), b):
                    fe["doubt"].remove(i)
                    changed.append(f"{frames[j]}: бокс {i} — сумнівне знято")
            for a in list(fe.get("doubt_add", [])):
                if center_match(a["box"], b):
                    fe["doubt_add"].remove(a)
                    fe.setdefault("add", []).append({"box": a["box"], "origin": a.get("origin", "manual")})
                    changed.append(f"{frames[j]}: сумнівна зона -> авто")
        return changed

    def act(name, sel=None):
        """Дія над виділеним об'єктом: drop / doubt / car / apply / hide."""
        sel = sel or st["sel"]
        fi, fe = st["fi"], fe_of(st["fi"])
        if name == "apply" and sel is None:               # усі підказки у видимій області
            x1, y1, x2, y2, _ = geom()
            todo = [h for h in hints(fi) if x1 <= (h["box"][0] + h["box"][2]) / 2 <= x2
                    and y1 <= (h["box"][1] + h["box"][3]) / 2 <= y2]
            if todo:
                snapshot()
                for h in todo:
                    apply_hint(fe, h)
                save()
            return
        if sel is None:
            return
        kind, key = sel
        h = hints(fi)[key] if kind in ("prop", "hint") else None
        snapshot()
        if name == "hide" and h:
            dismissed.setdefault(fi, set()).add(h["key"])
        elif name == "apply" and h:
            apply_hint(fe, h)
        elif name == "drop":
            if kind == "base":
                toggle(fe["drop"], key, fe["doubt"])
                if key in fe["keep"]:
                    fe["keep"].remove(key)
            elif kind in ("add", "doubt_add"):
                fe[kind].pop(key)
            elif kind == "hint":
                toggle(fe["drop"], h["idx"], fe["doubt"])
        elif name == "dup" and kind == "base":
            toggle(fe["dup"], key)
            for lst in (fe["drop"], fe["doubt"], fe["keep"]):
                if key in lst:
                    lst.remove(key)
        elif name == "doubt" and kind == "prop":
            fe["doubt_add"].append({"box": h["box"], "origin": "manual_prop"})
        elif name == "doubt":
            if kind == "base":
                toggle(fe["doubt"], key, fe["drop"])
                if key in fe["keep"]:
                    fe["keep"].remove(key)
            elif kind == "add":
                fe["doubt_add"].append(fe["add"].pop(key))
            elif kind == "hint":
                toggle(fe["doubt"], h["idx"], fe["drop"])
        elif name in ("car", "car_here"):
            if kind in ("base", "hint"):
                i = key if kind == "base" else h["idx"]
                for lst in (fe["drop"], fe["doubt"]):
                    if i in lst:
                        lst.remove(i)
                if i not in fe["keep"]:
                    fe["keep"].append(i)
                box = fe["fix"].get(str(i), base_of(fi)[i])
            elif kind == "doubt_add":
                a = fe["doubt_add"].pop(key)
                fe["add"].append(a)
                box = a["box"]
            elif kind == "prop":
                box = h["box"]
                fe["add"].append({"box": box, "origin": "manual_prop"})
            else:                                          # уже додане авто
                box = fe["add"][key]["box"]
            if name == "car":
                changed = retro_car(fi, box)
                print(f"Це авто: змінено на попередніх кадрах — {len(changed)}" +
                      "".join(f"\n  {c}" for c in changed))
        merge_refits(fi)
        st["sel"], st["menu"] = None, None
        save()

    CAR_ALL = ("Це авто — і на попередніх кадрах (раніше видно так само)  [C]", "car")
    CAR_HERE = ("Авто лише тут — попередні кадри не чіпати (раніше погано видно)", "car_here")

    def menu_options(sel):
        """Рядки меню: (текст, дія або None для підказки)."""
        kind, key = sel
        fe = fe_of(st["fi"])
        if kind == "base" and key in fe["dup"]:
            opts = [("Повернути: не дублікат", "dup")]
        elif kind == "base":
            if key in fe["drop"]:
                opts = [("Повернути: це авто  [X]", "drop"), ("Сумнівне  [U]", "doubt")]
            elif key in fe["doubt"]:
                opts = [CAR_ALL, CAR_HERE, ("Не авто  [X]", "drop")]
            else:
                opts = [("Не авто  [X]", "drop"), ("Сумнівне  [U]", "doubt"), CAR_ALL]
            dup = ("Дублікат — прибрати", "dup")
            if key in dup_pairs(st["fi"]):
                opts = [dup] + opts             # підсвічений дублікат — дія першою
            elif key not in fe["drop"]:
                opts = opts + [dup]
        elif kind == "add":
            opts = [("Прибрати  [X]", "drop"), ("Сумнівне  [U]", "doubt"), CAR_ALL]
        elif kind == "doubt_add":
            opts = [CAR_ALL, CAR_HERE, ("Прибрати  [X]", "drop")]
        elif kind == "prop":
            h = hints(st["fi"])[key]
            if h["action"] == "add":            # раніше тут було авто без бокса
                opts = [("Додати авто, як раніше  [Y]", "apply"), ("Сумнівне тут  [U]", "doubt"),
                        ("Сховати підказку  [X]", "hide")]
            else:                               # раніше тут була сумнівна зона
                opts = [("Сумнівне, як раніше  [Y]", "apply"), CAR_ALL, CAR_HERE,
                        ("Сховати підказку  [X]", "hide")]
        else:
            h = hints(st["fi"])[key]
            if h["action"] == "drop":
                opts = [("Не авто, як раніше  [Y]", "apply"), ("Це авто  [C]", "car"),
                        ("Сховати підказку  [X]", "hide")]
            else:
                opts = [("Сумнівне, як раніше  [Y]", "apply"), CAR_ALL, CAR_HERE,
                        ("Сховати підказку  [X]", "hide")]
        return opts + [("Нова рамка: протягни мишею", None), ("Закрити  [Esc]", "close")]

    def open_menu(sel, x, y):
        """Меню збоку від бокса (праворуч, якщо є місце, інакше ліворуч)."""
        x1, y1, _, _, s = geom()
        b = box_of(sel)
        st["menu"] = dict(sel=sel, x=x, y=y, opts=menu_options(sel),
                          bx1=(b[0] - x1) * s, bx2=(b[2] - x1) * s, by1=(b[1] - y1) * s)

    def menu_rect(view_w, view_h):
        m = st["menu"]
        w, rh = max(380, 10 * max(len(t) for t, _ in m["opts"]) + 40), 30
        h = rh * len(m["opts"]) + 8
        x = m["bx2"] + 16 if m["bx2"] + 16 + w <= view_w - 4 else m["bx1"] - 16 - w
        x = int(min(max(x, 4), view_w - w - 4))
        y = int(min(max(m["by1"] - 10, 4), view_h - h - 4))
        return x, y, w, h, rh

    def menu_hit(x, y):
        """Номер рядка меню під курсором або None."""
        if not st["menu"]:
            return None
        mx, my, mw, mh, rh = menu_rect(*st["view_wh"])
        if mx <= x <= mx + mw and my + 4 <= y <= my + mh - 4:
            return int((y - my - 4) // rh)
        return None

    def run_menu(i):
        opts = st["menu"]["opts"]
        if not 0 <= i < len(opts):
            return
        action = opts[i][1]
        if action == "close":
            st["menu"], st["sel"] = None, None
        elif action is None:                              # підказка про нову рамку
            st["menu"] = None
        else:
            act(action, st["menu"]["sel"])

    # ------------------------------------------------------------------ вид
    def geom():
        """Видима область кадру (x1, y1, x2, y2) і масштаб. Розмір вікна сталий."""
        x1, y1, x2, y2 = tiles[st["ti"]]
        s = min((sw - 40) / (x2 - x1), (sh - 120 - bar) / (y2 - y1))
        if st["zoom"] <= 1:
            return x1, y1, x2, y2, s
        w, h = (x2 - x1) / st["zoom"], (y2 - y1) / st["zoom"]
        ox = min(max(st["vo"][0], 0), W - w)
        oy = min(max(st["vo"][1], 0), H - h)
        st["vo"] = (ox, oy)
        return int(ox), int(oy), int(ox + w), int(oy + h), s * st["zoom"]

    def base_scale():
        x1, y1, x2, y2 = tiles[st["ti"]]
        return min((sw - 40) / (x2 - x1), (sh - 120 - bar) / (y2 - y1))

    def reset_view():
        st["zoom"], st["vo"], st["sel"], st["menu"] = 1.0, (0, 0), None, None

    def to_full(px, py):
        x1, y1, _, _, s = geom()
        return x1 + px / s, y1 + py / s

    # ------------------------------------------------------------------ миша
    def on_mouse(ev, x, y, flags, _):
        fi = st["fi"]
        fe = fe_of(fi)
        if ev == cv2.EVENT_MOUSEWHEEL:
            fx, fy = to_full(x, y)
            z = st["zoom"] * (1.5 if (flags >> 16) > 0 else 1 / 1.5)   # знак delta — у старших 16 бітах flags
            z = min(max(z, 1.0), 4.0)
            st["menu"] = None
            if z <= 1.0:
                st["zoom"], st["vo"] = 1.0, (0, 0)
                return
            st["zoom"] = z
            st["vo"] = (fx - x / (base_scale() * z), fy - y / (base_scale() * z))
            return
        if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            if st["menu"] and menu_hit(x, y) is None:
                st["menu"] = None               # меню не заважає малювати нову рамку; виділення лишається
            st["drag"] = (x, y, ev == cv2.EVENT_RBUTTONDOWN)
            st["cur"] = (x, y)
        elif ev == cv2.EVENT_MOUSEMOVE and st["drag"]:
            st["cur"] = (x, y)
        elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and st["drag"]:
            x0, y0, right = st["drag"]
            st["drag"] = None
            click = abs(x - x0) < 4 and abs(y - y0) < 4
            if click and not right:
                i = menu_hit(x, y)
                if i is not None:
                    run_menu(i)
                    return
                fx, fy = to_full(x, y)
                tol = 15 / geom()[4]            # 15 px на екрані -> пікселі кадру
                hit = []
                for it in items(fi):
                    b = it[2]
                    d = np.hypot(max(b[0] - fx, 0, fx - b[2]), max(b[1] - fy, 0, fy - b[3]))
                    if d <= tol:
                        hit.append((d, it[0] not in ("prop", "hint"), (b[2] - b[0]) * (b[3] - b[1]), it))
                if hit:                         # найближчий; підказка має перевагу; потім найменший
                    st["sel"] = min(hit, key=lambda h: h[:3])[3][:2]
                    open_menu(st["sel"], x, y)
                else:
                    st["sel"], st["menu"] = None, None
                return
            if click:
                return
            fx0, fy0 = to_full(min(x0, x), min(y0, y))
            fx1, fy1 = to_full(max(x0, x), max(y0, y))
            box = [round(fx0), round(fy0), round(fx1), round(fy1)]
            snapshot()
            st["menu"] = None
            if right:
                fe["doubt_add"].append({"box": box, "origin": args.origin})
            elif st["sel"]:
                kind, key = st["sel"]
                if kind == "base":
                    fe["fix"][str(key)] = box
                elif kind == "prop":
                    apply_hint(fe, hints(fi)[key], box)
                elif kind == "hint":            # нова рамка для бокса з підказкою -> виправлення
                    fe["fix"][str(hints(fi)[key]["idx"])] = box
                elif kind == "add":
                    fe["add"][key]["box"] = box
                else:
                    fe["doubt_add"][key]["box"] = box
                st["sel"] = None
            else:
                fe["add"].append({"box": box, "origin": args.origin})
                merge_refits(fi)
            save()

    # ------------------------------------------------------------------ малювання
    def dashed(view, p1, p2, color, th):
        corners = ((p1[0], p1[1]), (p2[0], p1[1]), (p2[0], p2[1]), (p1[0], p2[1]))
        for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1]):
            n_seg = max(int(np.hypot(bx - ax, by - ay) // 6), 1)
            for j in range(0, n_seg, 2):
                t0, t1 = j / n_seg, min((j + 1) / n_seg, 1)
                cv2.line(view, (int(ax + (bx - ax) * t0), int(ay + (by - ay) * t0)),
                         (int(ax + (bx - ax) * t1), int(ay + (by - ay) * t1)), color, th)

    def draw():
        fi = st["fi"]
        x1, y1, x2, y2, s = geom()
        view = cv2.resize(image(fi)[y1:y2, x1:x2], (round((x2 - x1) * s), round((y2 - y1) * s)),
                          interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        if not st["hide"]:
            flagged = dup_pairs(fi)
            for kind, key, b, state in items(fi):
                p1 = (int((b[0] - x1) * s), int((b[1] - y1) * s))
                p2 = (int((b[2] - x1) * s), int((b[3] - y1) * s))
                sel = st["sel"] == (kind, key)
                color = COL["sel"] if sel else COL[state]
                if state.startswith("hint_"):        # пунктир трохи ширший за зелений бокс
                    dashed(view, (p1[0] - 4, p1[1] - 4), (p2[0] + 4, p2[1] + 4), color, 2 if sel else 1)
                    continue
                cv2.rectangle(view, p1, p2, color, 3 if sel else 1, cv2.LINE_AA)
                if kind == "base" and key in flagged:   # можливий дублікат — подвійна рамка
                    cv2.rectangle(view, (p1[0] - 3, p1[1] - 3), (p2[0] + 3, p2[1] + 3), color, 1, cv2.LINE_AA)
                if state in ("drop", "dup"):
                    cv2.line(view, p1, p2, COL["drop"], 1, cv2.LINE_AA)
                    cv2.line(view, (p1[0], p2[1]), (p2[0], p1[1]), COL["drop"], 1, cv2.LINE_AA)
        if st["drag"]:
            x0, y0, right = st["drag"]
            cv2.rectangle(view, (x0, y0), st["cur"], COL["doubt" if right else "add"], 1)
        st["view_wh"] = (view.shape[1], view.shape[0])
        if st["menu"]:
            mx, my, mw, mh, rh = menu_rect(*st["view_wh"])
            roi = view[my:my + mh, mx:mx + mw]
            roi[:] = (roi * 0.15 + np.array([40, 40, 40]) * 0.85).astype(view.dtype)
            cv2.rectangle(view, (mx, my), (mx + mw, my + mh), (200, 200, 200), 1)
            for i, (text, action) in enumerate(st["menu"]["opts"]):
                color = (160, 160, 160) if action is None else (255, 255, 255)
                cv2.putText(view, f"{i + 1}. {text}", (mx + 10, my + 4 + rh * i + 21), color, font, 17)
        n = {k: sum(len(edits["frames"].get(f, {}).get(k, [])) for f in frames)
             for k in ("add", "fix", "drop", "dup", "doubt", "doubt_add")}
        status = np.zeros((bar, view.shape[1], 3), np.uint8)
        cv2.putText(status, f"{frames[fi]}   кадр {fi + 1}/{len(frames)}   тайл {st['ti'] + 1}/{len(tiles)}   |   "
                            f"додано {n['add']}   виправлено {n['fix']}   не авто {n['drop']}   дублікатів {n['dup']}   "
                            f"сумнівних {n['doubt'] + n['doubt_add']}   |   зум x{st['zoom']:.1f}",
                    (8, 20), (255, 255, 255), font, 16)
        cv2.putText(status, HELP, (8, 43), (170, 170, 170), font, 14)
        return np.vstack([view, status])

    # ------------------------------------------------------------------ головний цикл
    win = "relabel"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    def auto_apply():
        """Пунктирні підказки (не авто / сумнівне) на ще не переглянутому тайлі застосовуються самі."""
        fi, ti = st["fi"], st["ti"]
        if (fi, ti) in auto_done:
            return
        auto_done.add((fi, ti))
        fe = fe_of(fi)
        if ti in fe["seen"]:
            return
        tx1, ty1, tx2, ty2 = tiles[ti]
        todo = [h for h in hints(fi) if h["kind"] == "hint"
                and tx1 <= (h["box"][0] + h["box"][2]) / 2 <= tx2 and ty1 <= (h["box"][1] + h["box"][3]) / 2 <= ty2]
        if not todo:
            return
        snapshot()
        for h in todo:
            apply_hint(fe, h)
            fe.setdefault("auto", []).append({"action": h["action"], "idx": h["idx"]})
        save()
        names = {"drop": "не авто", "doubt": "сумнівне"}
        print(f"{frames[fi]}, тайл {ti + 1}: автоматично застосовано {len(todo)} — " +
              ", ".join(f"бокс {h['idx']} {names[h['action']]}" for h in todo))

    if any([merge_refits(fi) for fi, f in enumerate(frames) if f in edits["frames"]]):   # список: усі кадри, не до першого
        save()                              # перетворення правок, зроблених до цього правила

    while True:
        auto_apply()
        cv2.imshow(win, draw())
        k = cv2.waitKeyEx(30)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == -1:
            continue
        ch = ""
        if 0x80 <= k < 0x100:               # кирилиця може прийти байтом cp1251, а не Unicode
            ch = bytes([k]).decode("cp1251", "replace").lower()
        elif 0 < k < 0x10000:
            ch = chr(k).lower()
        ch = LAYOUT.get(ch, ch)
        if k in DELETE_KEYS:
            ch = "x"
        elif ch not in KNOWN and k != 27:
            print(f"невідома клавіша: код {k}, символ {ch!r}")
        fi, fe = st["fi"], fe_of(st["fi"])
        if ch == "q":
            break
        if st["menu"] and ch.isdigit() and ch != "0":
            run_menu(int(ch) - 1)
        elif ch in (" ", "n"):
            if st["ti"] not in fe["seen"]:
                fe["seen"].append(st["ti"])
                save()
            reset_view()
            if st["ti"] + 1 < len(tiles):
                st["ti"] += 1
            elif st["fi"] + 1 < len(frames):
                st["fi"], st["ti"] = st["fi"] + 1, 0
            else:
                print("Усі кадри переглянуто.")
        elif ch == "b":
            reset_view()
            if st["ti"] > 0:
                st["ti"] -= 1
            elif st["fi"] > 0:
                st["fi"], st["ti"] = st["fi"] - 1, len(tiles) - 1
        elif ch in ("w", "a", "s", "d") and st["zoom"] > 1:
            vx1, vy1, vx2, vy2, _ = geom()
            dx = {"a": -0.25, "d": 0.25}.get(ch, 0) * (vx2 - vx1)
            dy = {"w": -0.25, "s": 0.25}.get(ch, 0) * (vy2 - vy1)
            st["vo"] = (st["vo"][0] + dx, st["vo"][1] + dy)
            st["menu"] = None
        elif ch == "0":
            st["zoom"], st["vo"], st["menu"] = 1.0, (0, 0), None
        elif ch == "h":
            st["hide"] = not st["hide"]
        elif k == 27:
            st["sel"], st["menu"] = None, None
        elif ch == "z" and st["undo"]:
            ufi, old = st["undo"].pop()
            edits["frames"] = old
            st["fi"], st["sel"], st["menu"] = ufi, None, None
            save()
        elif ch == "y":
            act("apply", st["sel"])
        elif ch == "x" and st["sel"]:
            act("hide" if st["sel"][0] in ("prop", "hint") else "drop")
        elif ch == "u" and st["sel"]:
            act("doubt")
        elif ch == "c" and st["sel"]:
            act("car")
    cv2.destroyAllWindows()
    save()
    print(f"Збережено: {args.edits}")


if __name__ == "__main__":
    sys.exit(main())
