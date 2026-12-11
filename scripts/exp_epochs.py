"""Вибір чекпойнта: метрики учня по епохах (прогін зі збереженням ваг кожної епохи).

Документ: docs/experiments/track_assisted_labeling.uk.md, «Вибір чекпойнта: перенавчання зі збереженням епох».

  1. відтворюваність: results.csv прогону проти results.csv першого прогону (fitness по епохах)
  2. для кожної епохи: передбачення на train_B і eval (кеш <run>/epoch_preds/), поріг conf — max F1
     на train_B v2 у 0–400 м (як у scripts/exp_round1_eval.py); recall / precision / F1 у 0–400 м
     на B v2, eval_E, eval_F при цьому порозі й при сталому 0.25; на eval_F — знайдено > 400 м
  3. правило, задане до виміру: найкраща за fitness ultralytics (0.1 mAP50 + 0.9 mAP50-95 на B)
     серед епох без mosaic (> epochs − close_mosaic)

Аналіз по епохах на eval — перевірка гіпотези mosaic, не вибір: вибір робить лише правило п. 3.

Приклад:
  python scripts/exp_epochs.py
"""
import argparse
from pathlib import Path

from _common import setup


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="data/exp_track/round3/runs_epochs/trunc")
    ap.add_argument("--ref", default="data/exp_track/round3/runs/trunc", help="перший прогін для звірки")
    ap.add_argument("--val-gt", default="data/exp_track/relabel/labels_v2")
    ap.add_argument("--val-ignore", default="data/exp_track/relabel/labels_v2/ignore.json")
    ap.add_argument("--out", default=None, help="CSV; за замовчуванням <run>/epochs.csv")
    args = ap.parse_args()

    setup("exp_epochs", keep_awake=True)
    import numpy as np
    import pandas as pd
    import yaml
    from vehdet import evaluate

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "epochs.csv"
    CLOSE = int(yaml.safe_load((run / "args.yaml").read_text(encoding="utf-8")).get("close_mosaic", 0))
    CONFS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6]

    def fitness(p):
        r = pd.read_csv(p)
        r.columns = r.columns.str.strip()
        r["fitness"] = 0.1 * r["metrics/mAP50(B)"] + 0.9 * r["metrics/mAP50-95(B)"]
        return r.set_index("epoch")

    # --- 1. відтворюваність
    res = fitness(run / "results.csv")
    if (Path(args.ref) / "results.csv").exists():
        ref = fitness(Path(args.ref) / "results.csv")
        d = (res.fitness - ref.fitness).abs()
        print(f"Звірка з {args.ref}: max |Δ fitness| = {d.max():.6f}; найкраща епоха "
              f"{int(res.fitness.idxmax())} (перший прогін — {int(ref.fitness.idxmax())})")

    # --- 2. метрики по епохах
    splits = {
        "B v2": dict(videos=["train_B"], frames=Path("data/frames"), gt=args.val_gt,
                     ignore=evaluate.load_ignore(args.val_ignore)),
        "eval": dict(videos=["eval_E", "eval_F"], frames=Path("data/frames_eval"), gt="data/labels_eval",
                     ignore=evaluate.load_ignore("data/review/eval/ignore_eval.json")),
    }
    for s in splits.values():
        s["gt_df"], s["frm"] = evaluate.load_gt(s["gt"], s["videos"])
        s["paths"] = [s["frames"] / f.video / f"{f.frame}.jpg" for f in s["frm"].itertuples()]

    def near(p, s, video, c):
        sel = (lambda d: d) if video is None else (lambda d: d[d.video == video])
        m = evaluate.metrics(sel(p), sel(s["gt_df"]), sel(s["frm"]), conf=c, ignore=s["ignore"])
        m = m[m.video == "усі"].set_index("band")
        nb = m.loc[m.index.isin(["0-200", "200-400"])]
        n, k, npd, tp = nb["gt"].sum(), nb["found"].sum(), nb["preds"].sum(), nb["tp"].sum()
        r, pr = (k / n if n else np.nan), (tp / npd if npd else np.nan)
        f1 = 2 * r * pr / (r + pr) if (r + pr) > 0 else 0.0
        far = f"{int(m.loc['>400', 'found'])}/{int(m.loc['>400', 'gt'])}" if ">400" in m.index else "—"
        return round(r, 3), round(pr, 3), round(f1, 3), far

    wdir = run / "weights"
    # ultralytics: файл epochN.pt — нумерація з 0, у results.csv епоха N + 1
    epochs = sorted(int(p.stem[5:]) + 1 for p in wdir.glob("epoch*.pt"))
    cache = run / "epoch_preds"
    cache.mkdir(exist_ok=True)
    rows = []
    for e in epochs:
        w = wdir / f"epoch{e - 1}.pt"
        preds = {k: evaluate.predict_frames(w, s["paths"], out_csv=cache / f"{k.split()[0]}_{e:02d}.csv")
                 for k, s in splits.items()}
        b = splits["B v2"]
        if preds["B v2"].empty or preds["eval"].empty:  # ранні епохи: модель ще нічого не знаходить
            rows.append({"епоха": e, "mosaic": e <= len(res) - CLOSE,
                         "fitness B": round(res.fitness.get(e, np.nan), 4), "conf (B)": np.nan})
            print(rows[-1], "— передбачень немає")
            continue
        sw = evaluate.pooled_sweep(evaluate.apply_ignore(preds["B v2"], b["ignore"]),
                                   evaluate.apply_ignore(b["gt_df"], b["ignore"]), b["frm"], confs=CONFS)
        cb = float(sw.loc[sw.f1.idxmax(), "conf"])
        row = {"епоха": e, "mosaic": e <= len(res) - CLOSE, "fitness B": round(res.fitness.get(e, np.nan), 4),
               "conf (B)": cb}
        for c, tag in ((cb, ""), (0.25, " @0.25")):
            row[f"F1 B v2{tag}"] = near(preds["B v2"], b, None, c)[2]
            rE = near(preds["eval"], splits["eval"], "eval_E", c)
            rF = near(preds["eval"], splits["eval"], "eval_F", c)
            row[f"E recall{tag}"], row[f"E F1{tag}"] = rE[0], rE[2]
            row[f"F F1{tag}"], row[f"F >400{tag}"] = rF[2], rF[3]
        rows.append(row)
        print(row)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("\n== По епохах (0–400 м; conf (B) — max F1 на B v2 для цієї епохи)")
    print(df.to_string(index=False))

    # --- 3. правило вибору
    late = res.loc[res.index > len(res) - CLOSE, "fitness"]
    e_rule = int(late.idxmax())
    print(f"\nПравило (найкраща fitness B серед епох без mosaic {late.index.min()}–{late.index.max()}): "
          f"епоха {e_rule}; best.pt — епоха {int(res.fitness.idxmax())}")
    print(df[df["епоха"].isin([e_rule, int(res.fitness.idxmax())])].to_string(index=False))
    print(f"\nЗбережено в {out}")



if __name__ == "__main__":
    main()
