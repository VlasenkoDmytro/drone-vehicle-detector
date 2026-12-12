# Як запустити

[English](how_to_run.md) · **Українська**

Python 3.12. Команди виконуються з кореня репозиторію.

```
pip install -r requirements.txt      # torch краще поставити окремо під свою CUDA
```

У репозиторії є все, крім відео й кадрів: ваги версії 2 і версії 1 (`runs/v2/weights/best.pt`, `runs/trunc/weights/best.pt`), передбачення й метрики (`runs/v2/*.csv`, `runs/trunc/*.csv`), мітки вчителя (`data/labels_auto`), ручна розмітка val версії 2 (`data/labels_v2`), перевірена розмітка версії 1 (`data/labels`, `data/labels_eval`), сирі бокси обох моделей псевдорозмітки (`data/pseudo*`), рішення перевірки (`data/review/**/decisions.json`, `manual_eval.json`, `ignore_eval.json`), логи (`logs/`). Відео завантажуються з Pexels скриптом, кадри з них витягуються детерміновано, з тими самими іменами.

## 1. Метрики eval (детекція ~1 хв на CPU)

```
python scripts/download_videos.py eval_E eval_F                 # ~640 МБ
python scripts/evaluate.py --model v2 --conf 0.45               # версія 2: кадри кожні 3 с -> детекція -> метрики
python scripts/evaluate.py                                      # версія 1 (runs/trunc, conf 0.35)
```

Друкує таблицю відео × діапазон (detection rate, precision, FA/min у двох варіантах, TTFD, 95% інтервали) і mAP@0.5, пише `runs/<модель>/eval_metrics.csv`. Версія 2 має збігтися з README, версія 1 — зі звітом, розділ 6. `--twopass` додає експеримент з двома проходами (`eval_metrics_twopass.csv`), `--cached` бере збережені передбачення замість запуску детектора.

## 2. Версія 2: вчитель і навчання

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
```

Далі розділ 10 ноутбука [vehicle_det.ipynb](../vehicle_det.ipynb) (потрібні змінні з розділів 0, 9.1, 9.5, 9.6):
1. **10.2** — ембединги DINOv2 і ваги оцінки «авто» на `train_B` проти `data/labels_v2` (`scripts/exp_track_methods.py`; перший запуск довгий, далі — з кешу).
2. **10.3** — вчитель → `data/labels_auto` (`scripts/exp_round1_labels.py --round2 --motion`; ~1 хв з кешем ембедингів). Результат побайтно збігається з мітками в репозиторії.
3. **10.4** — тайли з мітками вчителя й сірими зонами, навчання `trunc` 30 епох → `runs/v2` (на CPU ~3 год). Комірка пропускає навчання, якщо `runs/v2/weights/best.pt` уже є: щоб навчити заново, перенесіть `runs/v2` в інше місце.
4. **10.5** — поріг conf на val (GT v2 із зонами ігнорування), **10.6** — eval з інтервалами й порівнянням з версією 1, **10.7** — відео.

Навчання на CPU детерміноване (`seed 0`): епоха 24 і метрики відтворюються точно. На GPU — не до біта, тож епоха найкращого чекпоінту й метрики можуть трохи відрізнятися.

## 3. Версія 1: вибір моделі й порогу на val

```
python scripts/download_videos.py train_B
python scripts/evaluate.py --split val             # кадри кожні 1 с -> детекція -> метрики
```

Метрики `trunc` на val (`train_B`, розмітка версії 1) і таблиця F1 за порогом conf, з якої обрано 0.35.

## 4. Версія 1: навчання

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
python scripts/train.py --models trunc --epochs 30   # тайли з data/labels -> runs/trunc
```

`--models slim trunc` навчає обидва кандидати. На CPU trunc ~3 год. Навчання на GPU не детерміноване до біта, тож епоха найкращого чекпоінту й метрики можуть трохи відрізнятися.

## 5. Версія 1: увесь пайплайн з нуля, включно з розміткою

1. `python scripts/pseudo_label.py --interval 1` — YOLO11x + SAHI і Grounding DINO на кадрах train, злиття, відстань. Сирі бокси вже в репозиторії, тож пораховані кадри пропускаються; щоб перерахувати, видаліть `data/pseudo/`. DINO на CPU — ~3 хв на кадр 4K. Цей крок спільний з версією 2: вчитель бере ті самі кандидати.
2. Ноутбук [vehicle_det.ipynb](../vehicle_det.ipynb), розділ 7: віджет перевірки читає `data/review/boxes/decisions.json`, тож наші рішення відтворюються без кліків; 7.4 експортує `data/labels`.
3. `python scripts/pseudo_label.py --eval`, далі розділ 9 ноутбука (9.3–9.4 — перевірка й експорт eval, 9.5 — метрики).

Розділи ноутбука й файли результатів описані у звіті [REPORT.uk.md](../REPORT.uk.md), розділ 11.
