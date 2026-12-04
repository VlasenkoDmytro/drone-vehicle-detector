# Як запустити

[English](how_to_run.md) · **Українська**

Python 3.12. Команди виконуються з кореня репозиторію.

```
pip install -r requirements.txt      # torch краще поставити окремо під свою CUDA
```

У репозиторії є все, крім відео й кадрів: перевірена розмітка (`data/labels`, `data/labels_eval`), сирі бокси обох моделей псевдорозмітки (`data/pseudo*`), рішення перевірки (`data/review/**/decisions.json`, `manual_eval.json`, `ignore_eval.json`), ваги (`runs/trunc/weights/best.pt`), передбачення й метрики (`runs/trunc/*.csv`), логи (`logs/`). Відео завантажуються з Pexels скриптом, кадри з них витягуються детерміновано, з тими самими іменами.

## 1. Метрики eval (детекція ~1 хв на CPU)

```
python scripts/download_videos.py eval_E eval_F     # ~640 МБ
python scripts/evaluate.py                          # кадри кожні 3 с -> детекція -> метрики
```

Друкує таблицю відео × діапазон (detection rate, precision, FA/min у двох варіантах, TTFD, 95% інтервали) і mAP@0.5, пише `runs/trunc/eval_metrics.csv`. Має збігтися з README. `--twopass` додає експеримент з двома проходами (`eval_metrics_twopass.csv`), `--cached` бере збережені передбачення замість запуску детектора.

## 2. Вибір моделі й порогу на val

```
python scripts/download_videos.py train_B
python scripts/evaluate.py --split val             # кадри кожні 1 с -> детекція -> метрики
```

Метрики `trunc` на val (`train_B`) і таблиця F1 за порогом conf, з якої обрано 0.35.

## 3. Навчання

```
python scripts/download_videos.py train_A train_B train_C train_D
python scripts/pseudo_label.py --interval 1 --steps frames
python scripts/train.py --models trunc --epochs 30   # тайли з data/labels -> runs/trunc
```

`--models slim trunc` навчає обидва кандидати. На CPU trunc ~3 год. Навчання на GPU не детерміноване до біта, тож епоха найкращого чекпоінту й метрики можуть трохи відрізнятися.

## 4. Увесь пайплайн з нуля, включно з розміткою

1. `python scripts/pseudo_label.py --interval 1` — YOLO11x + SAHI і Grounding DINO на кадрах train, злиття, відстань. Сирі бокси вже в репозиторії, тож пораховані кадри пропускаються; щоб перерахувати, видаліть `data/pseudo/`. DINO на CPU — ~3 хв на кадр 4K.
2. Ноутбук [vehicle_det.ipynb](../vehicle_det.ipynb), розділ 7: віджет перевірки читає `data/review/boxes/decisions.json`, тож наші рішення відтворюються без кліків; 7.4 експортує `data/labels`.
3. `python scripts/pseudo_label.py --eval`, далі розділ 9 ноутбука (9.3–9.4 — перевірка й експорт eval, 9.5 — метрики).

Розділи ноутбука й файли результатів описані у звіті [REPORT.uk.md](../REPORT.uk.md), розділ 10.
