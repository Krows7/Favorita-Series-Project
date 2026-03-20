# Проект по предсказанию рядов Favorita

## Задача
Предсказние продаж на множестве рядов для датасета Favorita с экзогенными признаками при помощи метрики NWRMSLE с горизонтом 16 дней.

## Структура репозитория
```
favorita-hw3/
├── data/raw/          — CSV таблицы соревнования
├── data/processed/    — кэш
├── src/               — основной код проекта
├── scripts/           — скрипты для запуска экспериментов
├── notebooks/         — EDA and отчетные графики
└── results/           — выходные данные проекта
```

## Сетап
```bash
pip install -r requirements.txt
```

## Данные
В папке `data/raw/`:
- train.csv
- test.csv
- items.csv
- stores.csv
- oil.csv
- holidays_events.csv
- transactions.csv
- sample_submission.csv

## Запуск
```bash
python scripts/run_baselines.py
python scripts/run_lgbm.py
python scripts/run_dl.py
python scripts/run_ablation.py
python scripts/make_submission.py
```

## Выходные данные
- `results/tables/` — CSV таблицы с метриками
- `results/figures/` — графики для отчета
- `results/submissions/` — Kaggle submission файлы

## Отчет
Отчет можно прочитать [здесь](report.md).
