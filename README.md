# Salary Prediction (Kaggle)

Минимальная заготовка под соревнование: структура проекта, базовый пайплайн и инструкции по работе с данными.

## Структура
- `data/raw/` — сырые выгрузки из Kaggle (`train_contest.csv`, `for_prediction.csv`, `Sample_Submission.csv`).
- `data/processed/`, `data/interim/` — промежуточные и финальные фичи/выборки.
- `notebooks/` — исследования/EDA.
- `src/` — код (загрузка данных, обучение).
- `models/` — сохраненные модели/артефакты (не коммитим).

## Быстрый старт
1) Установить зависимости: `pip install -r requirements.txt`
2) Запустить базовую модель (указать название таргета):\
   `python -m src.train --target <target_column>`

Скрипт загрузит `data/raw/train_contest.csv`, разобьет на train/valid, обучит простой `RandomForestRegressor`, выведет MAE/RMSE и сохранит модель в `models/baseline_rf.joblib`.

## Что делать с данными
- Текущие csv оставлены в `data/raw/`. В гит лучше не коммитить крупные файлы — `.gitignore` их исключает.
- Если нужно делиться данными внутри команды, лучше использовать отдельное хранилище (Kaggle API, S3, Яндекс Облако, Google Drive) или `dvc`/`git-lfs`.
- Обработанные выборки и модели тоже кладите в `data/processed/` и `models/`, но держите вне репозитория или под `dvc`.
