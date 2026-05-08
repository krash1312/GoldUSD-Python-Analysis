# GoldUSD Jupyter Notebook version

Эта версия проекта подготовлена так, чтобы её было удобно выложить на GitHub и открыть в Jupyter Notebook.

## Что внутри

```text
GoldUSD_Jupyter_GitHub_Ready/
├── data/
│   └── GoldUSD.csv
├── docs/
│   ├── ALGORITHM_STEP_BY_STEP.md
│   ├── OUTPUTS_GUIDE.md
│   ├── TERMS_FOR_SCHOOL.md
│   ├── DATA_QUALITY_LOW_HIGH.md
│   └── HOW_TO_PUBLISH_ON_GITHUB.md
├── notebooks/
│   └── GoldUSD_Jupyter_GitHub_ready_walkthrough.ipynb
├── outputs/
│   ├── *.csv
│   └── figures/*.png
├── goldusd_full_project.py
├── requirements.txt
└── README.md
```

## Главная идея

Ноутбук не перегружает страницу выводом всех тысяч строк из больших CSV-файлов. Вместо этого он:

1. показывает исходные данные;
2. показывает сводку качества;
3. показывает реальные примеры `Open/Close вне Low-High`;
4. показывает главную таблицу моделей;
5. показывает каталог всех CSV-файлов;
6. показывает примеры из большого файла прогнозов;
7. показывает главные PNG-графики;
8. показывает каталог всех PNG-графиков;
9. отображает итоговый Markdown-отчёт.

Полные CSV и PNG при этом лежат в `outputs`.

## Как запустить

```bash
pip install -r requirements.txt
jupyter notebook
```

Откройте файл:

```text
notebooks/GoldUSD_Jupyter_GitHub_ready_walkthrough.ipynb
```

Запускайте ячейки сверху вниз.

## Как пересоздать все результаты

Из терминала:

```bash
python goldusd_full_project.py
```

Или в ноутбуке откройте последнюю ячейку с запуском pipeline и раскомментируйте строки.

## Почему так лучше для GitHub

GitHub плохо читается, если ноутбук содержит огромные таблицы и сотни картинок подряд. Поэтому эта версия показывает главное, а подробности оставляет в отдельных файлах:

- `outputs` — все результаты;
- `docs` — все объяснения;
- `notebooks` — читаемый путь по проекту.