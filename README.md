# GoldUSD Jupyter Notebook — человеческие комментарии и все outputs внутри ноутбука

Это Jupyter Notebook-версия проекта `GoldUSD`, подготовленная так, чтобы её было удобно выложить на GitHub и читать людям.

В этой версии:

- основной код находится в одном ноутбуке `GoldUSD_full_project_human_comments.ipynb`;
- комментарии в коде стали короче и естественнее;
- подробные объяснения этапов вынесены в Markdown-ячейки;
- все PNG-графики показываются внутри ноутбука и сохраняются в `outputs/figures`;
- все CSV-файлы показываются внутри ноутбука и сохраняются в `outputs`;
- большие CSV выводятся в прокручиваемых HTML-блоках;
- итоговый отчёт показывается внутри ноутбука и сохраняется в `outputs/goldusd_final_report.md`.

## Как запустить

```bash
pip install -r requirements.txt
jupyter notebook
```

Откройте:

```text
GoldUSD_full_project.ipynb
```

Запускайте ячейки сверху вниз.

## Где смотреть результаты

- `outputs/*.csv` — таблицы качества данных, признаков, метрик и прогнозов;
- `outputs/figures/*.png` — графики проекта;
- `outputs/goldusd_final_report.md` — итоговый отчёт;
- `outputs/csv_full_views/*.html` — HTML-копии CSV-таблиц;
- `models/*.joblib` — сохранённая модель или модель для интерпретации.
