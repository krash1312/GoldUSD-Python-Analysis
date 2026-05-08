# Путеводитель по папке outputs

Папка `outputs/` содержит все результаты запуска проекта.

## CSV-файлы

| file | rows | columns | column_names |
|---|---:|---:|---|
| `cleaned_goldusd.csv` | 6399 | 12 | Date, Open, High, Low, Close, Volume, flag_high_lt_low, flag_open_outside_hl, flag_close_outside_hl, flag_zero_volume, flag_negative_price, flag_negative_volume |
| `cleaned_goldusd_with_flags.csv` | 6399 | 20 | Date, Open, High, Low, Close, Volume, flag_high_lt_low, flag_open_outside_hl, flag_close_outside_hl, flag_zero_volume, flag_negative_price, flag_negative_volume ... |
| `data_quality_summary.csv` | 21 | 2 | Проверка, Значение |
| `engineered_goldusd_before_dropna.csv` | 6399 | 132 | Date, Open, High, Low, Close, Volume, flag_high_lt_low, flag_open_outside_hl, flag_close_outside_hl, flag_zero_volume, flag_negative_price, flag_negative_volume ... |
| `feature_importance_random_forest_all_features.csv` | 128 | 2 | feature, importance |
| `missing_values_summary.csv` | 6 | 3 | column, missing_count, missing_percent |
| `model_based_importance_or_coefficients.csv` | 25 | 2 | feature, importance |
| `model_dataset.csv` | 6198 | 132 | Date, Open, High, Low, Close, Volume, flag_high_lt_low, flag_open_outside_hl, flag_close_outside_hl, flag_zero_volume, flag_negative_price, flag_negative_volume ... |
| `model_metrics.csv` | 7 | 7 | model, MAE, RMSE, R2, MAPE_percent, Directional_Accuracy, best_params |
| `outlier_summary.csv` | 6 | 8 | column, q1, q3, iqr, lower_bound, upper_bound, outlier_count, outlier_percent |
| `permutation_importance_best_model.csv` | 25 | 3 | feature, importance_mean, importance_std |
| `selected_features.csv` | 25 | 1 | selected_feature |
| `test_predictions.csv` | 1240 | 19 | Date, Close, target_next_close, target_next_return, target_direction_up, pred_Baseline_Naive_Close_t_plus_1_equals_Close_t, error_Baseline_Naive_Close_t_plus_1_equals_Close_t, pred_LinearRegression, error_LinearRegression, pred_Ridge_tuned, error_Ridge_tuned, pred_Lasso_tuned ... |

## Что означают основные CSV

- `data_quality_summary.csv` — короткая таблица проверки качества исходных данных.
- `missing_values_summary.csv` — сколько пропусков в каждом столбце.
- `outlier_summary.csv` — какие значения выглядят необычными по IQR и rolling z-score.
- `cleaned_goldusd.csv` — данные после первичной очистки.
- `cleaned_goldusd_with_flags.csv` — очищенные данные плюс флаги подозрительных строк.
- `engineered_goldusd_before_dropna.csv` — данные после создания признаков до удаления технических NaN.
- `model_dataset.csv` — финальная таблица для обучения моделей.
- `selected_features.csv` — признаки, выбранные для обучения.
- `feature_importance_random_forest_all_features.csv` — важность всех признаков.
- `model_metrics.csv` — сравнение моделей по MAE, RMSE, R2, MAPE, Directional Accuracy.
- `test_predictions.csv` — прогнозы всех моделей на тестовом периоде.
- `permutation_importance_best_model.csv` — важность признаков через перестановку.
- `model_based_importance_or_coefficients.csv` — модельные важности или коэффициенты.

## PNG-графики

### `01_close_with_moving_averages.png`

Цена закрытия Gold/USD и скользящие средние MA50/MA200. Показывает долгосрочный тренд.

![01_close_with_moving_averages.png](../outputs/figures/01_close_with_moving_averages.png)

### `02_volume_history.png`

История объёма торгов. Помогает увидеть периоды высокой и низкой активности.

![02_volume_history.png](../outputs/figures/02_volume_history.png)

### `03_return_distribution.png`

Гистограмма дневных доходностей. Показывает, как часто цена менялась на разные проценты.

![03_return_distribution.png](../outputs/figures/03_return_distribution.png)

### `04_rolling_volatility.png`

30-дневная годовая волатильность. Показывает, когда рынок был спокойным или нервным.

![04_rolling_volatility.png](../outputs/figures/04_rolling_volatility.png)

### `05_missing_values.png`

Количество пропусков по столбцам.

![05_missing_values.png](../outputs/figures/05_missing_values.png)

### `06_boxplots_numeric.png`

Boxplot ценовых колонок и log1p(Volume). Помогает увидеть выбросы.

![06_boxplots_numeric.png](../outputs/figures/06_boxplots_numeric.png)

### `07_monthly_seasonality.png`

Средняя дневная доходность по месяцам.

![07_monthly_seasonality.png](../outputs/figures/07_monthly_seasonality.png)

### `08_correlation_matrix_basic.png`

Корреляционная матрица базовых признаков.

![08_correlation_matrix_basic.png](../outputs/figures/08_correlation_matrix_basic.png)

### `09_extreme_returns.png`

Экстремальные дневные доходности по времени.

![09_extreme_returns.png](../outputs/figures/09_extreme_returns.png)

### `10_target_next_close.png`

Сравнение текущего Close и цели next Close.

![10_target_next_close.png](../outputs/figures/10_target_next_close.png)

### `11_random_forest_feature_importance.png`

Топ признаков по RandomForest.

![11_random_forest_feature_importance.png](../outputs/figures/11_random_forest_feature_importance.png)

### `12_model_comparison_rmse.png`

Сравнение моделей по RMSE.

![12_model_comparison_rmse.png](../outputs/figures/12_model_comparison_rmse.png)

### `13_model_comparison_directional_accuracy.png`

Сравнение моделей по угадыванию направления.

![13_model_comparison_directional_accuracy.png](../outputs/figures/13_model_comparison_directional_accuracy.png)

### `14_actual_vs_predicted_best_model.png`

Факт и прогноз лучшей модели на тесте.

![14_actual_vs_predicted_best_model.png](../outputs/figures/14_actual_vs_predicted_best_model.png)

### `15_actual_vs_predicted_scatter_best_model.png`

Точки факт-прогноз. Чем ближе к диагонали, тем лучше.

![15_actual_vs_predicted_scatter_best_model.png](../outputs/figures/15_actual_vs_predicted_scatter_best_model.png)

### `16_residual_distribution_best_model.png`

Распределение ошибок прогноза.

![16_residual_distribution_best_model.png](../outputs/figures/16_residual_distribution_best_model.png)

### `17_residuals_over_time_best_model.png`

Ошибки прогноза во времени.

![17_residuals_over_time_best_model.png](../outputs/figures/17_residuals_over_time_best_model.png)

### `18_permutation_importance_best_model.png`

Permutation importance: важность признаков.

![18_permutation_importance_best_model.png](../outputs/figures/18_permutation_importance_best_model.png)

### `19_1_partial_dependence_hlc3.png`

Partial dependence для HLC3.

![19_1_partial_dependence_hlc3.png](../outputs/figures/19_1_partial_dependence_hlc3.png)

### `19_2_partial_dependence_log_close.png`

Partial dependence для log_close.

![19_2_partial_dependence_log_close.png](../outputs/figures/19_2_partial_dependence_log_close.png)

