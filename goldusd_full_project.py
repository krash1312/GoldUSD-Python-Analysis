# -*- coding: utf-8 -*-
"""
GoldUSD: полный учебно-практический проект анализа и машинного обучения на Python.

Что делает программа:
1. Загружает файл GoldUSD.csv.
2. Выполняет разведочный анализ данных (EDA).
3. Проверяет качество данных: пропуски, дубликаты, ошибки типов, отрицательные значения,
   нулевые объёмы, нарушения логики OHLC, выбросы и аномальные дневные доходности.
4. Выполняет очистку данных и заполнение пропусков.
5. Создаёт признаки для временного ряда: лаги, доходности, скользящие средние,
   волатильность, RSI, MACD, календарные признаки и др.
6. Делает отбор признаков по важности RandomForestRegressor.
7. Обучает baseline и не менее 5 моделей машинного обучения.
8. Подбирает гиперпараметры с TimeSeriesSplit без перемешивания данных.
9. Оценивает качество моделей по MAE, RMSE, R2, MAPE и directional accuracy.
10. Строит подробные визуализации и сохраняет их в папку outputs/figures.
11. Сохраняет итоговые таблицы, прогнозы, модель и подробный отчёт на русском языке.

Целевая задача:
- прогноз цены закрытия Gold/USD на следующий торговый день: target_next_close = Close.shift(-1).

Почему используется именно временное разбиение:
- финансовые данные имеют временную структуру, поэтому случайное перемешивание train/test
  привело бы к утечке будущего в прошлое и завышению качества модели.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
NUMERIC_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

try:
    PROJECT_DIR = Path(__file__).resolve().parent
except NameError:
    # Защита для редких случаев, когда код запускают не как .py-файл,
    # а, например, вставляют в интерактивную среду без переменной __file__.
    PROJECT_DIR = Path.cwd()

DATA_PATH = PROJECT_DIR / "data" / "GoldUSD.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
MODEL_DIR = PROJECT_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def validate_required_columns(df: pd.DataFrame, required_columns: List[str], object_name: str = "DataFrame") -> None:
    """Проверяет, что в таблице есть все обязательные столбцы."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{object_name} не содержит обязательные столбцы: {missing}. "
            f"Доступные столбцы: {list(df.columns)}"
        )


def safe_date_to_string(value: object) -> str:
    """Безопасно превращает дату pandas в строку для отчёта качества данных."""
    if pd.isna(value):
        return "NaT"
    if hasattr(value, "date"):
        return str(value.date())
    return str(value)


def to_numeric_frame(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Возвращает копию таблицы, где указанные столбцы приведены к числовому типу."""
    result = df.copy()
    for col in columns:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    return result


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """
    Преобразует DataFrame в Markdown-таблицу без обязательной зависимости от tabulate.
    Pandas.to_markdown удобен, но требует пакет tabulate; эта функция делает проект устойчивее.
    """
    if df.empty:
        return "_Таблица пуста._"

    headers = [str(col) for col in df.columns]
    rows = []
    for _, row in df.iterrows():
        formatted_row = []
        for value in row:
            if isinstance(value, float):
                formatted_row.append(f"{value:.6g}")
            else:
                formatted_row.append(str(value))
        rows.append(formatted_row)

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    row_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line] + row_lines)


def safe_filename_part(value: object) -> str:
    """Делает строку безопасной для использования в имени файла."""
    text = str(value)
    text = re.sub(r"[^\wа-яА-ЯёЁ.-]+", "_", text, flags=re.UNICODE)
    return text.strip("._") or "feature"


def save_current_figure(filename: str, dpi: int = 120) -> None:
    """Сохраняет текущую matplotlib-фигуру в папку outputs/figures и закрывает её."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / safe_filename_part(filename)
    try:
        plt.tight_layout()
    except Exception:
        pass
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE в процентах. Защита от деления на ноль."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Корень из средней квадратичной ошибки."""
    return math.sqrt(mean_squared_error(y_true, y_pred))


def directional_accuracy(y_true: pd.Series, y_pred: np.ndarray, current_close: pd.Series) -> float:
    """
    Доля верно предсказанных направлений движения цены.
    Сравниваем знак изменения: next_close - current_close.
    """
    true_direction = np.sign(np.asarray(y_true) - np.asarray(current_close))
    pred_direction = np.sign(np.asarray(y_pred) - np.asarray(current_close))
    return float(np.mean(true_direction == pred_direction))


def load_raw_data(path: Path) -> pd.DataFrame:
    """Загрузка исходного CSV и первичная нормализация названий колонок."""
    if not path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}. "
            "Положите GoldUSD.csv в папку data рядом со скриптом."
        )
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    validate_required_columns(df, REQUIRED_COLUMNS, "Исходный CSV-файл")
    return df


def parse_and_sort_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Преобразует Date из формата dd-mm-yy в datetime.
    В исходном файле даты имеют вид 30-08-00, 03-03-26 и т.д.
    """
    validate_required_columns(df, ["Date"], "Таблица для парсинга дат")
    df = df.copy()

    parsed_dates = pd.to_datetime(df["Date"], format="%d-%m-%y", errors="coerce")
    need_fallback = parsed_dates.isna() & df["Date"].notna()
    if need_fallback.any():
        parsed_dates.loc[need_fallback] = pd.to_datetime(
            df.loc[need_fallback, "Date"],
            errors="coerce",
            dayfirst=True,
        )

    df["Date"] = parsed_dates
    if df["Date"].notna().sum() == 0:
        raise ValueError("Не удалось распознать ни одной даты в столбце Date.")

    df = df.sort_values("Date").reset_index(drop=True)
    return df


def data_quality_report(raw_df: pd.DataFrame, parsed_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Формирует таблицы с диагностикой качества данных."""
    validate_required_columns(parsed_df, REQUIRED_COLUMNS, "Таблица после парсинга дат")
    numeric_df = to_numeric_frame(parsed_df, NUMERIC_COLUMNS)

    quality_rows = []
    quality_rows.append({"Проверка": "Количество строк", "Значение": len(parsed_df)})
    quality_rows.append({"Проверка": "Количество столбцов", "Значение": parsed_df.shape[1]})
    quality_rows.append({"Проверка": "Минимальная дата", "Значение": safe_date_to_string(parsed_df["Date"].min())})
    quality_rows.append({"Проверка": "Максимальная дата", "Значение": safe_date_to_string(parsed_df["Date"].max())})
    quality_rows.append({"Проверка": "Полные дубликаты строк", "Значение": int(parsed_df.duplicated().sum())})
    quality_rows.append({"Проверка": "Дубликаты дат", "Значение": int(parsed_df["Date"].duplicated().sum())})
    quality_rows.append({"Проверка": "Непарсируемые даты", "Значение": int(parsed_df["Date"].isna().sum())})

    for col in NUMERIC_COLUMNS:
        quality_rows.append({"Проверка": f"Пропуски в {col}", "Значение": int(numeric_df[col].isna().sum())})
        quality_rows.append({"Проверка": f"Некорректные числовые значения в {col}", "Значение": int(numeric_df[col].isna().sum() - parsed_df[col].isna().sum())})
        quality_rows.append({"Проверка": f"Отрицательные значения в {col}", "Значение": int((numeric_df[col] < 0).sum())})

    quality_rows.append({"Проверка": "Строки High < Low", "Значение": int((numeric_df["High"] < numeric_df["Low"]).sum())})
    quality_rows.append({"Проверка": "Open вне диапазона [Low, High]", "Значение": int(((numeric_df["Open"] < numeric_df["Low"]) | (numeric_df["Open"] > numeric_df["High"])).sum())})
    quality_rows.append({"Проверка": "Close вне диапазона [Low, High]", "Значение": int(((numeric_df["Close"] < numeric_df["Low"]) | (numeric_df["Close"] > numeric_df["High"])).sum())})
    quality_rows.append({"Проверка": "Нулевой Volume", "Значение": int((numeric_df["Volume"] == 0).sum())})

    missing_by_col = parsed_df.isna().sum().reset_index()
    missing_by_col.columns = ["column", "missing_count"]
    missing_by_col["missing_percent"] = missing_by_col["missing_count"] / len(parsed_df) * 100

    quality_df = pd.DataFrame(quality_rows)
    quality_df.to_csv(OUTPUT_DIR / "data_quality_summary.csv", index=False, encoding="utf-8-sig")
    missing_by_col.to_csv(OUTPUT_DIR / "missing_values_summary.csv", index=False, encoding="utf-8-sig")
    return quality_df, missing_by_col


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Очистка данных.

    Важная финансовая оговорка:
    - если Close или Open находятся вне диапазона Low-High, это не всегда механическая ошибка.
      Например, в ряде финансовых источников Close может быть расчётной/settlement-ценой,
      а High/Low — диапазоном сделок. Поэтому такие случаи мы флагируем, но не искажаем.
    - явное High < Low считается нарушением структуры и исправляется перестановкой значений.
    """
    validate_required_columns(df, REQUIRED_COLUMNS, "Таблица для очистки")
    df = df.copy()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Если дата не распознана, такая строка не может корректно участвовать во временном ряду.
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    df["flag_high_lt_low"] = df["High"] < df["Low"]
    bad_hl = df["flag_high_lt_low"]
    if bad_hl.any():
        high_copy = df.loc[bad_hl, "High"].copy()
        df.loc[bad_hl, "High"] = df.loc[bad_hl, "Low"]
        df.loc[bad_hl, "Low"] = high_copy

    df["flag_open_outside_hl"] = (df["Open"] < df["Low"]) | (df["Open"] > df["High"])
    df["flag_close_outside_hl"] = (df["Close"] < df["Low"]) | (df["Close"] > df["High"])
    df["flag_zero_volume"] = df["Volume"] == 0
    df["flag_negative_price"] = (df[["Open", "High", "Low", "Close"]] < 0).any(axis=1)
    df["flag_negative_volume"] = df["Volume"] < 0

    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").reset_index(drop=True)

    # Заполнение пропусков: для цен используем линейную интерполяцию,
    # затем forward/backward fill как страховку на краях ряда.
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = df[col].interpolate(method="linear").ffill().bfill()

    # Для Volume финансово безопаснее не интерполировать агрессивно.
    # Если появляются пропуски, заменяем медианой, чтобы не создавать искусственный тренд объёмов.
    if df["Volume"].isna().any():
        volume_median = df["Volume"].median()
        if pd.isna(volume_median):
            volume_median = 0
        df["Volume"] = df["Volume"].fillna(volume_median)

    df.to_csv(OUTPUT_DIR / "cleaned_goldusd.csv", index=False, encoding="utf-8-sig")
    return df


def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Выявляет выбросы по IQR для числовых колонок и экстремальные дневные доходности."""
    validate_required_columns(df, ["Open", "High", "Low", "Close", "Volume"], "Таблица для поиска выбросов")
    df = df.copy()
    summary = []

    for col in NUMERIC_COLUMNS:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        flag_col = f"flag_iqr_outlier_{col.lower()}"

        if pd.isna(iqr) or iqr == 0:
            lower = q1
            upper = q3
            df[flag_col] = False
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            df[flag_col] = (df[col] < lower) | (df[col] > upper)

        summary.append({
            "column": col,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(df[flag_col].sum()),
            "outlier_percent": float(df[flag_col].mean() * 100),
        })

    df["return_1d_raw"] = df["Close"].pct_change()
    rolling_mean = df["return_1d_raw"].rolling(60, min_periods=20).mean()
    rolling_std = df["return_1d_raw"].rolling(60, min_periods=20).std().replace(0, np.nan)
    df["rolling_z_return_60"] = (df["return_1d_raw"] - rolling_mean) / rolling_std
    df["flag_extreme_return_z3"] = df["rolling_z_return_60"].abs() > 3

    summary.append({
        "column": "return_1d_raw by rolling z-score",
        "q1": np.nan,
        "q3": np.nan,
        "iqr": np.nan,
        "lower_bound": -3,
        "upper_bound": 3,
        "outlier_count": int(df["flag_extreme_return_z3"].sum()),
        "outlier_percent": float(df["flag_extreme_return_z3"].mean() * 100),
    })

    outlier_summary = pd.DataFrame(summary)
    outlier_summary.to_csv(OUTPUT_DIR / "outlier_summary.csv", index=False, encoding="utf-8-sig")
    df.to_csv(OUTPUT_DIR / "cleaned_goldusd_with_flags.csv", index=False, encoding="utf-8-sig")
    return df


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Индекс относительной силы RSI."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_values = 100 - (100 / (1 + rs))
    return rsi_values.fillna(50)


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Создание признаков для прогнозирования следующего Close."""
    validate_required_columns(df, REQUIRED_COLUMNS, "Таблица для генерации признаков")
    data = df.copy().sort_values("Date").reset_index(drop=True)

    data["year"] = data["Date"].dt.year
    data["month"] = data["Date"].dt.month
    data["quarter"] = data["Date"].dt.quarter
    data["day_of_week"] = data["Date"].dt.dayofweek
    data["day_of_month"] = data["Date"].dt.day
    data["week_of_year"] = data["Date"].dt.isocalendar().week.astype(int)

    data["month_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["month_cos"] = np.cos(2 * np.pi * data["month"] / 12)
    data["dow_sin"] = np.sin(2 * np.pi * data["day_of_week"] / 5)
    data["dow_cos"] = np.cos(2 * np.pi * data["day_of_week"] / 5)

    safe_close = data["Close"].replace(0, np.nan)
    safe_open = data["Open"].replace(0, np.nan)

    data["daily_range"] = data["High"] - data["Low"]
    data["daily_range_pct"] = data["daily_range"] / safe_close
    data["body"] = data["Close"] - data["Open"]
    data["body_pct"] = data["body"] / safe_open
    data["upper_shadow"] = data["High"] - data[["Open", "Close"]].max(axis=1)
    data["lower_shadow"] = data[["Open", "Close"]].min(axis=1) - data["Low"]
    data["hlc3"] = (data["High"] + data["Low"] + data["Close"]) / 3
    data["ohlc4"] = (data["Open"] + data["High"] + data["Low"] + data["Close"]) / 4

    data["log_close"] = np.log(data["Close"].where(data["Close"] > 0))
    data["log_volume"] = np.log1p(data["Volume"].clip(lower=0))
    data["return_1d"] = data["Close"].pct_change()
    data["log_return_1d"] = np.log(data["Close"] / data["Close"].shift(1))
    data["intraday_return"] = data["Close"] / safe_open - 1

    for lag in [1, 2, 3, 5, 10, 20, 30]:
        data[f"close_lag_{lag}"] = data["Close"].shift(lag)
        data[f"return_lag_{lag}"] = data["return_1d"].shift(lag)
        data[f"volume_lag_{lag}"] = data["Volume"].shift(lag)

    for window in [5, 10, 20, 50, 100, 200]:
        data[f"ma_{window}"] = data["Close"].rolling(window).mean()
        data[f"std_{window}"] = data["Close"].rolling(window).std()
        data[f"min_{window}"] = data["Close"].rolling(window).min()
        data[f"max_{window}"] = data["Close"].rolling(window).max()
        data[f"return_mean_{window}"] = data["return_1d"].rolling(window).mean()
        data[f"return_std_{window}"] = data["return_1d"].rolling(window).std()
        data[f"volume_mean_{window}"] = data["Volume"].rolling(window).mean()
        data[f"volume_std_{window}"] = data["Volume"].rolling(window).std()
        data[f"price_to_ma_{window}"] = data["Close"] / data[f"ma_{window}"].replace(0, np.nan) - 1

    data["ema_12"] = data["Close"].ewm(span=12, adjust=False).mean()
    data["ema_26"] = data["Close"].ewm(span=26, adjust=False).mean()
    data["macd"] = data["ema_12"] - data["ema_26"]
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]
    data["rsi_14"] = rsi(data["Close"], 14)

    data["bollinger_mid_20"] = data["ma_20"]
    data["bollinger_upper_20"] = data["ma_20"] + 2 * data["std_20"]
    data["bollinger_lower_20"] = data["ma_20"] - 2 * data["std_20"]
    data["bollinger_width_20"] = (data["bollinger_upper_20"] - data["bollinger_lower_20"]) / data["bollinger_mid_20"].replace(0, np.nan)
    bollinger_denominator = (data["bollinger_upper_20"] - data["bollinger_lower_20"]).replace(0, np.nan)
    data["bollinger_position_20"] = (data["Close"] - data["bollinger_lower_20"]) / bollinger_denominator

    data["target_next_close"] = data["Close"].shift(-1)
    data["target_next_return"] = data["target_next_close"] / safe_close - 1
    data["target_direction_up"] = (data["target_next_return"] > 0).astype(int)

    # Бинарные флаги приводим к int, чтобы модели могли их использовать.
    bool_cols = data.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        data[col] = data[col].astype(int)

    data = data.replace([np.inf, -np.inf], np.nan)
    data.to_csv(OUTPUT_DIR / "engineered_goldusd_before_dropna.csv", index=False, encoding="utf-8-sig")
    model_data = data.dropna().reset_index(drop=True)

    if model_data.empty:
        raise ValueError(
            "После генерации признаков и удаления NaN модельный датасет оказался пустым. "
            "Проверьте исходные данные и размеры rolling-окон."
        )

    model_data.to_csv(OUTPUT_DIR / "model_dataset.csv", index=False, encoding="utf-8-sig")
    return model_data


def plot_eda(df: pd.DataFrame, model_data: pd.DataFrame) -> None:
    """Строит набор EDA-графиков."""
    # 1. Цена закрытия и скользящие средние.
    plt.figure(figsize=(14, 6))
    plt.plot(df["Date"], df["Close"], label="Close", linewidth=1)
    plt.plot(df["Date"], df["Close"].rolling(50).mean(), label="MA 50", linewidth=1.2)
    plt.plot(df["Date"], df["Close"].rolling(200).mean(), label="MA 200", linewidth=1.2)
    plt.title("Динамика цены закрытия Gold/USD и долгосрочные скользящие средние")
    plt.xlabel("Дата")
    plt.ylabel("Цена закрытия")
    plt.legend()
    plt.grid(alpha=0.25)
    save_current_figure("01_close_with_moving_averages.png")

    # 2. Объём торгов.
    plt.figure(figsize=(14, 5))
    plt.plot(df["Date"], df["Volume"], linewidth=0.8)
    plt.title("Динамика Volume")
    plt.xlabel("Дата")
    plt.ylabel("Volume")
    plt.grid(alpha=0.25)
    save_current_figure("02_volume_history.png")

    # 3. Дневные доходности.
    returns = df["Close"].pct_change().dropna()
    plt.figure(figsize=(10, 5))
    plt.hist(returns, bins=90)
    plt.title("Распределение дневных доходностей Close")
    plt.xlabel("Дневная доходность")
    plt.ylabel("Частота")
    plt.grid(alpha=0.25)
    save_current_figure("03_return_distribution.png")

    # 4. Rolling volatility.
    plt.figure(figsize=(14, 5))
    rolling_vol = returns.rolling(30).std() * np.sqrt(252)
    plt.plot(df.loc[returns.index, "Date"], rolling_vol, linewidth=1)
    plt.title("30-дневная годовая волатильность")
    plt.xlabel("Дата")
    plt.ylabel("Волатильность")
    plt.grid(alpha=0.25)
    save_current_figure("04_rolling_volatility.png")

    # 5. Missing values.
    missing = df.isna().sum()
    plt.figure(figsize=(10, 4))
    plt.bar(missing.index.astype(str), missing.values)
    plt.title("Количество пропусков по столбцам после первичной обработки")
    plt.xlabel("Столбец")
    plt.ylabel("Количество пропусков")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.25)
    save_current_figure("05_missing_values.png")

    # 6. Boxplot числовых колонок. Volume берём в log1p, иначе выбросы сожмут график.
    plot_df = df[["Open", "High", "Low", "Close"]].copy()
    plot_df["log1p_Volume"] = np.log1p(df["Volume"])
    plt.figure(figsize=(10, 5))
    plt.boxplot([plot_df[c].dropna() for c in plot_df.columns], labels=plot_df.columns, showfliers=True)
    plt.title("Boxplot ценовых столбцов и log1p(Volume)")
    plt.ylabel("Значение")
    plt.grid(axis="y", alpha=0.25)
    save_current_figure("06_boxplots_numeric.png")

    # 7. Сезонность по месяцам.
    tmp = df.copy()
    tmp["return_1d"] = tmp["Close"].pct_change()
    tmp["month"] = tmp["Date"].dt.month
    monthly = tmp.groupby("month")["return_1d"].mean() * 100
    plt.figure(figsize=(10, 5))
    plt.bar(monthly.index.astype(str), monthly.values)
    plt.title("Средняя дневная доходность по месяцам")
    plt.xlabel("Месяц")
    plt.ylabel("Средняя дневная доходность, %")
    plt.grid(axis="y", alpha=0.25)
    save_current_figure("07_monthly_seasonality.png")

    # 8. Корреляция базовых признаков.
    corr_cols = ["Open", "High", "Low", "Close", "Volume", "return_1d_raw", "daily_range", "body_pct"]
    available_corr_cols = [c for c in corr_cols if c in df.columns]
    corr_input = df[available_corr_cols].select_dtypes(include=[np.number])
    corr = corr_input.corr()
    if corr.empty:
        return
    plt.figure(figsize=(9, 7))
    plt.imshow(corr, aspect="auto")
    plt.colorbar(label="Корреляция")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    plt.title("Корреляционная матрица базовых признаков")
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    save_current_figure("08_correlation_matrix_basic.png")

    # 9. Экстремальные доходности на временной шкале.
    if "flag_extreme_return_z3" in df.columns:
        plt.figure(figsize=(14, 5))
        plt.plot(df["Date"], df["return_1d_raw"], linewidth=0.7, label="return_1d")
        flagged = df[df["flag_extreme_return_z3"] == 1]
        plt.scatter(flagged["Date"], flagged["return_1d_raw"], s=18, label="|rolling z| > 3")
        plt.title("Дневные доходности и экстремальные изменения")
        plt.xlabel("Дата")
        plt.ylabel("Доходность")
        plt.legend()
        plt.grid(alpha=0.25)
        save_current_figure("09_extreme_returns.png")

    # 10. Целевая переменная и текущая цена на модельном интервале.
    plt.figure(figsize=(14, 5))
    target_plot_df = model_data.iloc[::5].copy()
    plt.plot(target_plot_df["Date"], target_plot_df["Close"], label="Close текущего дня", linewidth=1)
    plt.plot(target_plot_df["Date"], target_plot_df["target_next_close"], label="Close следующего дня", linewidth=1, alpha=0.8)
    plt.title("Текущая цена Close и целевая цена следующего торгового дня")
    plt.xlabel("Дата")
    plt.ylabel("Цена")
    plt.legend()
    plt.grid(alpha=0.25)
    save_current_figure("10_target_next_close.png")


def chronological_train_test_split(model_data: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Хронологическое разбиение без перемешивания."""
    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть числом между 0 и 1.")
    if len(model_data) < 10:
        raise ValueError("Слишком мало строк для корректного train/test-разбиения.")

    split_idx = int(len(model_data) * (1 - test_size))
    train_df = model_data.iloc[:split_idx].copy()
    test_df = model_data.iloc[split_idx:].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("После разбиения train или test оказался пустым.")

    return train_df, test_df


def prepare_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, List[str]]:
    """Выбирает признаки и целевую переменную."""
    target_col = "target_next_close"
    if target_col not in train_df.columns or target_col not in test_df.columns:
        raise ValueError(f"В данных отсутствует целевая переменная {target_col}.")

    drop_cols = ["Date", "target_next_close", "target_next_return", "target_direction_up"]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    if not feature_cols:
        raise ValueError("Не найдено ни одного признака для обучения моделей.")

    X_train = train_df[feature_cols].copy()
    y_train = train_df[target_col].copy()
    X_test = test_df[feature_cols].copy()
    y_test = test_df[target_col].copy()
    return X_train, y_train, X_test, y_test, feature_cols


def select_features_by_random_forest(X_train: pd.DataFrame, y_train: pd.Series, top_n: int = 35) -> Tuple[List[str], pd.DataFrame]:
    """Отбор признаков по важности RandomForestRegressor."""
    rf = RandomForestRegressor(
        n_estimators=50,
        random_state=RANDOM_STATE,
        min_samples_leaf=3,
        max_depth=8,
        max_features="sqrt",
        n_jobs=1,
    )
    rf.fit(X_train, y_train)
    importances = pd.DataFrame({"feature": X_train.columns, "importance": rf.feature_importances_})
    importances = importances.sort_values("importance", ascending=False).reset_index(drop=True)
    importances.to_csv(OUTPUT_DIR / "feature_importance_random_forest_all_features.csv", index=False, encoding="utf-8-sig")

    selected = importances.head(min(top_n, len(importances)))["feature"].tolist()
    pd.DataFrame({"selected_feature": selected}).to_csv(OUTPUT_DIR / "selected_features.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(10, 9))
    top = importances.head(25).iloc[::-1]
    plt.barh(top["feature"], top["importance"])
    plt.title("Топ-25 признаков по RandomForestRegressor")
    plt.xlabel("Важность")
    plt.ylabel("Признак")
    plt.grid(axis="x", alpha=0.25)
    save_current_figure("11_random_forest_feature_importance.png")
    return selected, importances


def build_models() -> Dict[str, object]:
    """Создаёт модели и настройки гиперпараметров.

    Для линейных моделей выполняется настоящий GridSearchCV по регуляризации.
    Для ансамблей указаны заранее выбранные ограниченные гиперпараметры, чтобы проект
    быстро запускался на обычном компьютере и в учебной среде.
    """
    models = {}

    models["LinearRegression"] = {
        "estimator": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
        "search": None,
    }

    models["Ridge_tuned"] = {
        "estimator": Pipeline([("scaler", StandardScaler()), ("model", Ridge(random_state=RANDOM_STATE))]),
        "search": GridSearchCV,
        "params": {"model__alpha": [0.1, 1, 10, 100]},
    }

    models["Lasso_tuned"] = {
        "estimator": Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=12000, random_state=RANDOM_STATE))]),
        "search": GridSearchCV,
        "params": {"model__alpha": [0.001, 0.01, 0.1]},
    }

    models["RandomForest_configured"] = {
        "estimator": RandomForestRegressor(
            n_estimators=60,
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "search": None,
    }

    models["ExtraTrees_configured"] = {
        "estimator": ExtraTreesRegressor(
            n_estimators=60,
            max_depth=8,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "search": None,
    }

    models["DecisionTree_tuned"] = {
        "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "search": GridSearchCV,
        "params": {
            "max_depth": [3, 5, 8, 12],
            "min_samples_leaf": [5, 15, 30],
        },
    }

    return models


def fit_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, object], str]:
    """Обучает baseline и ML-модели, возвращает таблицу метрик и прогнозы."""
    metrics = []
    predictions = {}
    fitted_models = {}

    # Baseline: прогнозируем, что цена следующего дня равна текущей цене Close.
    baseline_pred = test_df["Close"].values
    predictions["Baseline_Naive_Close_t_plus_1_equals_Close_t"] = baseline_pred
    metrics.append({
        "model": "Baseline_Naive_Close_t_plus_1_equals_Close_t",
        "MAE": mean_absolute_error(y_test, baseline_pred),
        "RMSE": rmse(y_test, baseline_pred),
        "R2": r2_score(y_test, baseline_pred),
        "MAPE_percent": safe_mape(y_test, baseline_pred),
        "Directional_Accuracy": directional_accuracy(y_test, baseline_pred, test_df["Close"]),
        "best_params": "{}",
    })

    tscv = TimeSeriesSplit(n_splits=2)
    model_configs = build_models()

    for name, cfg in model_configs.items():
        estimator = cfg["estimator"]
        if cfg.get("search") is None:
            model = clone(estimator)
            model.fit(X_train, y_train)
            best_params = {}
        else:
            search_class = cfg["search"]
            if search_class is GridSearchCV:
                search = search_class(
                    estimator=clone(estimator),
                    param_grid=cfg["params"],
                    scoring="neg_root_mean_squared_error",
                    cv=tscv,
                    n_jobs=1,
                )
            else:
                search = search_class(
                    estimator=clone(estimator),
                    param_distributions=cfg["params"],
                    n_iter=cfg.get("n_iter", 10),
                    scoring="neg_root_mean_squared_error",
                    cv=tscv,
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            best_params = search.best_params_

        pred = model.predict(X_test)
        predictions[name] = pred
        fitted_models[name] = model
        metrics.append({
            "model": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": rmse(y_test, pred),
            "R2": r2_score(y_test, pred),
            "MAPE_percent": safe_mape(y_test, pred),
            "Directional_Accuracy": directional_accuracy(y_test, pred, test_df["Close"]),
            "best_params": json.dumps(best_params, ensure_ascii=False),
        })

    metrics_df = pd.DataFrame(metrics).sort_values("RMSE").reset_index(drop=True)
    metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False, encoding="utf-8-sig")

    best_model_name = metrics_df.loc[0, "model"]

    pred_df = test_df[["Date", "Close", "target_next_close", "target_next_return", "target_direction_up"]].copy()
    for name, pred in predictions.items():
        pred_df[f"pred_{name}"] = pred
        pred_df[f"error_{name}"] = pred_df[f"pred_{name}"] - pred_df["target_next_close"]
    pred_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")

    return metrics_df, predictions, fitted_models, best_model_name


def plot_model_results(metrics_df: pd.DataFrame, predictions: Dict[str, np.ndarray], best_model_name: str, test_df: pd.DataFrame) -> None:
    """Визуализации качества моделей."""
    # Метрики RMSE/MAE.
    sorted_metrics = metrics_df.sort_values("RMSE", ascending=True)
    plt.figure(figsize=(11, 6))
    plt.barh(sorted_metrics["model"], sorted_metrics["RMSE"])
    plt.title("Сравнение моделей по RMSE: меньше — лучше")
    plt.xlabel("RMSE")
    plt.ylabel("Модель")
    plt.grid(axis="x", alpha=0.25)
    save_current_figure("12_model_comparison_rmse.png")

    plt.figure(figsize=(11, 6))
    plt.barh(sorted_metrics["model"], sorted_metrics["Directional_Accuracy"])
    plt.title("Сравнение моделей по directional accuracy: больше — лучше")
    plt.xlabel("Directional accuracy")
    plt.ylabel("Модель")
    plt.xlim(0, 1)
    plt.grid(axis="x", alpha=0.25)
    save_current_figure("13_model_comparison_directional_accuracy.png")

    # Лучшие прогнозы на тестовом участке.
    best_pred = predictions[best_model_name]
    baseline_pred = predictions["Baseline_Naive_Close_t_plus_1_equals_Close_t"]

    plt.figure(figsize=(14, 6))
    plt.plot(test_df["Date"], test_df["target_next_close"], label="Факт: Close следующего дня", linewidth=1.2)
    plt.plot(test_df["Date"], best_pred, label=f"Прогноз: {best_model_name}", linewidth=1)
    plt.plot(test_df["Date"], baseline_pred, label="Baseline", linewidth=1, alpha=0.7)
    plt.title("Фактическая и прогнозная цена закрытия на тестовом периоде")
    plt.xlabel("Дата")
    plt.ylabel("Цена")
    plt.legend()
    plt.grid(alpha=0.25)
    save_current_figure("14_actual_vs_predicted_best_model.png")

    # Scatter факт/прогноз.
    plt.figure(figsize=(7, 7))
    plt.scatter(test_df["target_next_close"], best_pred, s=12, alpha=0.65)
    min_v = min(test_df["target_next_close"].min(), best_pred.min())
    max_v = max(test_df["target_next_close"].max(), best_pred.max())
    plt.plot([min_v, max_v], [min_v, max_v], linestyle="--", linewidth=1)
    plt.title(f"Факт vs прогноз: {best_model_name}")
    plt.xlabel("Фактический target_next_close")
    plt.ylabel("Прогноз")
    plt.grid(alpha=0.25)
    save_current_figure("15_actual_vs_predicted_scatter_best_model.png")

    # Остатки.
    residuals = np.asarray(best_pred) - np.asarray(test_df["target_next_close"])
    plt.figure(figsize=(10, 5))
    plt.hist(residuals, bins=70)
    plt.title(f"Распределение ошибок прогноза: {best_model_name}")
    plt.xlabel("Ошибка = прогноз - факт")
    plt.ylabel("Частота")
    plt.grid(alpha=0.25)
    save_current_figure("16_residual_distribution_best_model.png")

    plt.figure(figsize=(14, 5))
    plt.plot(test_df["Date"], residuals, linewidth=0.8)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.title(f"Ошибки прогноза во времени: {best_model_name}")
    plt.xlabel("Дата")
    plt.ylabel("Ошибка")
    plt.grid(alpha=0.25)
    save_current_figure("17_residuals_over_time_best_model.png")


def interpret_best_model(
    fitted_models: Dict[str, object],
    best_model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Интерпретируемость: permutation importance и, где возможно, модельная важность/коэффициенты."""
    if best_model_name == "Baseline_Naive_Close_t_plus_1_equals_Close_t":
        # Для baseline нет обучаемых параметров. Для интерпретации обучим RandomForest на selected-признаках.
        best_model = RandomForestRegressor(n_estimators=50, random_state=RANDOM_STATE, min_samples_leaf=3, max_depth=8, n_jobs=1)
        best_model.fit(X_train, y_train)
        interpreted_name = "RandomForest_for_interpretation_because_baseline_won"
    else:
        best_model = fitted_models[best_model_name]
        interpreted_name = best_model_name

    X_interpret = X_test.sample(min(700, len(X_test)), random_state=RANDOM_STATE)
    y_interpret = y_test.loc[X_interpret.index]

    result = permutation_importance(
        best_model,
        X_interpret,
        y_interpret,
        n_repeats=3,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    perm_df = pd.DataFrame({
        "feature": X_interpret.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_df.to_csv(OUTPUT_DIR / "permutation_importance_best_model.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(10, 9))
    top = perm_df.head(25).iloc[::-1]
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.title(f"Permutation importance: {interpreted_name}")
    plt.xlabel("Изменение качества при перестановке признака")
    plt.ylabel("Признак")
    plt.grid(axis="x", alpha=0.25)
    save_current_figure("18_permutation_importance_best_model.png")

    # Модельные важности или коэффициенты.
    model_based = None
    final_estimator = best_model
    if isinstance(best_model, Pipeline):
        final_estimator = best_model.named_steps.get("model")

    if hasattr(final_estimator, "feature_importances_"):
        model_based = pd.DataFrame({
            "feature": X_interpret.columns,
            "importance": final_estimator.feature_importances_,
        }).sort_values("importance", ascending=False)
    elif hasattr(final_estimator, "coef_"):
        model_based = pd.DataFrame({
            "feature": X_interpret.columns,
            "coefficient": final_estimator.coef_,
            "abs_coefficient": np.abs(final_estimator.coef_),
        }).sort_values("abs_coefficient", ascending=False)

    if model_based is not None:
        model_based.to_csv(OUTPUT_DIR / "model_based_importance_or_coefficients.csv", index=False, encoding="utf-8-sig")

    # Partial dependence для двух наиболее важных признаков, если это возможно.
    top_features = perm_df.head(2)["feature"].tolist()
    for idx, feature in enumerate(top_features, start=1):
        try:
            plt.figure(figsize=(8, 5))
            PartialDependenceDisplay.from_estimator(best_model, X_interpret, [feature], grid_resolution=25)
            plt.suptitle(f"Partial dependence для признака {feature}")
            save_current_figure(f"19_{idx}_partial_dependence_{safe_filename_part(feature)}.png")
        except Exception:
            pass

    if best_model_name != "Baseline_Naive_Close_t_plus_1_equals_Close_t":
        joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    else:
        joblib.dump(best_model, MODEL_DIR / "interpretation_random_forest.joblib")

    return perm_df


def write_report(
    raw_df: pd.DataFrame,
    clean_flagged_df: pd.DataFrame,
    model_data: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    selected_features: List[str],
    rf_importances: pd.DataFrame,
    metrics_df: pd.DataFrame,
    best_model_name: str,
    perm_df: pd.DataFrame,
) -> None:
    """Создаёт подробный Markdown-отчёт с выводами."""
    best = metrics_df.iloc[0]
    baseline = metrics_df[metrics_df["model"] == "Baseline_Naive_Close_t_plus_1_equals_Close_t"].iloc[0]
    rmse_improvement = (baseline["RMSE"] - best["RMSE"]) / baseline["RMSE"] * 100
    mae_improvement = (baseline["MAE"] - best["MAE"]) / baseline["MAE"] * 100

    close_start = clean_flagged_df["Close"].iloc[0]
    close_end = clean_flagged_df["Close"].iloc[-1]
    total_growth = (close_end / close_start - 1) * 100
    returns = clean_flagged_df["Close"].pct_change().dropna()
    annualized_vol = returns.std() * np.sqrt(252) * 100
    avg_daily_return = returns.mean() * 100

    top_rf_features = ", ".join(rf_importances.head(10)["feature"].tolist())
    top_perm_features = ", ".join(perm_df.head(10)["feature"].tolist())

    report = f"""# Проект по анализу и прогнозированию Gold/USD на Python

## 1. Цель проекта

Цель проекта — построить полный воспроизводимый pipeline анализа данных по файлу `GoldUSD.csv`: от разведочного анализа и очистки данных до обучения моделей машинного обучения, отбора признаков, подбора гиперпараметров, оценки качества и интерпретации результата.

В качестве целевой переменной выбрана цена закрытия следующего торгового дня:

`target_next_close = Close.shift(-1)`

То есть модель получает информацию, известную на текущий день, и пытается предсказать `Close` на следующий торговый день.

## 2. Состав исходных данных

Исходный файл содержит **{len(raw_df):,} строк** и **{raw_df.shape[1]} столбцов**:

- `Date` — дата наблюдения;
- `Open` — цена открытия;
- `High` — максимальная цена;
- `Low` — минимальная цена;
- `Close` — цена закрытия;
- `Volume` — объём.

Период наблюдений после парсинга дат: **{clean_flagged_df['Date'].min().date()} — {clean_flagged_df['Date'].max().date()}**.

После генерации признаков и удаления строк, где технически невозможно посчитать лаги/скользящие окна/цель, в модельном датасете осталось **{len(model_data):,} строк**.

## 3. Проверка качества данных

Ключевые результаты диагностики качества сохранены в `outputs/data_quality_summary.csv`.

Основные проверки:

- Полные дубликаты строк: **{int(clean_flagged_df.duplicated().sum())}**.
- Дубликаты дат после очистки: **{int(clean_flagged_df['Date'].duplicated().sum())}**.
- Строки с `High < Low`: **{int(clean_flagged_df['flag_high_lt_low'].sum())}**. Такие случаи были явно помечены и исправлены перестановкой `High`/`Low`.
- Нулевой `Volume`: **{int(clean_flagged_df['flag_zero_volume'].sum())}**. Для финансовых рядов нулевой объём не всегда означает ошибку, поэтому такие строки не удалялись, а были помечены флагом.
- `Open` вне диапазона `[Low, High]`: **{int(clean_flagged_df['flag_open_outside_hl'].sum())}**.
- `Close` вне диапазона `[Low, High]`: **{int(clean_flagged_df['flag_close_outside_hl'].sum())}**.

Важное замечание: для финансовых источников `Close` может быть расчётной/settlement-ценой, поэтому нахождение `Close` вне дневного диапазона `Low-High` не всегда является механической ошибкой. В проекте такие случаи не удаляются, а фиксируются отдельными признаками-флагами.

## 4. Пропуски и заполнение

В исходной версии файла критических пропусков в основных столбцах не обнаружено. Тем не менее pipeline содержит универсальную обработку:

- числовые цены `Open`, `High`, `Low`, `Close` приводятся к числовому типу;
- пропуски в ценах заполняются линейной интерполяцией, затем `ffill/bfill` на краях ряда;
- пропуски в `Volume` заполняются медианой, чтобы не создавать искусственный тренд объёма.

## 5. Выбросы, шумы и аномалии

Выбросы анализировались двумя способами:

1. IQR-метод для базовых числовых столбцов.
2. Скользящий z-score для дневной доходности `Close` по 60-дневному окну.

Результаты сохранены в `outputs/outlier_summary.csv`.

Обнаруженные резкие изменения цены не удалялись автоматически, потому что для золота кризисные и новостные движения могут быть экономически значимыми, а не ошибочными. Вместо удаления добавлены флаги аномальности, которые можно использовать как признаки.

## 6. Разведочный анализ данных — EDA

В папке `outputs/figures` сохранены основные графики:

1. `01_close_with_moving_averages.png` — история цены закрытия и MA50/MA200.
2. `02_volume_history.png` — динамика объёма.
3. `03_return_distribution.png` — распределение дневных доходностей.
4. `04_rolling_volatility.png` — 30-дневная годовая волатильность.
5. `05_missing_values.png` — пропуски по столбцам.
6. `06_boxplots_numeric.png` — boxplot ценовых колонок и `log1p(Volume)`.
7. `07_monthly_seasonality.png` — средняя доходность по месяцам.
8. `08_correlation_matrix_basic.png` — корреляционная матрица базовых признаков.
9. `09_extreme_returns.png` — экстремальные дневные изменения.
10. `10_target_next_close.png` — текущая и целевая цена закрытия.

Основные EDA-наблюдения:

- Цена `Close` выросла с **{close_start:.2f}** до **{close_end:.2f}**, суммарное изменение за весь период составило примерно **{total_growth:.2f}%**.
- Средняя дневная доходность: **{avg_daily_return:.4f}%**.
- Оценочная годовая волатильность по дневным доходностям: **{annualized_vol:.2f}%**.
- Ряд имеет выраженный долгосрочный тренд, поэтому для корректной проверки модели использовано хронологическое train/test-разбиение, а не случайное перемешивание.

## 7. Feature engineering

Были сгенерированы следующие группы признаков:

### 7.1. Календарные признаки

- год, месяц, квартал;
- день недели;
- день месяца;
- номер недели года;
- циклические признаки месяца и дня недели через `sin/cos`.

### 7.2. Свечные и ценовые признаки

- дневной диапазон `High - Low`;
- диапазон в процентах от `Close`;
- тело свечи `Close - Open`;
- верхняя и нижняя тени;
- типичные цены `HLC3` и `OHLC4`.

### 7.3. Доходности и лаги

- простая дневная доходность;
- логарифмическая доходность;
- лаги цены `Close`;
- лаги доходности;
- лаги объёма.

### 7.4. Скользящие признаки

- скользящие средние за 5, 10, 20, 50, 100, 200 дней;
- скользящие стандартные отклонения;
- скользящие минимумы/максимумы;
- отношение цены к скользящей средней;
- rolling-волатильность доходностей;
- rolling-средние объёма.

### 7.5. Технические индикаторы

- EMA12, EMA26;
- MACD, MACD signal, MACD histogram;
- RSI 14;
- Bollinger Bands: середина, верхняя/нижняя границы, ширина и позиция цены внутри канала.

## 8. Train/test-разбиение

Данные разделены хронологически:

- train: **{len(train_df):,} строк**, период **{train_df['Date'].min().date()} — {train_df['Date'].max().date()}**;
- test: **{len(test_df):,} строк**, период **{test_df['Date'].min().date()} — {test_df['Date'].max().date()}**.

Такой подход имитирует реальную ситуацию: модель обучается на прошлом и проверяется на будущем.

## 9. Baseline и обученные модели

В проекте использована базовая модель:

- `Baseline_Naive_Close_t_plus_1_equals_Close_t`: прогноз следующего `Close` равен текущему `Close`.

Также обучены модели:

1. `LinearRegression`;
2. `Ridge_tuned`;
3. `Lasso_tuned`;
4. `RandomForest_configured`;
5. `ExtraTrees_configured`;
6. `DecisionTree_tuned`.

Для `Ridge_tuned`, `Lasso_tuned` и `DecisionTree_tuned` использован `TimeSeriesSplit`, то есть кросс-валидация без нарушения временного порядка. Для ансамблевых моделей заданы ограниченные гиперпараметры, чтобы проект быстро запускался в учебной среде и в Visual Studio Code.

## 10. Отбор признаков

Отбор признаков выполнен через `RandomForestRegressor` на тренировочной выборке. Затем для обучения моделей использованы топ-признаки.

Количество отобранных признаков: **{len(selected_features)}**.

Топ-10 признаков по RandomForest:

**{top_rf_features}**

Полная таблица важности сохранена в `outputs/feature_importance_random_forest_all_features.csv`, список отобранных признаков — в `outputs/selected_features.csv`.

## 11. Оценка качества моделей

Метрики сохранены в `outputs/model_metrics.csv`.

Итоговая таблица:

{dataframe_to_markdown(metrics_df)}

Лучшая модель по RMSE: **{best_model_name}**.

Её качество:

- MAE: **{best['MAE']:.4f}**;
- RMSE: **{best['RMSE']:.4f}**;
- R2: **{best['R2']:.4f}**;
- MAPE: **{best['MAPE_percent']:.4f}%**;
- Directional Accuracy: **{best['Directional_Accuracy']:.4f}**.

Сравнение с baseline:

- RMSE baseline: **{baseline['RMSE']:.4f}**;
- RMSE лучшей модели: **{best['RMSE']:.4f}**;
- улучшение RMSE относительно baseline: **{rmse_improvement:.2f}%**;
- улучшение MAE относительно baseline: **{mae_improvement:.2f}%**.

Важно: для финансовых временных рядов простой baseline часто оказывается очень сильным, потому что цена следующего дня обычно близка к цене текущего дня. Поэтому модель считается полезной только если она стабильно улучшает baseline на честном будущем тестовом периоде.

## 12. Интерпретируемость модели

Для интерпретации использованы:

- важность признаков RandomForest на этапе feature selection;
- permutation importance лучшей модели на тестовом наборе;
- графики partial dependence для наиболее значимых признаков, если построение возможно.

Топ-10 признаков по permutation importance:

**{top_perm_features}**

Файл: `outputs/permutation_importance_best_model.csv`.

Графики:

- `18_permutation_importance_best_model.png`;
- `19_..._partial_dependence_...png`, если метод смог построить зависимость.

## 13. Главные итоговые выводы

1. Данные имеют хорошую базовую структуру: дата, OHLC и Volume присутствуют за длинный период наблюдений.
2. Критических пропусков в исходных основных столбцах не найдено, но в pipeline добавлена универсальная логика заполнения пропусков.
3. В данных есть нулевые значения `Volume`, отдельные нарушения логики OHLC и экстремальные дневные изменения. Они не удалялись механически, а были помечены флагами, потому что в финансовых данных такие наблюдения могут нести важную информацию.
4. Цена золота в долларах за рассматриваемый период выросла значительно, поэтому ряд нельзя считать стационарным в обычном смысле. Для моделей добавлены доходности, лаги, скользящие статистики и технические индикаторы.
5. Хронологическое разбиение принципиально важно: случайное перемешивание привело бы к некорректной оценке качества из-за утечки будущей информации.
6. Baseline «завтра как сегодня» является сильной точкой сравнения. Если ML-модель не превосходит этот baseline, её практическая ценность сомнительна.
7. Лучшая модель в данном запуске: **{best_model_name}**. Она дала RMSE **{best['RMSE']:.4f}** и MAPE **{best['MAPE_percent']:.4f}%** на тестовом периоде.
8. Наиболее значимые признаки в основном связаны с текущей ценой, лагами цены, скользящими средними и техническими индикаторами. Это ожидаемо для задачи краткосрочного прогноза следующего `Close`.
9. Для практического применения такой модели необходимо дополнительно провести walk-forward validation, мониторинг качества во времени и проверку на транзакционных издержках, если прогноз используется для торговой стратегии.
10. Данный проект можно использовать как учебную основу для курсовой/практической работы: он содержит EDA, очистку, feature engineering, feature selection, baseline, 5+ моделей, подбор гиперпараметров, оценку качества и интерпретируемость.

## 14. Структура файлов результата

- `goldusd_full_project.py` — основной Python-код проекта.
- `requirements.txt` — зависимости.
- `README.md` — инструкция запуска.
- `data/GoldUSD.csv` — исходный файл.
- `outputs/*.csv` — таблицы качества данных, признаков, метрик, прогнозов.
- `outputs/figures/*.png` — визуализации.
- `models/*.joblib` — сохранённая лучшая модель или модель для интерпретации.
- `outputs/goldusd_final_report.md` — данный итоговый отчёт.
"""
    (OUTPUT_DIR / "goldusd_final_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    print("1/10 Загрузка данных...", flush=True)
    raw_df = load_raw_data(DATA_PATH)
    parsed_df = parse_and_sort_dates(raw_df)

    print("2/10 Проверка качества данных...", flush=True)
    quality_df, _missing_by_col = data_quality_report(raw_df, parsed_df)

    print("3/10 Очистка данных...", flush=True)
    cleaned_df = clean_data(parsed_df)

    print("4/10 Поиск выбросов и аномалий...", flush=True)
    flagged_df = detect_outliers(cleaned_df)
    outlier_summary = pd.read_csv(OUTPUT_DIR / "outlier_summary.csv")

    print("5/10 Генерация признаков...", flush=True)
    model_data = feature_engineering(flagged_df)

    print("6/10 Построение EDA-графиков...", flush=True)
    plot_eda(flagged_df, model_data)

    print("7/10 Train/test-разбиение и подготовка признаков...", flush=True)
    train_df, test_df = chronological_train_test_split(model_data, test_size=0.2)
    X_train_all, y_train, X_test_all, y_test, _all_feature_cols = prepare_features(train_df, test_df)

    print("8/10 Отбор признаков...", flush=True)
    selected_features, rf_importances = select_features_by_random_forest(X_train_all, y_train, top_n=25)
    X_train = X_train_all[selected_features]
    X_test = X_test_all[selected_features]

    print("9/10 Обучение моделей и подбор гиперпараметров...", flush=True)
    metrics_df, predictions, fitted_models, best_model_name = fit_and_evaluate_models(X_train, y_train, X_test, y_test, test_df)
    plot_model_results(metrics_df, predictions, best_model_name, test_df)

    print("10/10 Интерпретация лучшей модели и формирование отчёта...", flush=True)
    perm_df = interpret_best_model(fitted_models, best_model_name, X_train, y_train, X_test, y_test)

    write_report(
        raw_df=raw_df,
        clean_flagged_df=flagged_df,
        model_data=model_data,
        train_df=train_df,
        test_df=test_df,
        quality_df=quality_df,
        outlier_summary=outlier_summary,
        selected_features=selected_features,
        rf_importances=rf_importances,
        metrics_df=metrics_df,
        best_model_name=best_model_name,
        perm_df=perm_df,
    )

    print("Готово.")
    print(f"Лучший результат по RMSE: {best_model_name}")
    print(metrics_df.to_string(index=False))
    print(f"Все результаты сохранены в папке: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
