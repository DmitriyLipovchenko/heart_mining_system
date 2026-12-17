from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_tabular_file(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {path}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", errors="replace") as f:
            first_line = f.readline()
        sep = ";" if first_line.count(";") >= first_line.count(",") else ","
        return pd.read_csv(path, sep=sep)

    raise ValueError(f"Непідтримуваний формат файлу: {suffix}. Використовуйте .csv, .xlsx або .xls.")


def clean_cardio_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    if "age" in cleaned.columns and "age_years" not in cleaned.columns:
        cleaned["age_years"] = cleaned["age"] / 365.25
        cleaned = cleaned.drop(columns=["age"])

    required_cols = {"height", "weight", "ap_hi", "ap_lo"}
    if required_cols.issubset(cleaned.columns):
        cleaned = cleaned[
            (cleaned["height"].between(120, 230))
            & (cleaned["weight"].between(35, 250))
            & (cleaned["ap_hi"].between(70, 260))
            & (cleaned["ap_lo"].between(40, 180))
            & (cleaned["ap_hi"] > cleaned["ap_lo"])
        ].copy()

    return cleaned


def prepare_classification_data(
    file_path: str | Path,
    target_col: str = "cardio",
    test_size: float = 0.2,
    random_state: int = 42,
    clean_cardio: bool = True,
):
    raw_df = load_tabular_file(file_path)
    df = clean_cardio_dataframe(raw_df) if clean_cardio else raw_df.copy()

    if target_col not in df.columns:
        raise ValueError(f"Цільову колонку '{target_col}' не знайдено в датасеті.")

    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target_col], errors="coerce")

    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_mask].astype(np.float32)
    y = y.loc[valid_mask].astype(np.float32)

    stratify_target = y if y.nunique() > 1 and len(y) >= 10 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train_scaled,
        X_test_scaled,
        y_train.to_numpy(),
        y_test.to_numpy(),
        scaler,
        feature_cols,
    )