from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.core.data_manager import clean_cardio_dataframe, load_tabular_file


def run_patient_clustering(
    file_path: str | Path,
    n_clusters: int = 3,
    random_state: int = 42,
    clean_cardio: bool = True,
    max_samples: int = 10000,
):
    if n_clusters < 2:
        raise ValueError("Кількість кластерів має бути не менше 2.")

    raw_df = load_tabular_file(file_path)
    df = clean_cardio_dataframe(raw_df) if clean_cardio else raw_df.copy()

    numeric_cols = [col for col in df.columns if col != "cardio"]
    features_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce").dropna()

    if len(features_df) < n_clusters:
        raise ValueError("Недостатньо рядків даних для заданої кількості кластерів.")

    if max_samples and len(features_df) > max_samples:
        features_df = features_df.sample(n=max_samples, random_state=random_state).copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features_df.to_numpy(dtype=np.float32))

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    sil_score = float(silhouette_score(X_scaled, labels)) if len(np.unique(labels)) > 1 else 0.0

    profile_df = features_df.copy()
    profile_df["cluster"] = labels
    if "cardio" in df.columns:
        profile_df["cardio"] = pd.to_numeric(df.loc[features_df.index, "cardio"], errors="coerce")

    cluster_summary = profile_df.groupby("cluster").mean(numeric_only=True)

    return {
        "model": kmeans,
        "scaler": scaler,
        "labels": labels,
        "X_scaled": X_scaled,
        "features_df": features_df,
        "feature_cols": numeric_cols,
        "silhouette": sil_score,
        "cluster_summary": cluster_summary,
        "inertia": float(kmeans.inertia_),
    }