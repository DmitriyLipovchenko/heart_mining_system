import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def build_random_forest_model(
    n_estimators: int = 100,
    max_depth: int | None = 10,
    random_state: int = 42,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )


def build_gradient_boosted_trees_model(
    n_estimators: int = 100,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    random_state: int = 42,
) -> GradientBoostingClassifier:
    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
    )


def evaluate_tree_classifier(model, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_test).astype(int)
    y_pred = model.predict(X_test).astype(int)

    average_mode = "binary" if len(np.unique(y_true)) == 2 else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average_mode, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average_mode, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average=average_mode, zero_division=0)),
    }