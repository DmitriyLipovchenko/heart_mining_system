import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
from pathlib import Path
import tensorflow as tf

from src.core.data_manager import prepare_classification_data
from src.core.model_storage import save_keras_model
from src.models.base_nn import build_cardio_nn
from src.ui.main_window import run_application


def run_cli(base_dir: Path):
    print("TensorFlow version:", tf.__version__)
    data_path = base_dir / "data" / "cardio_train.csv"
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)

    X_train, X_test, y_train, y_test, _, feature_cols = prepare_classification_data(
        file_path=data_path,
        target_col="cardio",
        clean_cardio=True,
    )
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")

    model = build_cardio_nn(input_dim=X_train.shape[1])
    model.fit(X_train, y_train, epochs=25, batch_size=256, validation_split=0.15, verbose=1)

    eval_vals = model.evaluate(X_test, y_test, verbose=0)
    for name, val in zip(model.metrics_names, eval_vals):
        print(f"  {name}: {val:.4f}")

    saved_path = save_keras_model(model, models_dir / "cardio_nn_lab1.keras")
    print(f"Model saved to: {saved_path}")


def main():
    parser = argparse.ArgumentParser(description="Повноциклова система оцінки кардіоризиків")
    parser.add_argument("--cli", action="store_true", help="Запустити базовий консольний режим ЛР №1")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.cli:
        run_cli(base_dir)
    else:
        run_application(base_dir)


if __name__ == "__main__":
    main()