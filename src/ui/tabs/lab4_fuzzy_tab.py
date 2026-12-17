from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from src.core.data_manager import clean_cardio_dataframe, load_tabular_file
from src.core.model_storage import load_keras_model, save_keras_model
from src.core.report_writer import save_figure_report, save_text_report
from src.models.fuzzy_nn import (
    DefuzzyLayer,
    FuzzyLayer,
    build_fuzzy_classifier,
    build_fuzzy_regressor,
)
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel, TrainingControlsBar


class _StopAfterEpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, stop_callable):
        super().__init__()
        self.stop_callable = stop_callable

    def on_epoch_end(self, epoch, logs=None):
        if callable(self.stop_callable) and self.stop_callable():
            self.model.stop_training = True


class FuzzyLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.model: tf.keras.Model | None = None
        self.history_dict: dict = {}
        self.last_metrics: dict[str, float] = {}
        self.active_mode: str = "classification"

        self._stop_requested = False
        self._is_training = False

        default_dataset = self.base_dir / "data" / "cardio_train.csv"
        self._build_ui(default_dataset)

    def _build_ui(self, default_dataset: Path):
        self.dataset_bar = DatasetBar(
            self,
            initial_path=default_dataset if default_dataset.exists() else None,
            default_target="cardio",
        )
        self.dataset_bar.pack(fill=tk.X)

        fuzzy_params_frame = ttk.Frame(self, padding=(0, 6))
        fuzzy_params_frame.pack(fill=tk.X)

        ttk.Label(fuzzy_params_frame, text="Модель:").pack(side=tk.LEFT)
        self.model_type_var = tk.StringVar(value="Нечітка класифікація (Fuzzy + Defuzzy)")
        self.model_combo = ttk.Combobox(
            fuzzy_params_frame,
            textvariable=self.model_type_var,
            state="readonly",
            width=36,
            values=[
                "Нечітка класифікація (Fuzzy + Defuzzy)",
                "Нечітка регресія (Fuzzy + Defuzzy)",
            ],
        )
        self.model_combo.pack(side=tk.LEFT, padx=(4, 12))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_type_changed)

        ttk.Label(fuzzy_params_frame, text="Нечітких правил:").pack(side=tk.LEFT)
        self.rules_var = tk.StringVar(value="12")
        ttk.Entry(fuzzy_params_frame, textvariable=self.rules_var, width=6).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(fuzzy_params_frame, text="Макс. рядків:").pack(side=tk.LEFT)
        self.max_rows_var = tk.StringVar(value="15000")
        ttk.Entry(fuzzy_params_frame, textvariable=self.max_rows_var, width=8).pack(side=tk.LEFT, padx=(4, 0))

        self.controls_bar = TrainingControlsBar(
            self,
            on_start=self._on_start_training,
            on_stop=self._on_stop_training,
            default_epochs="15",
            default_batch="256",
        )
        self.controls_bar.pack(fill=tk.X)

        actions_frame = ttk.Frame(self, padding=(0, 2, 0, 8))
        actions_frame.pack(fill=tk.X)

        ttk.Button(actions_frame, text="Зберегти модель", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions_frame, text="Завантажити модель", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(actions_frame, text="Зберегти графік і звіт", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Графіки навчання нейро-нечіткої мережі")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Журнал нечіткого виведення та метрики")
        main_pane.add(self.log_panel, weight=2)

    def _on_model_type_changed(self, _event=None):
        selected = self.model_type_var.get()
        if "регресія" in selected.lower():
            if self.dataset_bar.get_target() == "cardio":
                self.dataset_bar.target_var.set("ap_hi")
            self.log_panel.append("Обрано модель №2: Нечітка регресія (прогноз безперервного показника).")
        else:
            if self.dataset_bar.get_target() == "ap_hi":
                self.dataset_bar.target_var.set("cardio")
            self.log_panel.append("Обрано модель №1: Нечітка класифікація.")

    def _prepare_fuzzy_data(self, file_path: Path, target_col: str, is_regression: bool, max_rows: int):
        raw_df = load_tabular_file(file_path)
        df = clean_cardio_dataframe(raw_df) if {"height", "weight", "ap_hi", "ap_lo"}.issubset(raw_df.columns) else raw_df.copy()

        if target_col not in df.columns:
            raise ValueError(f"Цільову колонку '{target_col}' не знайдено у файлі.")

        if is_regression:
            feature_cols = [c for c in df.columns if c not in {target_col, "cardio"}]
        else:
            feature_cols = [c for c in df.columns if c != target_col]

        if not feature_cols:
            raise ValueError("Не залишилося вхідних ознак після виключення цільової змінної.")

        X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target_col], errors="coerce")
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask].astype(np.float32)
        y = y.loc[valid_mask].astype(np.float32)

        if max_rows and len(X) > max_rows:
            X = X.iloc[:max_rows].copy()
            y = y.iloc[:max_rows].copy()

        stratify_arr = y if (not is_regression and y.nunique() > 1 and len(y) >= 10) else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_arr
        )

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        return X_tr_scaled, X_te_scaled, y_tr.to_numpy(), y_te.to_numpy(), feature_cols

    def _on_start_training(self):
        if self._is_training:
            return
        path = self.dataset_bar.get_path()
        if path is None:
            messagebox.showwarning("Немає даних", "Оберіть файл датасету (CSV або Excel).")
            return

        try:
            epochs, batch_size = self.controls_bar.get_params()
            fuzzy_rules = int(self.rules_var.get().strip())
            max_rows = int(self.max_rows_var.get().strip())
            if fuzzy_rules < 2 or max_rows <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Некоректні параметри",
                "Епохи, batch size та макс. рядків мають бути > 0, а нечітких правил >= 2.",
            )
            return

        is_regression = "регресія" in self.model_type_var.get().lower()
        target_col = self.dataset_bar.get_target() or ("ap_hi" if is_regression else "cardio")
        self.active_mode = "regression" if is_regression else "classification"

        self._stop_requested = False
        self._is_training = True
        self.controls_bar.set_training_state(True)
        self.controls_bar.set_status("Навчання нечіткої моделі...")
        self.log_panel.append(
            f"Старт ({self.model_type_var.get()}) | target='{target_col}', rules={fuzzy_rules}, epochs={epochs}"
        )

        threading.Thread(
            target=self._training_worker,
            args=(path, target_col, is_regression, fuzzy_rules, max_rows, epochs, batch_size),
            daemon=True,
        ).start()

    def _on_stop_training(self):
        if self._is_training:
            self._stop_requested = True
            self.controls_bar.set_status("Зупинка після епохи...")
            self.log_panel.append("Запит на зупинку навчання нечіткої моделі відправлено.")

    def _training_worker(
        self,
        path: Path,
        target_col: str,
        is_regression: bool,
        fuzzy_rules: int,
        max_rows: int,
        epochs: int,
        batch_size: int,
    ):
        try:
            X_tr, X_te, y_tr, y_te, feature_cols = self._prepare_fuzzy_data(
                file_path=path,
                target_col=target_col,
                is_regression=is_regression,
                max_rows=max_rows,
            )

            if is_regression:
                model = build_fuzzy_regressor(input_dim=X_tr.shape[1], fuzzy_rules=fuzzy_rules)
            else:
                model = build_fuzzy_classifier(input_dim=X_tr.shape[1], fuzzy_rules=fuzzy_rules)

            callbacks = [
                _StopAfterEpochCallback(lambda: self._stop_requested),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=4,
                    restore_best_weights=True,
                ),
            ]

            history = model.fit(
                X_tr,
                y_tr,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.15,
                callbacks=callbacks,
                verbose=0,
            )

            eval_vals = model.evaluate(X_te, y_te, verbose=0)
            metrics = {name: float(val) for name, val in zip(model.metrics_names, eval_vals)}

            self.model = model
            self.history_dict = history.history
            self.last_metrics = metrics

            metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.log_panel.append(f"Завершено ({len(feature_cols)} ознак). Тест: {metrics_str}")
            self.after(0, lambda: self._plot_fuzzy_history(self.history_dict, is_regression))
            self.after(0, lambda: self.controls_bar.set_status("Навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка: {exc}")
            self.after(0, lambda: self.controls_bar.set_status("Помилка"))
        finally:
            self._is_training = False
            self.after(0, lambda: self.controls_bar.set_training_state(False))

    def _plot_fuzzy_history(self, history_dict: dict, is_regression: bool):
        fig = self.plot_panel.figure
        fig.clear()

        ax1 = fig.add_subplot(1, 2, 1)
        ax2 = fig.add_subplot(1, 2, 2)

        if "loss" in history_dict:
            ax1.plot(history_dict["loss"], label="Train Loss")
        if "val_loss" in history_dict:
            ax1.plot(history_dict["val_loss"], label="Val Loss")
        ax1.set_title("Loss")
        ax1.set_xlabel("Epoch")
        ax1.legend()

        metric_key = "mae" if is_regression and "mae" in history_dict else "accuracy"
        if metric_key in history_dict:
            ax2.plot(history_dict[metric_key], label=f"Train {metric_key}")
        val_key = f"val_{metric_key}"
        if val_key in history_dict:
            ax2.plot(history_dict[val_key], label=f"Val {metric_key}")
        ax2.set_title(metric_key.upper())
        ax2.set_xlabel("Epoch")
        ax2.legend()

        fig.tight_layout()
        self.plot_panel.canvas.draw()

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте нечітку модель.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"fuzzy_{self.active_mode}_lab4.keras"
        path = filedialog.asksaveasfilename(
            title="Зберегти нечітку модель",
            initialdir=str(models_dir),
            initialfile=default_name,
            defaultextension=".keras",
            filetypes=[("Keras модель", "*.keras"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_keras_model(self.model, path)
            self.log_panel.append(f"Нечітку модель збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити нечітку модель",
            initialdir=str(models_dir),
            filetypes=[("Keras модель", "*.keras *.h5"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                custom_objs = {"FuzzyLayer": FuzzyLayer, "DefuzzyLayer": DefuzzyLayer}
                self.model = load_keras_model(path) if False else tf.keras.models.load_model(path, custom_objects=custom_objs)
                self.log_panel.append(f"Завантажено нечітку модель: {path}")
            except Exception as exc:
                messagebox.showerror("Помилка завантаження моделі", str(exc))

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab4_fuzzy_history.png")
        txt_path = save_text_report(
            title="Звіт модуля нейро-нечітких систем (ЛР №4)",
            sections={
                "Тип моделі": self.model_type_var.get(),
                "Датасет": str(self.dataset_bar.get_path() or "Не вказано"),
                "Цільова змінна": self.dataset_bar.get_target(),
                "Кількість нечітких правил": self.rules_var.get(),
                "Метрики": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
            },
            output_path=reports_dir / "lab4_fuzzy_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")