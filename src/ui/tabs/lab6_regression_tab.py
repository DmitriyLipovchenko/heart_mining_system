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
from src.models.regression_nn import build_dnn_regressor, build_linear_regressor
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel, TrainingControlsBar


class _StopAfterEpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, stop_callable):
        super().__init__()
        self.stop_callable = stop_callable

    def on_epoch_end(self, epoch, logs=None):
        if callable(self.stop_callable) and self.stop_callable():
            self.model.stop_training = True


class RegressionLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.model: tf.keras.Model | None = None
        self.history_dict: dict = {}
        self.last_metrics: dict[str, float] = {}
        self.last_y_true: np.ndarray | None = None
        self.last_y_pred: np.ndarray | None = None
        self.active_arch: str = "linear"

        self._stop_requested = False
        self._is_training = False

        default_dataset = self.base_dir / "data" / "cardio_train.csv"
        self._build_ui(default_dataset)

    def _build_ui(self, default_dataset: Path):
        self.dataset_bar = DatasetBar(
            self,
            initial_path=default_dataset if default_dataset.exists() else None,
            default_target="ap_hi",
        )
        self.dataset_bar.pack(fill=tk.X)

        reg_params = ttk.Frame(self, padding=(0, 6))
        reg_params.pack(fill=tk.X)

        ttk.Label(reg_params, text="Архітектура регресії:").pack(side=tk.LEFT)
        self.arch_var = tk.StringVar(value="Лінійна регресія (Linear)")
        self.arch_combo = ttk.Combobox(
            reg_params,
            textvariable=self.arch_var,
            state="readonly",
            width=28,
            values=[
                "Лінійна регресія (Linear)",
                "Глибока мережа (DNN 64-32)",
            ],
        )
        self.arch_combo.pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(reg_params, text="Макс. рядків:").pack(side=tk.LEFT)
        self.max_rows_var = tk.StringVar(value="25000")
        ttk.Entry(reg_params, textvariable=self.max_rows_var, width=8).pack(side=tk.LEFT, padx=(4, 0))

        self.controls_bar = TrainingControlsBar(
            self,
            on_start=self._on_start_training,
            on_stop=self._on_stop_training,
            default_epochs="20",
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

        self.plot_panel = PlotPanel(main_pane, title="Криві помилки та порівняння прогнозів")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Журнал регресії та метрики")
        main_pane.add(self.log_panel, weight=2)

    def _prepare_regression_data(self, file_path: Path, target_col: str, max_rows: int):
        raw_df = load_tabular_file(file_path)
        df = (
            clean_cardio_dataframe(raw_df)
            if {"height", "weight", "ap_hi", "ap_lo"}.issubset(raw_df.columns)
            else raw_df.copy()
        )

        if target_col not in df.columns:
            raise ValueError(f"Цільову колонку '{target_col}' не знайдено у датасеті.")

        exclude_cols = {target_col}
        if target_col != "cardio" and "cardio" in df.columns:
            exclude_cols.add("cardio")

        feature_cols = [c for c in df.columns if c not in exclude_cols]
        if not feature_cols:
            raise ValueError("Не знайдено вхідних ознак для регресії.")

        X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target_col], errors="coerce")
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[valid_mask].astype(np.float32)
        y = y.loc[valid_mask].astype(np.float32)

        if max_rows and len(X) > max_rows:
            X = X.iloc[:max_rows].copy()
            y = y.iloc[:max_rows].copy()

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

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
            max_rows = int(self.max_rows_var.get().strip())
            if max_rows <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Некоректні параметри", "Епохи, batch size та макс. рядків мають бути додатними числами.")
            return

        is_dnn = "dnn" in self.arch_var.get().lower()
        self.active_arch = "dnn" if is_dnn else "linear"
        target_col = self.dataset_bar.get_target() or "ap_hi"

        self._stop_requested = False
        self._is_training = True
        self.controls_bar.set_training_state(True)
        self.controls_bar.set_status("Навчання регресійної моделі...")
        self.log_panel.append(
            f"Старт ({self.arch_var.get()}) | target='{target_col}', epochs={epochs}, batch={batch_size}"
        )

        threading.Thread(
            target=self._training_worker,
            args=(path, target_col, is_dnn, max_rows, epochs, batch_size),
            daemon=True,
        ).start()

    def _on_stop_training(self):
        if self._is_training:
            self._stop_requested = True
            self.controls_bar.set_status("Зупинка після епохи...")
            self.log_panel.append("Надіслано запит на зупинку навчання регресії.")

    def _training_worker(
        self,
        path: Path,
        target_col: str,
        is_dnn: bool,
        max_rows: int,
        epochs: int,
        batch_size: int,
    ):
        try:
            X_tr, X_te, y_tr, y_te, feature_cols = self._prepare_regression_data(
                file_path=path,
                target_col=target_col,
                max_rows=max_rows,
            )

            model = (
                build_dnn_regressor(input_dim=X_tr.shape[1])
                if is_dnn
                else build_linear_regressor(input_dim=X_tr.shape[1])
            )

            callbacks = [
                _StopAfterEpochCallback(lambda: self._stop_requested),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=5,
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
            preds = model.predict(X_te, verbose=0).reshape(-1)

            self.model = model
            self.history_dict = history.history
            self.last_metrics = metrics
            self.last_y_true = y_te
            self.last_y_pred = preds

            m_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.log_panel.append(f"Завершено ({len(feature_cols)} ознак). Тест: {m_str}")
            self.after(0, self._plot_regression_results)
            self.after(0, lambda: self.controls_bar.set_status("Навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка регресії: {exc}")
            self.after(0, lambda: self.controls_bar.set_status("Помилка"))
        finally:
            self._is_training = False
            self.after(0, lambda: self.controls_bar.set_training_state(False))

    def _plot_regression_results(self):
        fig = self.plot_panel.figure
        fig.clear()

        ax_mae = fig.add_subplot(1, 2, 1)
        ax_pred = fig.add_subplot(1, 2, 2)

        if "mae" in self.history_dict:
            ax_mae.plot(self.history_dict["mae"], label="Train MAE")
        if "val_mae" in self.history_dict:
            ax_mae.plot(self.history_dict["val_mae"], label="Val MAE")
        ax_mae.set_title("Середня абсолютна похибка (MAE)")
        ax_mae.set_xlabel("Epoch")
        ax_mae.legend()

        if self.last_y_true is not None and self.last_y_pred is not None:
            n_show = min(400, len(self.last_y_true))
            y_t = self.last_y_true[:n_show]
            y_p = self.last_y_pred[:n_show]
            ax_pred.scatter(y_t, y_p, alpha=0.5, s=14)
            min_v = float(min(y_t.min(), y_p.min()))
            max_v = float(max(y_t.max(), y_p.max()))
            ax_pred.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="red", label="Ідеал")
            ax_pred.set_title("Факт vs Прогноз")
            ax_pred.set_xlabel("Фактичне значення")
            ax_pred.set_ylabel("Прогноз")
            ax_pred.legend()

        fig.tight_layout()
        self.plot_panel.canvas.draw()

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте регресійну модель.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти регресійну модель",
            initialdir=str(models_dir),
            initialfile=f"regression_{self.active_arch}_lab6.keras",
            defaultextension=".keras",
            filetypes=[("Keras модель", "*.keras"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_keras_model(self.model, path)
            self.log_panel.append(f"Регресійну модель збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити регресійну модель",
            initialdir=str(models_dir),
            filetypes=[("Keras модель", "*.keras *.h5"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                self.model = load_keras_model(path)
                self.log_panel.append(f"Завантажено модель: {path}")
            except Exception as exc:
                messagebox.showerror("Помилка завантаження", str(exc))

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab6_regression_plot.png")
        txt_path = save_text_report(
            title="Звіт модуля функціональних залежностей / регресії (ЛР №6)",
            sections={
                "Архітектура": self.arch_var.get(),
                "Датасет": str(self.dataset_bar.get_path() or "Не вказано"),
                "Цільова змінна": self.dataset_bar.get_target(),
                "Метрики": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
            },
            output_path=reports_dir / "lab6_regression_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")