from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import tensorflow as tf

from src.core.data_manager import prepare_classification_data
from src.core.model_storage import load_keras_model, save_keras_model
from src.core.report_writer import save_figure_report, save_text_report
from src.models.base_nn import build_cardio_nn
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel, TrainingControlsBar


class _StopAfterEpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, stop_callable):
        super().__init__()
        self.stop_callable = stop_callable

    def on_epoch_end(self, epoch, logs=None):
        if callable(self.stop_callable) and self.stop_callable():
            self.model.stop_training = True


class ClassificationLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.feature_cols: list[str] = []

        self.model: tf.keras.Model | None = None
        self.history_dict: dict = {}
        self.last_metrics: dict[str, float] = {}

        self._stop_requested = False
        self._is_training = False

        default_dataset = self.base_dir / "data" / "cardio_train.csv"
        self._build_ui(default_dataset)

        if default_dataset.exists():
            self._load_dataset(default_dataset)

    def _build_ui(self, default_dataset: Path):
        self.dataset_bar = DatasetBar(
            self,
            initial_path=default_dataset if default_dataset.exists() else None,
            default_target="cardio",
            on_file_selected=self._load_dataset,
        )
        self.dataset_bar.pack(fill=tk.X)

        self.controls_bar = TrainingControlsBar(
            self,
            on_start=self._on_start_training,
            on_stop=self._on_stop_training,
            default_epochs="25",
            default_batch="256",
        )
        self.controls_bar.pack(fill=tk.X)

        actions_frame = ttk.Frame(self, padding=(0, 2, 0, 8))
        actions_frame.pack(fill=tk.X)

        ttk.Button(actions_frame, text="Зберегти модель", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions_frame, text="Завантажити модель", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(actions_frame, text="Зберегти графік і звіт у файл", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Криві навчання (Loss / Accuracy)")
        main_pane.add(self.plot_panel, weight=3)

        right_pane = ttk.Frame(main_pane)
        main_pane.add(right_pane, weight=2)

        self.log_panel = LogPanel(right_pane, title="Журнал навчання та метрики")
        self.log_panel.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        risk_box = ttk.Labelframe(right_pane, text="Швидка скринінгова оцінка ризику пацієнта", padding=8)
        risk_box.pack(fill=tk.X)
        self._build_patient_risk_form(risk_box)

    def _build_patient_risk_form(self, parent: ttk.Labelframe):
        grid = ttk.Frame(parent)
        grid.pack(fill=tk.X)

        defaults = {
            "age_years": ("Вік (років):", "52"),
            "gender": ("Стать (1=Ж, 2=Ч):", "2"),
            "height": ("Зріст (см):", "180"),
            "weight": ("Вага (кг):", "82"),
            "ap_hi": ("АТ систолічний:", "130"),
            "ap_lo": ("АТ діастолічний:", "85"),
            "cholesterol": ("Холестерин (1..3):", "1"),
            "gluc": ("Глюкоза (1..3):", "1"),
            "smoke": ("Куріння (0/1):", "0"),
            "alco": ("Алкоголь (0/1):", "0"),
            "active": ("Активність (0/1):", "1"),
        }
        self.patient_vars: dict[str, tk.StringVar] = {}

        for idx, (key, (label_text, default_val)) in enumerate(defaults.items()):
            row = idx // 2
            col = (idx % 2) * 2
            ttk.Label(grid, text=label_text).grid(row=row, column=col, sticky=tk.W, padx=(0, 4), pady=2)
            var = tk.StringVar(value=default_val)
            self.patient_vars[key] = var
            ttk.Entry(grid, textvariable=var, width=8).grid(row=row, column=col + 1, sticky=tk.W, padx=(0, 10), pady=2)

        btn_row = ttk.Frame(parent, padding=(0, 6, 0, 0))
        btn_row.pack(fill=tk.X)

        ttk.Button(btn_row, text="Оцінити ризик", command=self._on_predict_patient).pack(side=tk.LEFT, padx=(0, 8))
        self.risk_result_var = tk.StringVar(value="Ризик: ще не розраховано")
        ttk.Label(btn_row, textvariable=self.risk_result_var, wraplength=280).pack(side=tk.LEFT)

    def _load_dataset(self, file_path: Path):
        if self._is_training:
            return
        try:
            target_col = self.dataset_bar.get_target() or "cardio"
            clean_cardio = target_col == "cardio"

            X_tr, X_te, y_tr, y_te, scaler, cols = prepare_classification_data(
                file_path=file_path,
                target_col=target_col,
                clean_cardio=clean_cardio,
            )
            self.X_train = X_tr
            self.X_test = X_te
            self.y_train = y_tr
            self.y_test = y_te
            self.scaler = scaler
            self.feature_cols = cols

            self.controls_bar.set_status(f"Дані готові: {file_path.name}")
            self.log_panel.append(
                f"Завантажено '{file_path.name}' | Ознак: {len(cols)} | Train: {len(X_tr)}, Test: {len(X_te)}"
            )
        except Exception as exc:
            messagebox.showerror("Помилка завантаження даних", str(exc))
            self.controls_bar.set_status("Помилка даних")

    def _on_start_training(self):
        if self._is_training:
            return
        if self.X_train is None:
            messagebox.showwarning("Немає даних", "Спочатку завантажте коректний набір даних.")
            return

        try:
            epochs, batch_size = self.controls_bar.get_params()
        except ValueError as exc:
            messagebox.showerror("Некоректні параметри", str(exc))
            return

        self._stop_requested = False
        self._is_training = True
        self.controls_bar.set_training_state(True)
        self.controls_bar.set_status("Навчання триває...")
        self.log_panel.append(f"Старт навчання: epochs={epochs}, batch_size={batch_size}")

        threading.Thread(target=self._training_worker, args=(epochs, batch_size), daemon=True).start()

    def _on_stop_training(self):
        if self._is_training:
            self._stop_requested = True
            self.controls_bar.set_status("Зупинка після епохи...")
            self.log_panel.append("Надіслано запит на зупинку після завершення поточної епохи.")

    def _training_worker(self, epochs: int, batch_size: int):
        try:
            model = build_cardio_nn(input_dim=self.X_train.shape[1])
            callbacks = [
                _StopAfterEpochCallback(lambda: self._stop_requested),
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=5,
                    restore_best_weights=True,
                ),
            ]

            history = model.fit(
                self.X_train,
                self.y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.15,
                callbacks=callbacks,
                verbose=0,
            )

            eval_vals = model.evaluate(self.X_test, self.y_test, verbose=0)
            metrics = {name: float(val) for name, val in zip(model.metrics_names, eval_vals)}

            self.model = model
            self.history_dict = history.history
            self.last_metrics = metrics

            metrics_text = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.log_panel.append(f"Навчання завершено. Тестові метрики: {metrics_text}")
            self.after(0, lambda: self.plot_panel.clear_and_plot_history(self.history_dict))
            self.after(0, lambda: self.controls_bar.set_status("Навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка під час навчання: {exc}")
            self.after(0, lambda: self.controls_bar.set_status("Помилка навчання"))
        finally:
            self._is_training = False
            self.after(0, lambda: self.controls_bar.set_training_state(False))

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте модель.")
            return

        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти модель",
            initialdir=str(models_dir),
            initialfile="cardio_nn_model.keras",
            defaultextension=".keras",
            filetypes=[("Keras модель", "*.keras"), ("HDF5 модель", "*.h5"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_keras_model(self.model, path)
            self.log_panel.append(f"Модель збережено у: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити модель",
            initialdir=str(models_dir),
            filetypes=[("Keras модель", "*.keras *.h5"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                self.model = load_keras_model(path)
                self.log_panel.append(f"Завантажено модель: {path}")
                if self.X_test is not None and self.y_test is not None:
                    vals = self.model.evaluate(self.X_test, self.y_test, verbose=0)
                    self.last_metrics = {name: float(v) for name, v in zip(self.model.metrics_names, vals)}
                    metrics_text = ", ".join(f"{k}={v:.4f}" for k, v in self.last_metrics.items())
                    self.log_panel.append(f"Перевірка на тестовій вибірці: {metrics_text}")
            except Exception as exc:
                messagebox.showerror("Помилка завантаження моделі", str(exc))

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab2_training_history.png")
        dataset_path = self.dataset_bar.get_path()

        sections = {
            "Джерело даних": str(dataset_path) if dataset_path else "Не вказано",
            "Кількість ознак": len(self.feature_cols) if self.feature_cols else "Невідомо",
            "Метрики на тестовій вибірці": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
        }
        txt_path = save_text_report(
            title="Звіт модуля класифікації та оцінки кардіоризику (ЛР №1–2)",
            sections=sections,
            output_path=reports_dir / "lab2_classification_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")

    def _on_predict_patient(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте модель.")
            return
        if self.scaler is None or not self.feature_cols:
            messagebox.showwarning("Немає скейлера", "Завантажте датасет, щоб підготувати ознаки за тими ж шкалами.")
            return

        try:
            values_map = {k: float(v.get().strip()) for k, v in self.patient_vars.items()}
            row = [values_map.get(col, 0.0) for col in self.feature_cols]
            arr = np.array([row], dtype=np.float32)
            arr_scaled = self.scaler.transform(arr)
            prob = float(self.model.predict(arr_scaled, verbose=0)[0][0])
            pct = prob * 100.0

            level = "підвищений ризик" if prob >= 0.5 else "низький/помірний ризик"
            self.risk_result_var.set(f"Оцінка: {pct:.1f}% ({level}; скринінг, не діагноз)")
            self.log_panel.append(f"Оцінка пацієнта: {pct:.1f}% ({level}).")
        except ValueError:
            messagebox.showerror("Помилка вводу", "Перевірте, чи всі показники пацієнта введені коректними числами.")
        except Exception as exc:
            messagebox.showerror("Помилка оцінки", str(exc))