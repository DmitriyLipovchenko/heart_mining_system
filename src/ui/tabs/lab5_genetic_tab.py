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
from src.models.genetic_nn import (
    build_ga_classifier_model,
    build_ga_regressor_model,
    train_model_with_ga,
)
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel


class GeneticLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.model: tf.keras.Model | None = None
        self.fitness_history: list[float] = []
        self.last_metrics: dict[str, float] = {}
        self.active_mode: str = "classification"

        self._stop_requested = False
        self._is_running = False

        default_dataset = self.base_dir / "data" / "cardio_train.csv"
        self._build_ui(default_dataset)

    def _build_ui(self, default_dataset: Path):
        self.dataset_bar = DatasetBar(
            self,
            initial_path=default_dataset if default_dataset.exists() else None,
            default_target="cardio",
        )
        self.dataset_bar.pack(fill=tk.X)

        ga_params = ttk.Frame(self, padding=(0, 6))
        ga_params.pack(fill=tk.X)

        ttk.Label(ga_params, text="Модель ГА:").pack(side=tk.LEFT)
        self.ga_model_var = tk.StringVar(value="ГА-класифікатор (cardio)")
        self.ga_combo = ttk.Combobox(
            ga_params,
            textvariable=self.ga_model_var,
            state="readonly",
            width=26,
            values=[
                "ГА-класифікатор (cardio)",
                "ГА-регресор (числовий показник)",
            ],
        )
        self.ga_combo.pack(side=tk.LEFT, padx=(4, 10))
        self.ga_combo.bind("<<ComboboxSelected>>", self._on_model_changed)

        ttk.Label(ga_params, text="Поколінь:").pack(side=tk.LEFT)
        self.generations_var = tk.StringVar(value="35")
        ttk.Entry(ga_params, textvariable=self.generations_var, width=5).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(ga_params, text="Популяція:").pack(side=tk.LEFT)
        self.pop_var = tk.StringVar(value="12")
        ttk.Entry(ga_params, textvariable=self.pop_var, width=5).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(ga_params, text="Батьків:").pack(side=tk.LEFT)
        self.parents_var = tk.StringVar(value="6")
        ttk.Entry(ga_params, textvariable=self.parents_var, width=5).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(ga_params, text="Вибірка:").pack(side=tk.LEFT)
        self.samples_var = tk.StringVar(value="300")
        ttk.Entry(ga_params, textvariable=self.samples_var, width=6).pack(side=tk.LEFT, padx=(4, 0))

        run_row = ttk.Frame(self, padding=(0, 2, 0, 6))
        run_row.pack(fill=tk.X)

        self.btn_start = ttk.Button(run_row, text="Запустити ГА-навчання", command=self._on_start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_stop = ttk.Button(run_row, text="Зупинити", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(run_row, textvariable=self.status_var).pack(side=tk.LEFT)

        actions_row = ttk.Frame(self, padding=(0, 0, 0, 8))
        actions_row.pack(fill=tk.X)

        ttk.Button(actions_row, text="Зберегти модель", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions_row, text="Завантажити модель", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(actions_row, text="Зберегти графік і звіт", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Еволюція придатності (Fitness) по поколіннях")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Журнал генетичного алгоритму")
        main_pane.add(self.log_panel, weight=2)

    def _on_model_changed(self, _event=None):
        is_reg = "регресор" in self.ga_model_var.get().lower()
        if is_reg and self.dataset_bar.get_target() == "cardio":
            self.dataset_bar.target_var.set("ap_hi")
        elif not is_reg and self.dataset_bar.get_target() == "ap_hi":
            self.dataset_bar.target_var.set("cardio")
        self.log_panel.append(f"Обрано модель: {self.ga_model_var.get()}")

    def _prepare_ga_subset(self, file_path: Path, target_col: str, is_regression: bool, sample_size: int):
        raw_df = load_tabular_file(file_path)
        df = clean_cardio_dataframe(raw_df) if {"height", "weight", "ap_hi", "ap_lo"}.issubset(raw_df.columns) else raw_df.copy()

        if target_col not in df.columns:
            raise ValueError(f"Цільову колонку '{target_col}' не знайдено у датасеті.")

        if is_regression:
            feature_cols = [c for c in df.columns if c not in {target_col, "cardio"}]
        else:
            feature_cols = [c for c in df.columns if c != target_col]

        if not feature_cols:
            raise ValueError("Не знайдено вхідних ознак для навчання.")

        X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target_col], errors="coerce")
        mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[mask].astype(np.float32)
        y = y.loc[mask].astype(np.float32)

        if len(X) > sample_size:
            X = X.sample(n=sample_size, random_state=42)
            y = y.loc[X.index]

        stratify_y = y if (not is_regression and y.nunique() > 1 and len(y) >= 10) else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_y
        )

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        return X_tr_s, X_te_s, y_tr.to_numpy(), y_te.to_numpy(), feature_cols

    def _on_start(self):
        if self._is_running:
            return
        path = self.dataset_bar.get_path()
        if path is None:
            messagebox.showwarning("Немає даних", "Оберіть файл датасету (CSV або Excel).")
            return

        try:
            generations = int(self.generations_var.get().strip())
            pop_size = int(self.pop_var.get().strip())
            parents = int(self.parents_var.get().strip())
            sample_size = int(self.samples_var.get().strip())
            if generations <= 0 or pop_size < 4 or parents < 2 or sample_size < 15:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Некоректні параметри ГА",
                "Перевірте параметри: поколінь > 0, популяція >= 4, батьків >= 2, вибірка >= 15.",
            )
            return

        is_regression = "регресор" in self.ga_model_var.get().lower()
        target_col = self.dataset_bar.get_target() or ("ap_hi" if is_regression else "cardio")
        self.active_mode = "regression" if is_regression else "classification"

        self._stop_requested = False
        self._is_running = True
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.status_var.set("Еволюція триває...")
        self.log_panel.append(
            f"Старт ГА ({self.ga_model_var.get()}) | gen={generations}, pop={pop_size}, parents={parents}, n={sample_size}"
        )

        threading.Thread(
            target=self._worker,
            args=(path, target_col, is_regression, generations, pop_size, parents, sample_size),
            daemon=True,
        ).start()

    def _on_stop(self):
        if self._is_running:
            self._stop_requested = True
            self.status_var.set("Зупинка після покоління...")
            self.log_panel.append("Запит на зупинку генетичного алгоритму надіслано.")

    def _worker(
        self,
        path: Path,
        target_col: str,
        is_regression: bool,
        generations: int,
        pop_size: int,
        parents: int,
        sample_size: int,
    ):
        try:
            X_tr, X_te, y_tr, y_te, feature_cols = self._prepare_ga_subset(
                file_path=path,
                target_col=target_col,
                is_regression=is_regression,
                sample_size=sample_size,
            )

            model = (
                build_ga_regressor_model(input_dim=X_tr.shape[1])
                if is_regression
                else build_ga_classifier_model(input_dim=X_tr.shape[1])
            )

            result = train_model_with_ga(
                model=model,
                X_data=X_tr,
                y_data=y_tr,
                is_regression=is_regression,
                num_generations=generations,
                sol_per_pop=pop_size,
                num_parents_mating=parents,
                stop_callback=lambda: self._stop_requested,
            )

            test_preds = model(X_te, training=False).numpy()
            y_te_col = y_te.reshape(-1, 1)
            if is_regression:
                test_metric = {"test_mae": float(np.mean(np.abs(y_te_col - test_preds)))}
            else:
                pred_cls = (test_preds >= 0.5).astype(np.float32)
                test_metric = {"test_accuracy": float(np.mean(pred_cls == y_te_col))}

            combined_metrics = {**result["metrics"], **test_metric}
            self.model = result["model"]
            self.fitness_history = result["fitness_history"]
            self.last_metrics = combined_metrics

            m_str = ", ".join(f"{k}={v:.4f}" for k, v in combined_metrics.items())
            self.log_panel.append(f"ГА завершено ({len(feature_cols)} ознак). Метрики: {m_str}")
            self.after(0, lambda: self._plot_fitness(self.fitness_history))
            self.after(0, lambda: self.status_var.set("ГА-навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка ГА: {exc}")
            self.after(0, lambda: self.status_var.set("Помилка"))
        finally:
            self._is_running = False
            self.after(0, lambda: self.btn_start.configure(state=tk.NORMAL))
            self.after(0, lambda: self.btn_stop.configure(state=tk.DISABLED))

    def _plot_fitness(self, fitness_history: list[float]):
        fig = self.plot_panel.figure
        fig.clear()
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(range(1, len(fitness_history) + 1), fitness_history, linewidth=2)
        ax.set_title("Залежність найкращої придатності (Fitness) від покоління")
        ax.set_xlabel("Покоління (Generation)")
        ax.set_ylabel("Fitness")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.plot_panel.canvas.draw()

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте модель.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти ГА-модель",
            initialdir=str(models_dir),
            initialfile=f"ga_{self.active_mode}_lab5.keras",
            defaultextension=".keras",
            filetypes=[("Keras модель", "*.keras"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_keras_model(self.model, path)
            self.log_panel.append(f"ГА-модель збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити ГА-модель",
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

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab5_ga_fitness.png")
        txt_path = save_text_report(
            title="Звіт модуля генетичних алгоритмів (ЛР №5)",
            sections={
                "Модель": self.ga_model_var.get(),
                "Датасет": str(self.dataset_bar.get_path() or "Не вказано"),
                "Цільова змінна": self.dataset_bar.get_target(),
                "Параметри ГА": {
                    "generations": self.generations_var.get(),
                    "population": self.pop_var.get(),
                    "parents": self.parents_var.get(),
                    "sample_size": self.samples_var.get(),
                },
                "Метрики": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
            },
            output_path=reports_dir / "lab5_genetic_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")