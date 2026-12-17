from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.core.data_manager import clean_cardio_dataframe, load_tabular_file
from src.core.model_storage import load_artifact, save_artifact
from src.core.report_writer import save_figure_report, save_text_report
from src.models.decision_trees import (
    build_gradient_boosted_trees_model,
    build_random_forest_model,
    evaluate_tree_classifier,
)
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel


class DecisionTreesLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.model = None
        self.feature_cols: list[str] = []
        self.last_metrics: dict[str, float] = {}
        self.active_mode: str = "random_forest"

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

        hp_frame = ttk.Frame(self, padding=(0, 6))
        hp_frame.pack(fill=tk.X)

        ttk.Label(hp_frame, text="Модель:").pack(side=tk.LEFT)
        self.tree_model_var = tk.StringVar(value="Випадковий ліс (Random Forest)")
        self.tree_combo = ttk.Combobox(
            hp_frame,
            textvariable=self.tree_model_var,
            state="readonly",
            width=32,
            values=[
                "Випадковий ліс (Random Forest)",
                "Градієнтний бустинг (Gradient Boosted Trees)",
            ],
        )
        self.tree_combo.pack(side=tk.LEFT, padx=(4, 10))

        ttk.Label(hp_frame, text="Дерев:").pack(side=tk.LEFT)
        self.estimators_var = tk.StringVar(value="100")
        ttk.Entry(hp_frame, textvariable=self.estimators_var, width=6).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(hp_frame, text="Макс. глибина:").pack(side=tk.LEFT)
        self.max_depth_var = tk.StringVar(value="10")
        ttk.Entry(hp_frame, textvariable=self.max_depth_var, width=6).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(hp_frame, text="LR (бустинг):").pack(side=tk.LEFT)
        self.lr_var = tk.StringVar(value="0.1")
        ttk.Entry(hp_frame, textvariable=self.lr_var, width=6).pack(side=tk.LEFT, padx=(4, 8))

        ttk.Label(hp_frame, text="Макс. рядків:").pack(side=tk.LEFT)
        self.max_rows_var = tk.StringVar(value="25000")
        ttk.Entry(hp_frame, textvariable=self.max_rows_var, width=8).pack(side=tk.LEFT, padx=(4, 0))

        run_row = ttk.Frame(self, padding=(0, 2, 0, 6))
        run_row.pack(fill=tk.X)

        self.btn_start = ttk.Button(run_row, text="Навчити модель дерев", command=self._on_start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_stop = ttk.Button(run_row, text="Зупинити", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(run_row, textvariable=self.status_var).pack(side=tk.LEFT)

        actions_row = ttk.Frame(self, padding=(0, 0, 0, 8))
        actions_row.pack(fill=tk.X)

        ttk.Button(actions_row, text="Зберегти модель (.pkl)", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions_row, text="Завантажити модель (.pkl)", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(actions_row, text="Зберегти графік і звіт", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Важливість ознак (Feature Importances)")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Журнал навчання та оцінка дерев рішень")
        main_pane.add(self.log_panel, weight=2)

    def _prepare_tree_data(self, file_path: Path, target_col: str, max_rows: int):
        raw_df = load_tabular_file(file_path)
        df = (
            clean_cardio_dataframe(raw_df)
            if {"height", "weight", "ap_hi", "ap_lo"}.issubset(raw_df.columns)
            else raw_df.copy()
        )

        if target_col not in df.columns:
            raise ValueError(f"Цільову колонку '{target_col}' не знайдено у датасеті.")

        feature_cols = [c for c in df.columns if c != target_col]
        if not feature_cols:
            raise ValueError("Не знайдено вхідних ознак.")

        X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
        y = pd.to_numeric(df[target_col], errors="coerce")
        mask = X.notna().all(axis=1) & y.notna()
        X = X.loc[mask].astype(np.float32)
        y = y.loc[mask].astype(int)

        if max_rows and len(X) > max_rows:
            X = X.iloc[:max_rows].copy()
            y = y.loc[X.index]

        stratify_y = y if y.nunique() > 1 and len(y) >= 10 else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X.to_numpy(),
            y.to_numpy(),
            test_size=0.2,
            random_state=42,
            stratify=stratify_y,
        )
        return X_tr, X_te, y_tr, y_te, feature_cols

    def _on_start(self):
        if self._is_running:
            return
        path = self.dataset_bar.get_path()
        if path is None:
            messagebox.showwarning("Немає даних", "Оберіть файл датасету (CSV або Excel).")
            return

        try:
            n_estimators = int(self.estimators_var.get().strip())
            depth_raw = self.max_depth_var.get().strip()
            max_depth = None if depth_raw.lower() in {"none", "0", ""} else int(depth_raw)
            lr = float(self.lr_var.get().strip())
            max_rows = int(self.max_rows_var.get().strip())

            if n_estimators <= 0 or (max_depth is not None and max_depth <= 0) or lr <= 0 or max_rows <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Некоректні гіперпараметри",
                "Перевірте параметри: кількість дерев > 0, глибина > 0 (або None), LR > 0, макс. рядків > 0.",
            )
            return

        is_gbt = "бустинг" in self.tree_model_var.get().lower()
        self.active_mode = "gbt" if is_gbt else "random_forest"
        target_col = self.dataset_bar.get_target() or "cardio"

        self._stop_requested = False
        self._is_running = True
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.status_var.set("Навчання дерева рішень...")
        self.log_panel.append(
            f"Старт ({self.tree_model_var.get()}) | target='{target_col}', trees={n_estimators}, depth={max_depth}"
        )

        threading.Thread(
            target=self._worker,
            args=(path, target_col, is_gbt, n_estimators, max_depth, lr, max_rows),
            daemon=True,
        ).start()

    def _on_stop(self):
        if self._is_running:
            self._stop_requested = True
            self.status_var.set("Зупинка...")
            self.log_panel.append("Запит на зупинку навчання дерева рішень надіслано.")

    def _worker(
        self,
        path: Path,
        target_col: str,
        is_gbt: bool,
        n_estimators: int,
        max_depth: int | None,
        lr: float,
        max_rows: int,
    ):
        try:
            if self._stop_requested:
                self.log_panel.append("Навчання скасовано до запуску.")
                return

            X_tr, X_te, y_tr, y_te, feature_cols = self._prepare_tree_data(
                file_path=path,
                target_col=target_col,
                max_rows=max_rows,
            )

            if self._stop_requested:
                self.log_panel.append("Навчання скасовано після підготовки даних.")
                return

            if is_gbt:
                model = build_gradient_boosted_trees_model(
                    n_estimators=n_estimators,
                    max_depth=max_depth or 5,
                    learning_rate=lr,
                )
            else:
                model = build_random_forest_model(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                )

            model.fit(X_tr, y_tr)
            metrics = evaluate_tree_classifier(model, X_te, y_te)

            self.model = model
            self.feature_cols = feature_cols
            self.last_metrics = metrics

            m_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.log_panel.append(f"Завершено. Метрики на тесті: {m_str}")
            self.after(0, lambda: self._plot_feature_importances(model, feature_cols))
            self.after(0, lambda: self.status_var.set("Навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка: {exc}")
            self.after(0, lambda: self.status_var.set("Помилка"))
        finally:
            self._is_running = False
            self.after(0, lambda: self.btn_start.configure(state=tk.NORMAL))
            self.after(0, lambda: self.btn_stop.configure(state=tk.DISABLED))

    def _plot_feature_importances(self, model, feature_cols: list[str]):
        fig = self.plot_panel.figure
        fig.clear()
        ax = fig.add_subplot(1, 1, 1)

        importances = getattr(model, "feature_importances_", None)
        if importances is not None and len(importances) == len(feature_cols):
            order = np.argsort(importances)
            sorted_cols = [feature_cols[i] for i in order]
            sorted_vals = importances[order]

            ax.barh(sorted_cols, sorted_vals)
            ax.set_title("Важливість ознак моделі дерева рішень")
            ax.set_xlabel("Importance")
        else:
            ax.text(0.5, 0.5, "Важливість ознак недоступна для цієї моделі", ha="center", va="center")

        fig.tight_layout()
        self.plot_panel.canvas.draw()

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте модель.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти модель дерева рішень",
            initialdir=str(models_dir),
            initialfile=f"tree_{self.active_mode}_lab7.pkl",
            defaultextension=".pkl",
            filetypes=[("Pickle модель", "*.pkl"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_artifact(
                {"model": self.model, "feature_cols": self.feature_cols},
                path,
            )
            self.log_panel.append(f"Модель збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити наперед навчену модель (.pkl)",
            initialdir=str(models_dir),
            filetypes=[("Pickle модель", "*.pkl"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                loaded = load_artifact(path)
                if isinstance(loaded, dict):
                    self.model = loaded.get("model")
                    self.feature_cols = loaded.get("feature_cols", [])
                else:
                    self.model = loaded
                self.log_panel.append(f"Завантажено наперед навчену модель: {path}")
                if self.model is not None and self.feature_cols:
                    self._plot_feature_importances(self.model, self.feature_cols)
            except Exception as exc:
                messagebox.showerror("Помилка завантаження моделі", str(exc))

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab7_trees_importance.png")
        txt_path = save_text_report(
            title="Звіт модуля дерев рішень (ЛР №7)",
            sections={
                "Модель": self.tree_model_var.get(),
                "Датасет": str(self.dataset_bar.get_path() or "Не вказано"),
                "Цільова змінна": self.dataset_bar.get_target(),
                "Гіперпараметри": {
                    "n_estimators": self.estimators_var.get(),
                    "max_depth": self.max_depth_var.get(),
                    "learning_rate": self.lr_var.get(),
                },
                "Метрики": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
            },
            output_path=reports_dir / "lab7_trees_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")