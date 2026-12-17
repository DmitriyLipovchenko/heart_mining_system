from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np

from src.core.model_storage import (
    archive_to_zip,
    extract_zip_archive,
    load_artifact,
    save_artifact,
)
from src.core.report_writer import save_figure_report, save_text_report
from src.models.clustering import run_patient_clustering
from src.ui.widgets import DatasetBar, LogPanel, PlotPanel


class ClusteringLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.result_bundle: dict | None = None
        self.last_model_path: Path | None = None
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

        params_frame = ttk.Frame(self, padding=(0, 6))
        params_frame.pack(fill=tk.X)

        ttk.Label(params_frame, text="Кількість кластерів:").pack(side=tk.LEFT)
        self.clusters_var = tk.StringVar(value="3")
        ttk.Entry(params_frame, textvariable=self.clusters_var, width=6).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(params_frame, text="Макс. записів:").pack(side=tk.LEFT)
        self.max_samples_var = tk.StringVar(value="10000")
        ttk.Entry(params_frame, textvariable=self.max_samples_var, width=8).pack(side=tk.LEFT, padx=(4, 14))

        self.btn_run = ttk.Button(params_frame, text="Запустити кластеризацію", command=self._on_start)
        self.btn_run.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_stop = ttk.Button(params_frame, text="Зупинити", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(params_frame, textvariable=self.status_var).pack(side=tk.LEFT)

        models_frame = ttk.Frame(self, padding=(0, 2, 0, 8))
        models_frame.pack(fill=tk.X)

        ttk.Button(models_frame, text="Зберегти модель (.pkl)", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(models_frame, text="Завантажити модель (.pkl)", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(models_frame, text="Архівувати у .zip", command=self._on_archive_zip).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(models_frame, text="Розархівувати .zip", command=self._on_extract_zip).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(models_frame, text="Зберегти графік і звіт", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Візуалізація кластерів")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Результати кластеризації та профілі груп")
        main_pane.add(self.log_panel, weight=2)

    def _on_start(self):
        if self._is_running:
            return
        path = self.dataset_bar.get_path()
        if path is None:
            messagebox.showwarning("Немає даних", "Оберіть файл датасету (CSV або Excel).")
            return

        try:
            n_clusters = int(self.clusters_var.get().strip())
            max_samples = int(self.max_samples_var.get().strip())
            if n_clusters < 2 or max_samples <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Некоректні параметри", "Кількість кластерів має бути >= 2, а макс. записів > 0.")
            return

        self._stop_requested = False
        self._is_running = True
        self.btn_run.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.status_var.set("Кластеризація триває...")
        self.log_panel.append(f"Старт кластеризації: k={n_clusters}, max_samples={max_samples}...")

        threading.Thread(
            target=self._worker,
            args=(path, n_clusters, max_samples),
            daemon=True,
        ).start()

    def _on_stop(self):
        if self._is_running:
            self._stop_requested = True
            self.status_var.set("Зупинка...")
            self.log_panel.append("Запит на зупинку кластеризації відправлено.")

    def _worker(self, path: Path, n_clusters: int, max_samples: int):
        try:
            if self._stop_requested:
                self.log_panel.append("Операцію скасовано до початку обчислень.")
                return

            bundle = run_patient_clustering(
                file_path=path,
                n_clusters=n_clusters,
                clean_cardio=(self.dataset_bar.get_target() == "cardio"),
                max_samples=max_samples,
            )

            if self._stop_requested:
                self.log_panel.append("Операцію зупинено.")
                return

            self.result_bundle = bundle
            sil = bundle["silhouette"]
            inertia = bundle["inertia"]
            self.log_panel.append(f"Завершено. Silhouette Score={sil:.4f}, Inertia={inertia:.2f}")

            summary = bundle["cluster_summary"]
            for cluster_id, row in summary.iterrows():
                age_txt = f", age_years={row['age_years']:.1f}" if "age_years" in row else ""
                ap_txt = f", ap_hi={row['ap_hi']:.1f}" if "ap_hi" in row else ""
                cardio_txt = f", cardio_rate={row['cardio']*100:.1f}%" if "cardio" in row else ""
                self.log_panel.append(f"  Кластер {int(cluster_id)}{age_txt}{ap_txt}{cardio_txt}")

            self.after(0, lambda: self._plot_clusters(bundle))
            self.after(0, lambda: self.status_var.set("Кластеризацію завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка кластеризації: {exc}")
            self.after(0, lambda: self.status_var.set("Помилка"))
        finally:
            self._is_running = False
            self.after(0, lambda: self.btn_run.configure(state=tk.NORMAL))
            self.after(0, lambda: self.btn_stop.configure(state=tk.DISABLED))

    def _plot_clusters(self, bundle: dict):
        fig = self.plot_panel.figure
        fig.clear()

        ax_scatter = fig.add_subplot(1, 2, 1)
        ax_counts = fig.add_subplot(1, 2, 2)

        df = bundle["features_df"]
        labels = bundle["labels"]
        cols = bundle["feature_cols"]

        x_col = "age_years" if "age_years" in df.columns else cols[0]
        y_col = "ap_hi" if "ap_hi" in df.columns else (cols[1] if len(cols) > 1 else cols[0])

        scatter = ax_scatter.scatter(
            df[x_col],
            df[y_col],
            c=labels,
            cmap="tab10",
            alpha=0.55,
            s=12,
        )
        ax_scatter.set_title("Розподіл за кластерами")
        ax_scatter.set_xlabel(x_col)
        ax_scatter.set_ylabel(y_col)
        fig.colorbar(scatter, ax=ax_scatter, label="Кластер")

        unique_ids, counts = np.unique(labels, return_counts=True)
        ax_counts.bar([str(int(c)) for c in unique_ids], counts)
        ax_counts.set_title("Кількість об'єктів у кластерах")
        ax_counts.set_xlabel("Кластер")
        ax_counts.set_ylabel("Кількість")

        fig.tight_layout()
        self.plot_panel.canvas.draw()

    def _on_save_model(self):
        if not self.result_bundle or "model" not in self.result_bundle:
            messagebox.showwarning("Немає моделі", "Спочатку виконайте кластеризацію.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти модель кластеризації",
            initialdir=str(models_dir),
            initialfile="cardio_kmeans_lab3.pkl",
            defaultextension=".pkl",
            filetypes=[("Pickle модель", "*.pkl"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_artifact(
                {
                    "model": self.result_bundle["model"],
                    "scaler": self.result_bundle["scaler"],
                    "feature_cols": self.result_bundle["feature_cols"],
                },
                path,
            )
            self.last_model_path = saved
            self.log_panel.append(f"Модель кластеризації збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити модель кластеризації",
            initialdir=str(models_dir),
            filetypes=[("Pickle модель", "*.pkl"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                loaded = load_artifact(path)
                self.last_model_path = Path(path)
                model = loaded.get("model") if isinstance(loaded, dict) else loaded
                n_clusters = getattr(model, "n_clusters", "невідомо")
                self.log_panel.append(f"Завантажено модель: {path} (кластерів: {n_clusters})")
            except Exception as exc:
                messagebox.showerror("Помилка завантаження", str(exc))

    def _on_archive_zip(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        source = self.last_model_path
        if source is None or not source.exists():
            picked = filedialog.askopenfilename(
                title="Оберіть файл моделі для архівації",
                initialdir=str(models_dir),
                filetypes=[("Усі файли", "*.*")],
            )
            if not picked:
                return
            source = Path(picked)

        zip_target = filedialog.asksaveasfilename(
            title="Зберегти ZIP-архів моделі",
            initialdir=str(models_dir),
            initialfile=f"{source.stem}.zip",
            defaultextension=".zip",
            filetypes=[("ZIP архів", "*.zip")],
        )
        if zip_target:
            archived = archive_to_zip(source, zip_target)
            self.log_panel.append(f"Модель заархівовано у: {archived}")

    def _on_extract_zip(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        zip_path = filedialog.askopenfilename(
            title="Оберіть ZIP-архів моделі",
            initialdir=str(models_dir),
            filetypes=[("ZIP архів", "*.zip"), ("Усі файли", "*.*")],
        )
        if zip_path:
            extract_dir = models_dir / "extracted"
            extracted = extract_zip_archive(zip_path, extract_dir)
            self.log_panel.append(f"Архів розпаковано до: {extracted}")

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab3_clustering_plot.png")
        metrics_section: dict[str, object] = {}
        summary_lines: list[str] = []

        if self.result_bundle:
            metrics_section["Silhouette Score"] = self.result_bundle["silhouette"]
            metrics_section["Inertia"] = self.result_bundle["inertia"]
            for idx, row in self.result_bundle["cluster_summary"].iterrows():
                summary_lines.append(f"Кластер {int(idx)}: {row.to_dict()}")

        txt_path = save_text_report(
            title="Звіт модуля кластеризації (ЛР №3)",
            sections={
                "Датасет": str(self.dataset_bar.get_path() or "Не вказано"),
                "Метрики кластеризації": metrics_section or "Не розраховано",
                "Середні значення ознак по кластерах": summary_lines or ["Немає даних"],
            },
            output_path=reports_dir / "lab3_clustering_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")