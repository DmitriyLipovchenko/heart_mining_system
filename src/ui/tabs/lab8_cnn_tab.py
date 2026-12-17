from pathlib import Path
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf

from src.core.model_storage import load_keras_model, save_keras_model
from src.core.report_writer import save_figure_report, save_text_report
from src.models.cnn_models import (
    build_image_cnn,
    build_text_cnn,
    generate_synthetic_signal_images,
    get_clinical_demo_texts,
    load_images_from_folder,
)
from src.ui.widgets import LogPanel, PlotPanel, TrainingControlsBar


class _StopAfterEpochCallback(tf.keras.callbacks.Callback):
    def __init__(self, stop_callable):
        super().__init__()
        self.stop_callable = stop_callable

    def on_epoch_end(self, epoch, logs=None):
        if callable(self.stop_callable) and self.stop_callable():
            self.model.stop_training = True


class CnnLabTab(ttk.Frame):
    def __init__(self, parent, base_dir: Path):
        super().__init__(parent, padding=10)
        self.base_dir = Path(base_dir)

        self.model: tf.keras.Model | None = None
        self.history_dict: dict = {}
        self.last_metrics: dict[str, float] = {}
        self.active_mode: str = "image"

        self.img_folder: Path | None = None
        self.text_file: Path | None = None

        self._stop_requested = False
        self._is_training = False

        self._build_ui()

    def _build_ui(self):
        source_frame = ttk.Labelframe(self, text="Джерело даних та тип CNN", padding=8)
        source_frame.pack(fill=tk.X)

        row1 = ttk.Frame(source_frame)
        row1.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(row1, text="Задача CNN:").pack(side=tk.LEFT)
        self.task_var = tk.StringVar(value="CNN для зображень (Conv2D)")
        self.task_combo = ttk.Combobox(
            row1,
            textvariable=self.task_var,
            state="readonly",
            width=28,
            values=[
                "CNN для зображень (Conv2D)",
                "CNN для тексту (Conv1D)",
            ],
        )
        self.task_combo.pack(side=tk.LEFT, padx=(4, 12))
        self.task_combo.bind("<<ComboboxSelected>>", self._on_task_changed)

        ttk.Label(row1, text="Режим даних:").pack(side=tk.LEFT)
        self.mode_var = tk.StringVar(value="Демо-набір (вбудований)")
        self.mode_combo = ttk.Combobox(
            row1,
            textvariable=self.mode_var,
            state="readonly",
            width=24,
            values=[
                "Демо-набір (вбудований)",
                "Зовнішній файл / папка",
            ],
        )
        self.mode_combo.pack(side=tk.LEFT, padx=(4, 12))

        self.btn_pick_source = ttk.Button(
            row1,
            text="Обрати папку зображень",
            command=self._on_pick_source,
        )
        self.btn_pick_source.pack(side=tk.LEFT)

        row2 = ttk.Frame(source_frame)
        row2.pack(fill=tk.X)

        self.source_info_var = tk.StringVar(value="Використовуватиметься вбудований синтетичний набір 2D-сигналів (64x64).")
        ttk.Label(row2, textvariable=self.source_info_var).pack(side=tk.LEFT)

        self.controls_bar = TrainingControlsBar(
            self,
            on_start=self._on_start_training,
            on_stop=self._on_stop_training,
            default_epochs="12",
            default_batch="32",
        )
        self.controls_bar.pack(fill=tk.X)

        actions_frame = ttk.Frame(self, padding=(0, 2, 0, 8))
        actions_frame.pack(fill=tk.X)

        ttk.Button(actions_frame, text="Зберегти модель", command=self._on_save_model).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(actions_frame, text="Завантажити модель", command=self._on_load_model).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(actions_frame, text="Зберегти графік і звіт", command=self._on_save_report).pack(side=tk.LEFT)

        main_pane = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.plot_panel = PlotPanel(main_pane, title="Криві навчання CNN (Loss / Accuracy)")
        main_pane.add(self.plot_panel, weight=3)

        self.log_panel = LogPanel(main_pane, title="Журнал навчання CNN та метрики")
        main_pane.add(self.log_panel, weight=2)

    def _on_task_changed(self, _event=None):
        is_text = "тексту" in self.task_var.get().lower()
        if is_text:
            self.btn_pick_source.configure(text="Обрати текстовий файл")
            self.source_info_var.set("Використовуватиметься вбудований корпус клінічних скарг/текстів.")
        else:
            self.btn_pick_source.configure(text="Обрати папку зображень")
            self.source_info_var.set("Використовуватиметься вбудований синтетичний набір 2D-сигналів (64x64).")

    def _on_pick_source(self):
        is_text = "тексту" in self.task_var.get().lower()
        if is_text:
            picked = filedialog.askopenfilename(
                title="Оберіть текстовий або CSV датасет",
                filetypes=[("CSV та TXT файли", "*.csv *.txt"), ("Усі файли", "*.*")],
            )
            if picked:
                self.text_file = Path(picked)
                self.mode_var.set("Зовнішній файл / папка")
                self.source_info_var.set(f"Текстовий файл: {self.text_file}")
        else:
            picked_dir = filedialog.askdirectory(title="Оберіть папку з підпапками класів зображень")
            if picked_dir:
                self.img_folder = Path(picked_dir)
                self.mode_var.set("Зовнішній файл / папка")
                self.source_info_var.set(f"Папка зображень: {self.img_folder}")

    def _prepare_image_dataset(self, use_external: bool):
        img_size = 64
        if use_external and self.img_folder is not None:
            X, y, class_names = load_images_from_folder(self.img_folder, img_size=img_size)
        else:
            X, y, class_names = generate_synthetic_signal_images(num_samples=240, img_size=img_size)

        num_classes = len(class_names)
        y_target = y if num_classes > 2 else y.astype(np.float32)
        stratify_y = y if len(np.unique(y)) > 1 else None

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y_target, test_size=0.2, random_state=42, stratify=stratify_y
        )
        model = build_image_cnn(input_shape=(img_size, img_size, 3), num_classes=num_classes)
        return model, X_tr, X_te, y_tr, y_te, len(class_names)

    def _prepare_text_dataset(self, use_external: bool):
        if use_external and self.text_file is not None and self.text_file.exists():
            if self.text_file.suffix.lower() == ".csv":
                df = pd.read_csv(self.text_file)
                if "text" not in df.columns or "label" not in df.columns:
                    raise ValueError("CSV для тексту повинен містити колонки 'text' та 'label'.")
                texts = df["text"].astype(str).tolist()
                labels = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int).to_numpy()
            else:
                lines = [ln.strip() for ln in self.text_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
                texts = []
                labels_list = []
                for ln in lines:
                    if "\t" in ln:
                        lbl_s, txt_s = ln.split("\t", 1)
                        labels_list.append(int(lbl_s.strip()))
                        texts.append(txt_s.strip())
                    else:
                        labels_list.append(len(texts) % 2)
                        texts.append(ln)
                labels = np.array(labels_list, dtype=np.int32)
        else:
            texts, labels = get_clinical_demo_texts()

        vocab_size = 2000
        max_len = 32
        vectorizer = tf.keras.layers.TextVectorization(
            max_tokens=vocab_size,
            output_mode="int",
            output_sequence_length=max_len,
        )
        vectorizer.adapt(texts)
        X_seq = vectorizer(np.array(texts, dtype=object)).numpy()

        unique_classes = np.unique(labels)
        num_classes = len(unique_classes)
        y_target = labels if num_classes > 2 else labels.astype(np.float32)
        stratify_y = labels if num_classes > 1 and len(labels) >= 10 else None

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_seq, y_target, test_size=0.2, random_state=42, stratify=stratify_y
        )
        model = build_text_cnn(
            vocab_size=vocab_size,
            max_len=max_len,
            embedding_dim=32,
            num_classes=num_classes,
        )
        return model, X_tr, X_te, y_tr, y_te, num_classes

    def _on_start_training(self):
        if self._is_training:
            return
        try:
            epochs, batch_size = self.controls_bar.get_params()
        except ValueError as exc:
            messagebox.showerror("Некоректні параметри", str(exc))
            return

        is_text = "тексту" in self.task_var.get().lower()
        use_external = self.mode_var.get().startswith("Зовнішній")
        self.active_mode = "text_cnn" if is_text else "image_cnn"

        self._stop_requested = False
        self._is_training = True
        self.controls_bar.set_training_state(True)
        self.controls_bar.set_status("Навчання CNN...")
        self.log_panel.append(f"Старт ({self.task_var.get()}) | epochs={epochs}, batch_size={batch_size}")

        threading.Thread(
            target=self._training_worker,
            args=(is_text, use_external, epochs, batch_size),
            daemon=True,
        ).start()

    def _on_stop_training(self):
        if self._is_training:
            self._stop_requested = True
            self.controls_bar.set_status("Зупинка після епохи...")
            self.log_panel.append("Запит на зупинку навчання CNN відправлено.")

    def _training_worker(self, is_text: bool, use_external: bool, epochs: int, batch_size: int):
        try:
            if is_text:
                model, X_tr, X_te, y_tr, y_te, n_cls = self._prepare_text_dataset(use_external)
            else:
                model, X_tr, X_te, y_tr, y_te, n_cls = self._prepare_image_dataset(use_external)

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
            metrics = {name: float(v) for name, v in zip(model.metrics_names, eval_vals)}

            self.model = model
            self.history_dict = history.history
            self.last_metrics = metrics

            m_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            self.log_panel.append(f"Завершено (класів: {n_cls}). Тест: {m_str}")
            self.after(0, lambda: self.plot_panel.clear_and_plot_history(self.history_dict))
            self.after(0, lambda: self.controls_bar.set_status("Навчання завершено"))
        except Exception as exc:
            self.log_panel.append(f"Помилка CNN: {exc}")
            self.after(0, lambda: self.controls_bar.set_status("Помилка"))
        finally:
            self._is_training = False
            self.after(0, lambda: self.controls_bar.set_training_state(False))

    def _on_save_model(self):
        if self.model is None:
            messagebox.showwarning("Немає моделі", "Спочатку навчіть або завантажте CNN-модель.")
            return
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Зберегти CNN-модель",
            initialdir=str(models_dir),
            initialfile=f"{self.active_mode}_lab8.keras",
            defaultextension=".keras",
            filetypes=[("Keras модель", "*.keras"), ("Усі файли", "*.*")],
        )
        if path:
            saved = save_keras_model(self.model, path)
            self.log_panel.append(f"CNN-модель збережено: {saved}")

    def _on_load_model(self):
        models_dir = self.base_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        path = filedialog.askopenfilename(
            title="Завантажити CNN-модель",
            initialdir=str(models_dir),
            filetypes=[("Keras модель", "*.keras *.h5"), ("Усі файли", "*.*")],
        )
        if path:
            try:
                self.model = load_keras_model(path)
                self.log_panel.append(f"Завантажено CNN-модель: {path}")
            except Exception as exc:
                messagebox.showerror("Помилка завантаження", str(exc))

    def _on_save_report(self):
        reports_dir = self.base_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)

        img_path = save_figure_report(self.plot_panel.figure, reports_dir / "lab8_cnn_history.png")
        txt_path = save_text_report(
            title="Звіт модуля згорткових нейронних мереж CNN (ЛР №8)",
            sections={
                "Задача CNN": self.task_var.get(),
                "Режим даних": self.mode_var.get(),
                "Джерело": self.source_info_var.get(),
                "Метрики": self.last_metrics if self.last_metrics else "Метрики ще не розраховані",
            },
            output_path=reports_dir / "lab8_cnn_report.txt",
        )
        self.log_panel.append(f"Збережено графік '{img_path.name}' та звіт '{txt_path.name}'.")