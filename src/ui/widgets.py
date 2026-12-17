from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class DatasetBar(ttk.LabelFrame):
    def __init__(self, parent, initial_path: Path | None = None, default_target: str = "cardio", on_file_selected=None):
        super().__init__(parent, text="Набір даних", padding=8)
        self.on_file_selected = on_file_selected
        self.selected_path: Path | None = initial_path

        self.path_var = tk.StringVar(value=str(initial_path) if initial_path else "Файл не обрано")
        self.target_var = tk.StringVar(value=default_target)

        ttk.Button(self, text="Обрати файл (CSV / Excel)", command=self._browse_file).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(self, textvariable=self.path_var, width=52).pack(side=tk.LEFT, padx=(0, 12))

        ttk.Label(self, text="Цільова змінна / клас:").pack(side=tk.LEFT)
        ttk.Entry(self, textvariable=self.target_var, width=16).pack(side=tk.LEFT, padx=(4, 0))

    def _browse_file(self):
        start_dir = str(self.selected_path.parent) if self.selected_path and self.selected_path.parent.exists() else "."
        file_path = filedialog.askopenfilename(
            title="Оберіть набір даних",
            initialdir=start_dir,
            filetypes=[
                ("CSV та Excel файли", "*.csv *.xlsx *.xls"),
                ("CSV файли", "*.csv"),
                ("Excel файли", "*.xlsx *.xls"),
                ("Усі файли", "*.*"),
            ],
        )
        if file_path:
            self.selected_path = Path(file_path)
            self.path_var.set(str(self.selected_path))
            if callable(self.on_file_selected):
                self.on_file_selected(self.selected_path)

    def get_path(self) -> Path | None:
        return self.selected_path

    def get_target(self) -> str:
        return self.target_var.get().strip()


class TrainingControlsBar(ttk.Frame):
    def __init__(self, parent, on_start, on_stop, default_epochs: str = "25", default_batch: str = "256"):
        super().__init__(parent, padding=(0, 6))
        self.on_start = on_start
        self.on_stop = on_stop

        ttk.Label(self, text="Епохи:").pack(side=tk.LEFT)
        self.epochs_var = tk.StringVar(value=default_epochs)
        ttk.Entry(self, textvariable=self.epochs_var, width=6).pack(side=tk.LEFT, padx=(4, 12))

        ttk.Label(self, text="Batch size:").pack(side=tk.LEFT)
        self.batch_var = tk.StringVar(value=default_batch)
        ttk.Entry(self, textvariable=self.batch_var, width=6).pack(side=tk.LEFT, padx=(4, 14))

        self.btn_start = ttk.Button(self, text="Запустити навчання", command=self._handle_start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_stop = ttk.Button(self, text="Зупинити", command=self._handle_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(0, 14))

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(self, textvariable=self.status_var).pack(side=tk.LEFT)

    def _handle_start(self):
        if callable(self.on_start):
            self.on_start()

    def _handle_stop(self):
        if callable(self.on_stop):
            self.on_stop()

    def set_training_state(self, is_training: bool):
        self.btn_start.configure(state=tk.DISABLED if is_training else tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL if is_training else tk.DISABLED)

    def set_status(self, text: str):
        self.status_var.set(text)

    def get_params(self) -> tuple[int, int]:
        epochs = int(self.epochs_var.get().strip())
        batch_size = int(self.batch_var.get().strip())
        if epochs <= 0 or batch_size <= 0:
            raise ValueError("Кількість епох і batch size повинні бути додатними цілими числами.")
        return epochs, batch_size


class PlotPanel(ttk.LabelFrame):
    def __init__(self, parent, title: str = "Графічне відображення результатів", figsize=(6.5, 4.2)):
        super().__init__(parent, text=title, padding=6)
        self.figure = Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def clear_and_plot_history(self, history_dict: dict):
        self.figure.clear()
        ax_loss = self.figure.add_subplot(1, 2, 1)
        ax_acc = self.figure.add_subplot(1, 2, 2)

        if "loss" in history_dict:
            ax_loss.plot(history_dict["loss"], label="Train Loss")
        if "val_loss" in history_dict:
            ax_loss.plot(history_dict["val_loss"], label="Val Loss")
        ax_loss.set_title("Loss")
        ax_loss.set_xlabel("Epoch")
        ax_loss.legend()

        if "accuracy" in history_dict:
            ax_acc.plot(history_dict["accuracy"], label="Train Accuracy")
        if "val_accuracy" in history_dict:
            ax_acc.plot(history_dict["val_accuracy"], label="Val Accuracy")
        ax_acc.set_title("Accuracy")
        ax_acc.set_xlabel("Epoch")
        ax_acc.legend()

        self.figure.tight_layout()
        self.canvas.draw()


class LogPanel(ttk.LabelFrame):
    def __init__(self, parent, title: str = "Журнал та метрики"):
        super().__init__(parent, text=title, padding=6)
        self.text = tk.Text(self, wrap=tk.WORD, state=tk.DISABLED, height=14)
        self.text.pack(fill=tk.BOTH, expand=True)

    def append(self, message: str):
        def _write():
            self.text.configure(state=tk.NORMAL)
            self.text.insert(tk.END, message + "\n")
            self.text.see(tk.END)
            self.text.configure(state=tk.DISABLED)

        self.text.after(0, _write)