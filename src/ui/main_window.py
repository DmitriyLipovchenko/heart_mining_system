from pathlib import Path
import tkinter as tk
from tkinter import ttk

from src.ui.tabs.lab1_2_classification_tab import ClassificationLabTab
from src.ui.tabs.lab3_clustering_tab import ClusteringLabTab
from src.ui.tabs.lab4_fuzzy_tab import FuzzyLabTab
from src.ui.tabs.lab5_genetic_tab import GeneticLabTab
from src.ui.tabs.lab6_regression_tab import RegressionLabTab
from src.ui.tabs.lab7_trees_tab import DecisionTreesLabTab
from src.ui.tabs.lab8_cnn_tab import CnnLabTab


class CardioDiagnosticMainWindow:
    def __init__(self, root: tk.Tk, base_dir: Path):
        self.root = root
        self.base_dir = Path(base_dir)

        self.root.title("Повноциклова система оцінки кардіоризиків — Data Mining")
        self.root.geometry("1180x760")
        self.root.minsize(980, 640)

        self._tab_specs: list[tuple[str, callable]] = []
        self._build_header()
        self._build_notebook()

    def _build_header(self):
        header = ttk.Frame(self.root, padding=(10, 8, 10, 4))
        header.pack(fill=tk.X)

        ttk.Label(
            header,
            text="End-to-end Cardiovascular Diagnostic Risk Assessment",
            font=("Segoe UI", 12, "bold"),
        ).pack(side=tk.LEFT)

        ttk.Button(
            header,
            text="Відкрити поточну вкладку в окремому вікні",
            command=self._pop_out_current_tab,
        ).pack(side=tk.RIGHT)

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(4, 10))

        self._register_tab(
            title="ЛР №1–2: Класифікація та ризик",
            factory=lambda parent: ClassificationLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №3: Кластеризація",
            factory=lambda parent: ClusteringLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №4: Нейро-нечіткі системи",
            factory=lambda parent: FuzzyLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №5: Генетичні алгоритми",
            factory=lambda parent: GeneticLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №6: Функціональні залежності",
            factory=lambda parent: RegressionLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №7: Дерева рішень",
            factory=lambda parent: DecisionTreesLabTab(parent, self.base_dir),
        )

        self._register_tab(
            title="ЛР №8: CNN (зображення і текст)",
            factory=lambda parent: CnnLabTab(parent, self.base_dir),
        )

    def _register_tab(self, title: str, factory):
        self._tab_specs.append((title, factory))
        frame = factory(self.notebook)
        self.notebook.add(frame, text=title)

    def _pop_out_current_tab(self):
        current_idx = self.notebook.index("current")
        if current_idx < 0 or current_idx >= len(self._tab_specs):
            return

        title, factory = self._tab_specs[current_idx]
        win = tk.Toplevel(self.root)
        win.title(f"{title} — Окреме вікно")
        win.geometry("1120x720")

        tab_instance = factory(win)
        tab_instance.pack(fill=tk.BOTH, expand=True)


def run_application(base_dir: Path | None = None):
    root = tk.Tk()
    resolved_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent.parent
    CardioDiagnosticMainWindow(root, resolved_dir)
    root.mainloop()