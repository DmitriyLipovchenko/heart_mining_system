from datetime import datetime
from pathlib import Path
from matplotlib.figure import Figure


def save_figure_report(fig: Figure, output_path: str | Path, dpi: int = 150) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".svg"}:
        path = path.with_suffix(".png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_text_report(
    title: str,
    sections: dict[str, str | dict | list],
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() != ".txt":
        path = path.with_suffix(".txt")

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"=== {title} ===",
        f"Дата формування: {timestamp}",
        "-" * 50,
    ]

    for section_name, content in sections.items():
        lines.append(f"\n[{section_name}]")
        if isinstance(content, dict):
            for k, v in content.items():
                if isinstance(v, float):
                    lines.append(f"  {k}: {v:.4f}")
                else:
                    lines.append(f"  {k}: {v}")
        elif isinstance(content, list):
            for item in content:
                lines.append(f"  - {item}")
        else:
            lines.append(f"  {content}")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path