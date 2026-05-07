import argparse
import csv
import os
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(".cache").resolve()))

import matplotlib.pyplot as plt


def _read_csv(path: Path) -> List[List[str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return [list(row) for row in csv.reader(f)]


def _format_cell(value: str) -> str:
    if value == "":
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    if value.isdigit():
        return value
    return f"{number:.4f}"


def render_csv_table(csv_path: Path, image_path: Path) -> None:
    rows = _read_csv(csv_path)
    if not rows:
        return

    header = rows[0]
    body = [[_format_cell(cell) for cell in row] for row in rows[1:]]
    if not body:
        body = [["" for _ in header]]

    max_cell_len = max(len(cell) for row in [header] + body for cell in row)
    fig_width = max(8.0, min(24.0, 1.35 * len(header) + 0.08 * max_cell_len))
    fig_height = max(2.2, min(32.0, 0.45 * (len(body) + 1) + 1.2))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=180)
    ax.axis("off")
    ax.set_title(csv_path.stem, fontsize=13, fontweight="bold", pad=12)

    table = ax.table(
        cellText=body,
        colLabels=header,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)

    for (row_idx, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D0D7DE")
        cell.set_linewidth(0.6)
        if row_idx == 0:
            cell.set_facecolor("#F2F4F7")
            cell.set_text_props(weight="bold", color="#111827")
        else:
            cell.set_facecolor("#FFFFFF" if row_idx % 2 else "#FAFAFA")

    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(image_path, bbox_inches="tight")
    plt.close(fig)


def render_all_tables(input_dir: Path, output_dir: Path) -> List[Path]:
    csv_paths = sorted(input_dir.glob("*.csv"))
    image_paths: List[Path] = []
    for csv_path in csv_paths:
        image_path = output_dir / f"{csv_path.stem}.png"
        render_csv_table(csv_path, image_path)
        image_paths.append(image_path)
        print(f"Imagen lista: {image_path}", flush=True)
    return image_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Renderiza las tablas CSV de model_comparison como PNG.")
    parser.add_argument(
        "--input-dir",
        default="data/processed/model_comparison",
        help="Directorio con los CSV generados por evaluate_model_comparison.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/model_comparison/images",
        help="Directorio destino para las imagenes PNG.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de entrada: {input_dir}")

    images = render_all_tables(input_dir=input_dir, output_dir=output_dir)
    print(f"Total imagenes generadas: {len(images)}", flush=True)


if __name__ == "__main__":
    main()
