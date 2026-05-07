import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_MODELS = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(SRC_MODELS))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_model_comparison import main as run_model_comparison  # noqa: E402
from render_model_comparison_tables import render_all_tables  # noqa: E402


def main() -> None:
    os.chdir(PROJECT_ROOT)
    output_dir = PROJECT_ROOT / "data" / "processed" / "model_comparison"
    images_dir = output_dir / "images"

    print("=== Ejecutando comparacion completa ===", flush=True)
    print("DT: manual_target_return = p90 RTG train * 1.25", flush=True)
    print("Modelos: Popularity, BehaviorCloning, DecisionTransformer, TrajectoryTransformer", flush=True)
    run_model_comparison()

    print("\n=== Renderizando tablas como imagenes ===", flush=True)
    images = render_all_tables(input_dir=output_dir, output_dir=images_dir)
    print("\nListo.", flush=True)
    print(f"CSV: {output_dir}", flush=True)
    print(f"Imagenes: {images_dir}", flush=True)
    print(f"Total imagenes: {len(images)}", flush=True)


if __name__ == "__main__":
    main()
