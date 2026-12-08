from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
RESULTS_DIR = DATA_DIR / "results"
DEADZONE_WEIGHTS_PATH = (
    DATA_DIR
    / "models_only_dead_zones_v10"
    / "final_base_v1"
    / "model_weights_best.pth"
)
