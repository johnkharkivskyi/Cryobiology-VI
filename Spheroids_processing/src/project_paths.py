from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw_data"
PROCESSED_DATA_DIR = DATA_DIR / "processed_data"
RESULTS_DIR = DATA_DIR / "results"
# Earlier InstanSeg dead-zone model (--deadzone-model instanseg): one checkpoint, the former
# data/models_only_dead_zones_v10/final_base_v1/model_weights_best.pth, stored in the repository.
DEADZONE_WEIGHTS_PATH = PROJECT_ROOT / "models" / "dead_zones_instanseg.pth"

# U-Net dead-zone model (default dead-zone stage): its code is the dead_zones_unet folder of the repository,
# its weights are stored in the repository.
UNET_CODE_DIR = PROJECT_ROOT.parent / "dead_zones_unet"
UNET_WEIGHTS_PATH = PROJECT_ROOT / "models" / "dead_zones_unet.pt"
