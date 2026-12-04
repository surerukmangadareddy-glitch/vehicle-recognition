from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "car_vs_bike" / "Car-Bike-Dataset"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "saved_models"
CHART_DIR = ROOT / "static" / "charts"

IMG_SIZE = 64
BATCH_SIZE = 32
SEED = 42

for d in (RESULTS_DIR, MODEL_DIR, CHART_DIR):
    d.mkdir(parents=True, exist_ok=True)