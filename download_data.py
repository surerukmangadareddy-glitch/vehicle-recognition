import shutil
from pathlib import Path
import kagglehub

# Download latest version (goes to a Kaggle cache folder)
path = kagglehub.dataset_download("utkarshsaxenadn/car-vs-bike-classification-dataset")
print("Downloaded to:", path)

# Copy into our project's data folder
target = Path(__file__).resolve().parent / "data" / "car_vs_bike"
if not target.exists():
    shutil.copytree(path, target)
print("Copied to:", target)