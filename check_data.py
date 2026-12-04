from pathlib import Path

root = Path(__file__).resolve().parent / "data" / "car_vs_bike"

for folder in sorted(p for p in root.rglob("*") if p.is_dir()):
    count = sum(1 for f in folder.iterdir()
                if f.suffix.lower() in [".jpg", ".jpeg", ".png"])
    print(folder.relative_to(root), "->", count, "images")