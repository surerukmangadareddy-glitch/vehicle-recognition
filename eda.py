import json
import random
import matplotlib
matplotlib.use("Agg")          # saves charts as files instead of opening windows
import matplotlib.pyplot as plt
from PIL import Image
from config import TRAIN_DIR, VAL_DIR, TEST_DIR, CHART_DIR, RESULTS_DIR, SEED

EXTS = {".jpg", ".jpeg", ".png"}
splits = {"train": TRAIN_DIR, "val": VAL_DIR, "test": TEST_DIR}
classes = sorted(p.name for p in TRAIN_DIR.iterdir() if p.is_dir())

def list_images(folder):
    return [f for f in folder.iterdir() if f.suffix.lower() in EXTS]

# 1. Count images per split and class
counts = {s: {c: len(list_images(d / c)) for c in classes} for s, d in splits.items()}
print("Image counts:", counts)

# 2. Bar chart of the counts
fig, ax = plt.subplots(figsize=(6, 4))
width = 0.35
for i, c in enumerate(classes):
    ax.bar([x + i * width for x in range(3)],
           [counts[s][c] for s in splits], width, label=c)
ax.set_xticks([x + width / 2 for x in range(3)])
ax.set_xticklabels(list(splits))
ax.set_ylabel("Images")
ax.set_title("Images per split and class")
ax.legend()
fig.savefig(CHART_DIR / "class_counts.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 3. Sample images grid (5 per class)
random.seed(SEED)
fig, axes = plt.subplots(len(classes), 5, figsize=(12, 5))
for r, c in enumerate(classes):
    for col, f in enumerate(random.sample(list_images(TRAIN_DIR / c), 5)):
        axes[r][col].imshow(Image.open(f).convert("RGB"))
        axes[r][col].axis("off")
        if col == 0:
            axes[r][col].set_title(c, loc="left")
fig.savefig(CHART_DIR / "samples.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 4. Save results for the dashboard later
with open(RESULTS_DIR / "eda.json", "w") as f:
    json.dump({"classes": classes, "counts": counts}, f, indent=2)
print("Charts saved in", CHART_DIR)