import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR, CHART_DIR

NAMES = ["mlp_vehicle", "cnn_vehicle", "resnet18_vehicle",
         "efficientnet_b0_vehicle", "convnext_tiny_vehicle"]
IMG = {"mlp_vehicle": 64, "cnn_vehicle": 64}      # others used 128

rows = []
for n in NAMES:
    with open(RESULTS_DIR / f"{n}.json") as f:
        r = json.load(f)
    rows.append({
        "name": n.replace("_vehicle", ""),
        "accuracy": r["test_accuracy"], "precision": r["precision"],
        "recall": r["recall"], "f1": r["f1"],
        "parameters": r["parameters"], "latency_ms": r["latency_ms"],
        "img_size": IMG.get(n, 128),
    })

print(f"{'Model':18}{'Acc %':>8}{'F1':>8}{'Params':>14}{'ms/img':>9}")
for r in rows:
    print(f"{r['name']:18}{r['accuracy']*100:8.2f}{r['f1']:8.3f}"
          f"{r['parameters']:14,}{r['latency_ms']:9.2f}")

with open(RESULTS_DIR / "comparison.json", "w") as f:
    json.dump(rows, f, indent=2)

names = [r["name"] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(names, [r["accuracy"] * 100 for r in rows])
ax[0].set_title("Test accuracy (%)")
ax[0].set_ylim(70, 101)
ax[1].bar(names, [r["latency_ms"] for r in rows])
ax[1].set_title("CPU latency (ms per image)")
for a in ax:
    a.tick_params(axis="x", rotation=30)
fig.savefig(CHART_DIR / "model_comparison.png", dpi=120, bbox_inches="tight")
print("Chart saved.")