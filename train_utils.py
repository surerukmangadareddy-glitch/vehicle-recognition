import json
import time
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from config import RESULTS_DIR, MODEL_DIR, CHART_DIR, SEED
from load_data import get_loaders


def evaluate(model, loader, device):
    model.eval()
    labels_all, preds_all = [], []
    with torch.no_grad():
        for images, labels in loader:
            out = model(images.to(device))
            preds_all += out.argmax(1).cpu().tolist()
            labels_all += labels.tolist()
    return labels_all, preds_all


def measure_latency(model, img_size, runs=50):
    """Average CPU time (ms) to classify one image."""
    model.eval().cpu()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
    return (time.perf_counter() - start) / runs * 1000


def train_model(model, name, epochs=15, lr=1e-3, img_size=64):
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader, classes = get_loaders(img_size=img_size)

    model = model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr)

    history = {"train_loss": [], "val_acc": []}
    best_acc = 0.0
    weights_path = MODEL_DIR / f"{name}.pth"

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * images.size(0)
        train_loss = total / len(train_loader.dataset)

        yv, pv = evaluate(model, val_loader, device)
        val_acc = sum(int(a == b) for a, b in zip(yv, pv)) / len(yv)
        history["train_loss"].append(train_loss)
        history["val_acc"].append(val_acc)
        print(f"Epoch {epoch}/{epochs}  loss={train_loss:.4f}  val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), weights_path)

    # Final test with the best weights
    model.load_state_dict(torch.load(weights_path, map_location=device))
    yt, pt = evaluate(model, test_loader, device)
    test_acc = sum(int(a == b) for a, b in zip(yt, pt)) / len(yt)
    prec, rec, f1, _ = precision_recall_fscore_support(yt, pt, average="macro")
    cm = confusion_matrix(yt, pt).tolist()
    params = sum(p.numel() for p in model.parameters())
    latency = measure_latency(model, img_size)

    print(f"\n{name}: test accuracy = {test_acc * 100:.2f}%")
    print(f"precision={prec:.3f} recall={rec:.3f} f1={f1:.3f}")
    print(f"parameters={params:,}  latency={latency:.2f} ms/image (CPU)")
    print("confusion matrix:", cm)

    result = {
        "name": name, "classes": classes, "epochs": epochs,
        "test_accuracy": test_acc, "precision": prec, "recall": rec, "f1": f1,
        "confusion_matrix": cm, "parameters": params, "latency_ms": latency,
        "history": history,
    }
    with open(RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)

    # Training curves chart
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"])
    ax[0].set_title("Training loss")
    ax[0].set_xlabel("Epoch")
    ax[1].plot(history["val_acc"])
    ax[1].set_title("Validation accuracy")
    ax[1].set_xlabel("Epoch")
    fig.savefig(CHART_DIR / f"{name}_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return result