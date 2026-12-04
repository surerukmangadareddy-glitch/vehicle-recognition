import torch
from torchvision import transforms
import mlp_vehicle
import cnn_vehicle
from pretrained_vehicle import build
from config import MODEL_DIR

CLASSES = ["Bike", "Car"]   # same alphabetical order ImageFolder used in training

# name -> (how to build the empty model, image size used in training)
REGISTRY = {
    "mlp_vehicle": (lambda: mlp_vehicle.model, 64),
    "cnn_vehicle": (lambda: cnn_vehicle.model, 64),
    "resnet18_vehicle": (lambda: build("resnet18"), 128),
    "efficientnet_b0_vehicle": (lambda: build("efficientnet_b0"), 128),
    "convnext_tiny_vehicle": (lambda: build("convnext_tiny"), 128),
}

_cache = {}


def get_model(key):
    if key not in _cache:
        make, _ = REGISTRY[key]
        model = make()
        state = torch.load(MODEL_DIR / f"{key}.pth", map_location="cpu")
        model.load_state_dict(state)
        model.eval()
        _cache[key] = model
    return _cache[key]


def predict(pil_image, key):
    _, size = REGISTRY[key]
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    x = tf(pil_image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(get_model(key)(x), dim=1)[0].tolist()
    best = max(range(len(CLASSES)), key=lambda i: probs[i])
    return {
        "label": CLASSES[best],
        "confidence": probs[best],
        "scores": [{"name": c, "prob": p} for c, p in zip(CLASSES, probs)],
    }