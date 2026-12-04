import torch
import torch.nn as nn
from torchvision import models
from train_utils import train_model

# Choose one: "resnet18", "efficientnet_b0", "convnext_tiny"
MODEL_NAME = "convnext_tiny"
IMG_SIZE = 128          # bigger than 64 so pretrained models see more detail


class Normalize(nn.Module):
    """Pretrained models expect ImageNet-normalized input."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def build(name):
    if name == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        for p in net.parameters():
            p.requires_grad = False          # freeze the pretrained part
        net.fc = nn.Linear(net.fc.in_features, 2)
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        for p in net.parameters():
            p.requires_grad = False
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
    elif name == "convnext_tiny":
        net = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        for p in net.parameters():
            p.requires_grad = False
        net.classifier[2] = nn.Linear(net.classifier[2].in_features, 2)
    else:
        raise ValueError("Unknown model name")
    return nn.Sequential(Normalize(), net)


if __name__ == "__main__":
    model = build(MODEL_NAME)
    train_model(model, MODEL_NAME + "_vehicle", epochs=5, lr=1e-3, img_size=IMG_SIZE)