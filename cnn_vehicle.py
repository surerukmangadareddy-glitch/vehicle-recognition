import torch.nn as nn
from config import IMG_SIZE
from train_utils import train_model

def block(c_in, c_out):
    # convolution -> normalize -> ReLU -> halve the image size
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

# 3 convolution blocks: 64x64 -> 32x32 -> 16x16 -> 8x8
model = nn.Sequential(
    block(3, 32),
    block(32, 64),
    block(64, 128),
    nn.Flatten(),
    nn.Linear(128 * 8 * 8, 128), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 2),          # 2 classes: Bike, Car
)

if __name__ == "__main__":
    train_model(model, "cnn_vehicle", epochs=15, lr=1e-3, img_size=IMG_SIZE)