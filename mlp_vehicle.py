import torch.nn as nn
from config import IMG_SIZE
from train_utils import train_model

# MLP: flatten the 64x64x3 image into 12288 numbers, then dense layers
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3 * IMG_SIZE * IMG_SIZE, 256), nn.ReLU(),
    nn.Linear(256, 64), nn.ReLU(),
    nn.Linear(64, 2),          # 2 classes: Bike, Car
)

if __name__ == "__main__":
    train_model(model, "mlp_vehicle", epochs=15, lr=1e-3, img_size=IMG_SIZE)