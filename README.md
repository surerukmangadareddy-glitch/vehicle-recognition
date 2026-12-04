# Vehicle Category Recognition (Car vs Bike)

Deep learning project (SDG 11: Sustainable Cities and Communities) that classifies
vehicle images as Bike or Car. It covers perceptron (AND/OR), an MLP for XOR,
an MLP and CNN on images, and pretrained ResNet18, EfficientNet-B0 and ConvNeXt-Tiny,
with a Flask dashboard.

Dataset: [Car vs Bike Classification Dataset](https://www.kaggle.com/datasets/utkarshsaxenadn/car-vs-bike-classification-dataset) (Kaggle)

## Setup
    pip install -r requirements.txt
    python download_data.py

## Run order
    python eda.py
    python and_perceptron.py
    python or_perceptron.py
    python xor_mlp.py
    python mlp_vehicle.py
    python cnn_vehicle.py
    python pretrained_vehicle.py     # edit MODEL_NAME and run for each model
    python compare_models.py
    python app.py                    # dashboard at http://127.0.0.1:5000

## Results (test set, 600 images)
| Model | Accuracy | Parameters | CPU latency |
|---|---|---|---|
| MLP | 81.33% | 3.2M | 1.27 ms |
| CNN | 95.83% | 1.1M | 2.70 ms |
| ResNet18 | 97.00% | 11.2M | 31.18 ms |
| EfficientNet-B0 | 97.33% | 4.0M | 21.15 ms |
| ConvNeXt-Tiny | 100.00% | 27.8M | 45.74 ms |

## Limitations
The models know only two classes (Bike, Car) and give no "unknown" answer. The MLP and CNN
used 64x64 inputs and the pretrained models 128x128 with a frozen backbone, so latency is
not a like-for-like comparison. Trained weights are not included; run the training scripts
to create them.