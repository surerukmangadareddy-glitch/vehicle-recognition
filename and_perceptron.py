import json
import torch
import torch.nn as nn
from config import RESULTS_DIR, SEED

GATE = "AND"
TARGETS = [0, 0, 0, 1]      # for OR use [0, 1, 1, 1]

torch.manual_seed(SEED)
X = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.float32)
y = torch.tensor(TARGETS, dtype=torch.float32).reshape(-1, 1)

model = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())   # 1 neuron
loss_fn = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1.0)

losses = []
for epoch in range(2000):
    optimizer.zero_grad()
    loss = loss_fn(model(X), y)
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

with torch.no_grad():
    probs = model(X).flatten().tolist()
preds = [1 if p >= 0.5 else 0 for p in probs]
accuracy = sum(int(p == t) for p, t in zip(preds, TARGETS)) / 4

print(f"{GATE} gate")
for inp, p, pr, t in zip(X.tolist(), probs, preds, TARGETS):
    print(inp, "probability:", round(p, 4), "predicted:", pr, "actual:", t)
print("Accuracy:", accuracy * 100, "%")

result = {
    "gate": GATE, "accuracy": accuracy,
    "inputs": X.tolist(), "actual": TARGETS,
    "probabilities": probs, "predictions": preds,
    "loss_curve": losses[::20],
}
with open(RESULTS_DIR / f"{GATE.lower()}_perceptron.json", "w") as f:
    json.dump(result, f, indent=2)