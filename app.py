import base64
import io
import json
from flask import Flask, render_template, request, abort
from PIL import Image
from config import RESULTS_DIR
from predict import predict, REGISTRY

app = Flask(__name__)

MODELS = {
    "mlp_vehicle": "MLP",
    "cnn_vehicle": "CNN",
    "resnet18_vehicle": "ResNet18",
    "efficientnet_b0_vehicle": "EfficientNet-B0",
    "convnext_tiny_vehicle": "ConvNeXt-Tiny",
}
GATES = {"and_perceptron": "AND Gate", "or_perceptron": "OR Gate", "xor_mlp": "XOR Gate"}


def load(name):
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


@app.context_processor
def menu():
    return {"MODELS": MODELS, "GATES": GATES}


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/gate/<name>")
def gate(name):
    if name not in GATES:
        abort(404)
    r = load(name)
    if r is None:
        abort(404)
    rows = [{"x1": int(i[0]), "x2": int(i[1]), "actual": a, "prob": p, "pred": d}
            for i, a, p, d in zip(r["inputs"], r["actual"], r["probabilities"], r["predictions"])]
    return render_template("gate.html", title=GATES[name], r=r, rows=rows)


@app.route("/eda")
def eda():
    return render_template("eda.html", r=load("eda"))


@app.route("/model/<name>")
def model(name):
    if name not in MODELS:
        abort(404)
    r = load(name)
    if r is None:
        abort(404)
    return render_template("model.html", title=MODELS[name], name=name, r=r)


@app.route("/compare")
def compare():
    return render_template("compare.html", rows=load("comparison"))


@app.route("/predict", methods=["GET", "POST"])
def predict_page():
    result, error = None, None
    chosen = "convnext_tiny_vehicle"
    if request.method == "POST":
        chosen = request.form.get("model", chosen)
        file = request.files.get("image")
        if chosen not in REGISTRY:
            error = "Unknown model."
        elif file is None or file.filename == "":
            error = "Please choose an image first."
        else:
            try:
                img = Image.open(file.stream)
                img.load()
                result = predict(img, chosen)
                preview = img.convert("RGB")
                preview.thumbnail((400, 400))
                buf = io.BytesIO()
                preview.save(buf, format="PNG")
                result["image"] = base64.b64encode(buf.getvalue()).decode()
            except Exception:
                error = "That file could not be read as an image."
    return render_template("predict.html", result=result, error=error, chosen=chosen)


if __name__ == "__main__":
    app.run(debug=True)