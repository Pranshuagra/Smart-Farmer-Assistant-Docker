
# crop_apps/tomato_blueprint.py

from flask import Blueprint, render_template, request, jsonify
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import json
import threading
from werkzeug.utils import secure_filename

tomato_bp = Blueprint("tomato", __name__, url_prefix="/tomato")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads", "tomato")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

TOMATO_MODEL_PATH = os.path.join(BASE_DIR, "models", "tomato_best_resnet18.pth")
TOMATO_CLASSES_PATH = os.path.join(BASE_DIR, "models", "tomato_class_names.npy")
DISEASE_KNOWLEDGE_FILE = os.path.join(
    BASE_DIR, "disease_knowledge", "tomato_disease.json"
)


def load_classes():
    try:
        return np.load(TOMATO_CLASSES_PATH, allow_pickle=True).tolist()
    except Exception as e:
        print(f"Tomato classes loading error: {e}")
        return ["tomato_healthy"]


def load_knowledge():
    try:
        with open(DISEASE_KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Tomato knowledge loading error: {e}")
        return {}


TOMATO_CLASSES = load_classes()
DISEASE_KNOWLEDGE = load_knowledge()

# Lazy loading
tomato_model = None
model_lock = threading.Lock()


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(TOMATO_CLASSES))

    state_dict = torch.load(
        TOMATO_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_model():
    global tomato_model

    if tomato_model is None:
        with model_lock:
            if tomato_model is None:
                print("Loading Tomato model...")
                tomato_model = load_model()
                print("Tomato model loaded successfully.")

    return tomato_model


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def predict(img_path):
    try:
        model = get_model()

        img = Image.open(img_path).convert("RGB")
        tensor = transform(img).unsqueeze(0)

        with torch.inference_mode():
            outputs = model(tensor)
            probs = F.softmax(outputs, dim=1)[0]
            idx = torch.argmax(probs).item()

        return TOMATO_CLASSES[idx], probs[idx].item() * 100

    except Exception as e:
        print(f"Tomato prediction error: {e}")
        return "Prediction failed", 0


def get_disease_info(name):
    return DISEASE_KNOWLEDGE.get(name, {
        "description": "No information available.",
        "cause": "Unknown",
        "treatment": ["Consult expert"],
        "prevention": ["Good agricultural practices"]
    })


@tomato_bp.route("/")
def index():
    return render_template(
        "crop_index.html",
        crop_name="tomato",
        classes=TOMATO_CLASSES,
        total_classes=len(TOMATO_CLASSES)
    )


@tomato_bp.route("/upload", methods=["POST"])
def upload_file():
    file = request.files.get("file")

    if not file or not file.filename:
        return jsonify({"error": "No file uploaded"}), 400

    filename = secure_filename(file.filename)

    if not filename:
        return jsonify({"error": "Invalid filename"}), 400

    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    disease, confidence = predict(filepath)

    if disease == "Prediction failed":
        return jsonify({"error": "Prediction failed"}), 500

    info = get_disease_info(disease)

    return jsonify({
        "crop": "tomato",
        "prediction": disease,
        "confidence": f"{confidence:.2f}%",
        "disease_info": info,
        "image_path": f"/static/uploads/tomato/{filename}"
    })


@tomato_bp.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "crop": "tomato",
        "model_loaded": tomato_model is not None,
        "classes_count": len(TOMATO_CLASSES)
    })
