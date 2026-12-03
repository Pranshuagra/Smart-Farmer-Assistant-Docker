
# crop_apps/sugarcane_blueprint.py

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

sugarcane_bp = Blueprint(
    "sugarcane", __name__, url_prefix="/sugarcane"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads", "sugarcane")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

SUGARCANE_MODEL_PATH = os.path.join(
    BASE_DIR, "models", "sugarcane_best_resnet18.pth"
)
SUGARCANE_CLASSES_PATH = os.path.join(
    BASE_DIR, "models", "sugarcane_class_names.npy"
)
DISEASE_KNOWLEDGE_FILE = os.path.join(
    BASE_DIR, "disease_knowledge", "sugarcane_disease.json"
)


def load_classes():
    try:
        return np.load(
            SUGARCANE_CLASSES_PATH, allow_pickle=True
        ).tolist()
    except Exception as e:
        print(f"Sugarcane classes loading error: {e}")
        return ["sugarcane_healthy"]


def load_knowledge():
    try:
        with open(DISEASE_KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Sugarcane knowledge loading error: {e}")
        return {}


SUGARCANE_CLASSES = load_classes()
DISEASE_KNOWLEDGE = load_knowledge()

# Lazy loading
sugarcane_model = None
model_lock = threading.Lock()


def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features, len(SUGARCANE_CLASSES)
    )

    state_dict = torch.load(
        SUGARCANE_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()
    return model


def get_model():
    global sugarcane_model

    if sugarcane_model is None:
        with model_lock:
            if sugarcane_model is None:
                print("Loading Sugarcane model...")
                sugarcane_model = load_model()
                print("Sugarcane model loaded successfully.")

    return sugarcane_model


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

        return SUGARCANE_CLASSES[idx], probs[idx].item() * 100

    except Exception as e:
        print(f"Sugarcane prediction error: {e}")
        return "Prediction failed", 0


def get_disease_info(name):
    return DISEASE_KNOWLEDGE.get(name, {
        "description": "No information available.",
        "cause": "Unknown",
        "treatment": ["Consult expert"],
        "prevention": ["Good agricultural practices"]
    })


@sugarcane_bp.route("/")
def index():
    return render_template(
        "crop_index.html",
        crop_name="sugarcane",
        classes=SUGARCANE_CLASSES,
        total_classes=len(SUGARCANE_CLASSES)
    )


@sugarcane_bp.route("/upload", methods=["POST"])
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
        "crop": "sugarcane",
        "prediction": disease,
        "confidence": f"{confidence:.2f}%",
        "disease_info": info,
        "image_path": f"/static/uploads/sugarcane/{filename}"
    })


@sugarcane_bp.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "crop": "sugarcane",
        "model_loaded": sugarcane_model is not None,
        "classes_count": len(SUGARCANE_CLASSES)
    })
