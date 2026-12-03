
from flask import Blueprint, render_template, request
import numpy as np
import pandas as pd
import pickle
import os
import threading

crop_bp = Blueprint("crop", __name__, url_prefix="/crop")

# ==========================================
# BASE DIRECTORY AND MODEL PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "RandomForest_crop.pkl"
)

ENCODER_PATH = os.path.join(
    BASE_DIR, "models", "crop_encoder.pkl"
)

# Support both filename cases to avoid Linux deployment issues.
DATASET_PATHS = [
    os.path.join(BASE_DIR, "models", "Crop_recommendation.csv"),
    os.path.join(BASE_DIR, "models", "crop_recommendation.csv")
]

# ==========================================
# LAZY LOADING
# ==========================================

model = None
crop_encoder = None

model_lock = threading.Lock()


def get_crop_assets():
    """
    Load Random Forest model and crop encoder
    only when the first crop prediction is requested.
    """

    global model, crop_encoder

    if model is None or crop_encoder is None:

        with model_lock:

            if model is None or crop_encoder is None:

                print("Loading Crop Recommendation model...")

                with open(MODEL_PATH, "rb") as file:
                    loaded_model = pickle.load(file)

                with open(ENCODER_PATH, "rb") as file:
                    loaded_encoder = pickle.load(file)

                model = loaded_model
                crop_encoder = loaded_encoder

                print("Crop Recommendation model loaded successfully.")

    return model, crop_encoder


# ==========================================
# LOAD DATASET
# ==========================================

df = None

for path in DATASET_PATHS:
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            print(f"Crop dataset loaded: {path}")
            break
        except Exception as e:
            print(f"Dataset loading error: {e}")

if df is None:
    print("WARNING: Crop recommendation dataset not found.")


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_crop_features(crop_name: str):
    """
    Return average feature values for the given crop.
    """

    if df is None:
        return None

    crop_data = df[
        df["label"].str.lower() == crop_name.lower()
    ]

    if crop_data.empty:
        return None

    return crop_data[
        [
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]
    ].mean().to_dict()


def calculate_fertilizer_requirements(
    crop_name: str,
    soil_data: dict,
    land_area: float
):
    """
    Calculate fertilizer requirements using
    ideal crop conditions and soil report.
    """

    ideal = get_crop_features(crop_name)

    if ideal is None:
        return None, None, None

    requirements = {}
    fertilizer_recommendations = {}

    # Nitrogen
    n_diff = max(0, ideal["N"] - soil_data.get("N", 0))
    n_needed = n_diff * land_area

    requirements["N"] = n_needed

    if n_needed > 0:
        urea_needed = n_needed / 0.46

        fertilizer_recommendations["Nitrogen"] = (
            f"Add {urea_needed:.2f} kg Urea"
        )

    # Phosphorus
    p_diff = max(0, ideal["P"] - soil_data.get("P", 0))
    p_needed = p_diff * land_area

    requirements["P"] = p_needed

    if p_needed > 0:
        dap_needed = p_needed / 0.20

        fertilizer_recommendations["Phosphorus"] = (
            f"Add {dap_needed:.2f} kg DAP"
        )

    # Potassium
    k_diff = max(0, ideal["K"] - soil_data.get("K", 0))
    k_needed = k_diff * land_area

    requirements["K"] = k_needed

    if k_needed > 0:
        mop_needed = k_needed / 0.50

        fertilizer_recommendations["Potassium"] = (
            f"Add {mop_needed:.2f} kg MOP"
        )

    # pH adjustment
    current_ph = soil_data.get("ph", ideal["ph"])

    if current_ph < 6.0:

        ph_suggestion = (
            f"Soil is acidic (pH={current_ph:.2f}). "
            "Add agricultural lime to raise pH."
        )

        fertilizer_recommendations["pH"] = "Apply Lime (CaCO₃)"

    elif current_ph > 7.5:

        ph_suggestion = (
            f"Soil is alkaline (pH={current_ph:.2f}). "
            "Add elemental sulfur or gypsum to lower pH."
        )

        fertilizer_recommendations["pH"] = (
            "Apply Gypsum or Sulfur"
        )

    else:

        ph_suggestion = (
            f"Soil pH ({current_ph:.2f}) is within optimal range."
        )

    return (
        requirements,
        ph_suggestion,
        fertilizer_recommendations
    )


# ==========================================
# CROP RECOMMENDATION HOME
# ==========================================

@crop_bp.route("/", methods=["GET"])
def home():

    return render_template(
        "index.html",
        prediction_text="",
        ideal_conditions_text=""
    )


# ==========================================
# CROP PREDICTION
# ==========================================

@crop_bp.route("/predict", methods=["POST"])
def predict():

    try:

        # Collect inputs
        N = request.form["N"]
        P = request.form["P"]
        K = request.form["K"]

        temperature = request.form["temperature"]
        humidity = request.form["humidity"]
        ph = request.form["ph"]
        rainfall = request.form["rainfall"]

        # Validate numeric inputs
        try:

            (
                n,
                p,
                k,
                temperature_f,
                humidity_f,
                ph_f,
                rainfall_f
            ) = map(
                float,
                [
                    N,
                    P,
                    K,
                    temperature,
                    humidity,
                    ph,
                    rainfall
                ]
            )

        except ValueError:

            return render_template(
                "index.html",
                prediction_text=(
                    "❌ Error: All inputs must be numeric."
                ),
                ideal_conditions_text=""
            )

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[
                n,
                p,
                k,
                temperature_f,
                humidity_f,
                ph_f,
                rainfall_f
            ]],
            columns=[
                "N",
                "P",
                "K",
                "temperature",
                "humidity",
                "ph",
                "rainfall"
            ]
        )

        # Load model only when prediction is requested
        try:

            current_model, current_encoder = get_crop_assets()

        except Exception as e:

            print(f"Crop model loading error: {e}")

            return render_template(
                "index.html",
                prediction_text=(
                    "❌ Error: Model could not be loaded."
                ),
                ideal_conditions_text=""
            )

        # Predict probabilities
        probabilities = current_model.predict_proba(
            input_data
        )[0]

        # Get top 3 predictions
        top_indices = np.argsort(probabilities)[::-1][:3]

        top_crops_encoded = current_model.classes_[top_indices]

        top_crops = current_encoder.inverse_transform(
            top_crops_encoded
        )

        top_probs = probabilities[top_indices]

        recommended = [
            f"{crop} ({prob * 100:.1f}%)"
            for crop, prob in zip(top_crops, top_probs)
        ]

        result_text = (
            "🌱 Recommended Crops: "
            + ", ".join(recommended)
        )

        return render_template(
            "index.html",
            prediction_text=result_text,
            ideal_conditions_text=""
        )

    except Exception as e:

        print(f"Crop prediction error: {e}")

        return render_template(
            "index.html",
            prediction_text=(
                "❌ Error: Something went wrong with prediction."
            ),
            ideal_conditions_text=""
        )


# ==========================================
# IDEAL CROP CONDITIONS
# ==========================================

@crop_bp.route("/ideal_conditions", methods=["POST"])
def ideal_conditions_route():

    crop_name = request.form["crop_name"]

    conditions = get_crop_features(crop_name)

    if conditions:

        result_text = (
            f"🌾 Ideal conditions for {crop_name.capitalize()}: "
            f"N: {conditions['N']:.2f}, "
            f"P: {conditions['P']:.2f}, "
            f"K: {conditions['K']:.2f}, "
            f"Temperature: {conditions['temperature']:.2f}°C, "
            f"Humidity: {conditions['humidity']:.2f}%, "
            f"pH: {conditions['ph']:.2f}, "
            f"Rainfall: {conditions['rainfall']:.2f} mm"
        )

    else:

        result_text = (
            f"❌ No ideal conditions found for crop: {crop_name}"
        )

    return render_template(
        "index.html",
        prediction_text=result_text,
        ideal_conditions_text=""
    )


# ==========================================
# FERTILIZER CALCULATOR
# ==========================================

@crop_bp.route("/fertilizer_calc", methods=["POST"])
def fertilizer_calc():

    try:

        crop_name = request.form["crop_name"]
        land_area = float(request.form["land_area"])

        # Soil report
        N = float(request.form["N"])
        P = float(request.form["P"])
        K = float(request.form["K"])
        ph = float(request.form["ph"])

        soil_report = {
            "N": N,
            "P": P,
            "K": K,
            "ph": ph
        }

        (
            requirements,
            ph_suggestion,
            fert_recos
        ) = calculate_fertilizer_requirements(
            crop_name,
            soil_report,
            land_area
        )

        if requirements:

            result_text = (
                f"🌱 Fertilizer recommendation for "
                f"{crop_name.capitalize()} on {land_area} ha:<br>"
                f"➤ Nitrogen (N) deficit: "
                f"{requirements['N']:.2f} kg<br>"
                f"➤ Phosphorus (P) deficit: "
                f"{requirements['P']:.2f} kg<br>"
                f"➤ Potassium (K) deficit: "
                f"{requirements['K']:.2f} kg<br><br>"
                f"💡 pH Suggestion: {ph_suggestion}<br><br>"
                f"🧪 Recommended Fertilizers:<br>"
                + "<br>".join(
                    [f"• {v}" for v in fert_recos.values()]
                )
            )

        else:

            result_text = (
                f"❌ Could not calculate requirements for {crop_name}"
            )

        return render_template(
            "index.html",
            prediction_text=result_text,
            ideal_conditions_text=""
        )

    except Exception as e:

        print(f"Fertilizer calculation error: {e}")

        return render_template(
            "index.html",
            prediction_text=(
                "❌ Error: Fertilizer calculation failed."
            ),
            ideal_conditions_text=""
        )
