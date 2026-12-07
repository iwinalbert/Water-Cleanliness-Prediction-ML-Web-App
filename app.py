import logging
import os
import pickle
import threading

import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pickle")
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

month_dict = {
    "April": 0,
    "August": 1,
    "December": 2,
    "February": 3,
    "January": 4,
    "July": 5,
    "June": 6,
    "March": 7,
    "May": 8,
    "November": 9,
    "October": 10,
    "September": 11,
}

color_of_water = {
    "Colorless": 0,
    "Faint Yellow": 1,
    "Light Yellow": 2,
    "Near Colorless": 3,
    "Yellow": 4,
}

water_body = {
    "Aquifer": 0,
    "Ground": 1,
    "Lake": 2,
    "Reservoir": 3,
    "River": 4,
    "Spring": 5,
    "Stream": 6,
    "Well": 7,
}

_MONTH_LOOKUP = {k.lower(): v for k, v in month_dict.items()}
_COLOR_LOOKUP = {k.lower(): v for k, v in color_of_water.items()}
_WATER_BODY_LOOKUP = {k.lower(): v for k, v in water_body.items()}

_model_lock = threading.Lock()
_cached_model = None


class ValidationError(ValueError):
    """Raised when user-supplied water quality parameters are missing or invalid."""


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained model file cannot be loaded."""


def _apply_sklearn_compat(classifier):
    """Patch scikit-learn 1.3.x pickled trees for compatibility with >=1.4."""
    if not hasattr(classifier, "monotonic_cst"):
        classifier.monotonic_cst = None
    for estimator in getattr(classifier, "estimators_", []):
        if not hasattr(estimator, "monotonic_cst"):
            estimator.monotonic_cst = None
    return classifier


def load_model(model_path=MODEL_PATH):
    """Load and cache the trained classifier from disk."""
    global _cached_model
    if _cached_model is not None and model_path == MODEL_PATH:
        return _cached_model

    with _model_lock:
        if _cached_model is not None and model_path == MODEL_PATH:
            return _cached_model

        if not os.path.exists(model_path):
            raise ModelNotAvailableError(
                f"Model file not found at {model_path}."
            )

        with open(model_path, "rb") as f:
            header = f.read(len(LFS_POINTER_PREFIX))
            if header.startswith(LFS_POINTER_PREFIX):
                raise ModelNotAvailableError(
                    "model.pickle is an unfetched Git LFS pointer. "
                    "Run 'git lfs pull' to download the trained model."
                )
            f.seek(0)
            classifier = pickle.load(f)

        classifier = _apply_sklearn_compat(classifier)
        if model_path == MODEL_PATH:
            _cached_model = classifier
        return classifier


def predict(dataset):
    """Run potability inference on a 2D numpy feature array."""
    classifier = load_model()
    ans = classifier.predict(dataset)
    if int(ans[0]) == 1:
        return "drinkable water"
    return "not drinkable"


def _require_field(data, key):
    value = data.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValidationError(f"Missing required parameter: '{key}'.")
    return value


def _parse_float(data, key, min_val=None, max_val=None):
    raw = _require_field(data, key)
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Parameter '{key}' must be a valid number.") from exc
    if not np.isfinite(val):
        raise ValidationError(f"Parameter '{key}' must be a finite number.")
    if min_val is not None and val < min_val:
        raise ValidationError(f"Parameter '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValidationError(f"Parameter '{key}' must be <= {max_val}.")
    return val


def _parse_int(data, key, min_val=None, max_val=None):
    raw = _require_field(data, key)
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Parameter '{key}' must be a valid integer.") from exc
    if min_val is not None and val < min_val:
        raise ValidationError(f"Parameter '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValidationError(f"Parameter '{key}' must be <= {max_val}.")
    return val


def _parse_category(data, key, lookup, allowed_values):
    raw = str(_require_field(data, key)).strip()
    mapped = lookup.get(raw.lower())
    if mapped is None:
        options = ", ".join(allowed_values.keys())
        raise ValidationError(
            f"Invalid value '{raw}' for '{key}'. Expected one of: {options}."
        )
    return mapped


def build_feature_vector(data):
    """Validate input parameters and assemble the 22-feature vector."""
    ph = _parse_float(data, "ph", min_val=0.0, max_val=14.0)
    iron = _parse_float(data, "iron", min_val=0.0)
    nitrate = _parse_float(data, "nitrate", min_val=0.0)
    chloride = _parse_float(data, "chloride", min_val=0.0)
    lead = _parse_float(data, "lead", min_val=0.0)
    zinc = _parse_float(data, "zinc", min_val=0.0)
    turbidity = _parse_float(data, "turbidity", min_val=0.0)
    color = _parse_category(data, "color", _COLOR_LOOKUP, color_of_water)
    fluoride = _parse_float(data, "fluoride", min_val=0.0)
    copper = _parse_float(data, "copper", min_val=0.0)
    odor = _parse_float(data, "odor", min_val=0.0)
    sulphate = _parse_float(data, "sulphate", min_val=0.0)
    conductivity = _parse_float(data, "conductivity", min_val=0.0)
    chlorine = _parse_float(data, "chlorine", min_val=0.0)
    manganese = _parse_float(data, "manganese", min_val=0.0)
    total_dissolved_solids = _parse_float(
        data, "total_dissolved_solids", min_val=0.0
    )
    source = _parse_category(data, "source", _WATER_BODY_LOOKUP, water_body)
    water_temperature = _parse_float(data, "water_temperature")
    air_temperature = _parse_float(data, "air_temperature")
    month = _parse_category(data, "month", _MONTH_LOOKUP, month_dict)
    date = _parse_int(data, "date", min_val=1, max_val=31)
    time_of_the_day = _parse_int(data, "time_of_the_day", min_val=0, max_val=23)

    # Preserve exact feature order expected by the trained classifier.
    features = [
        ph,
        iron,
        nitrate,
        chloride,
        lead,
        zinc,
        color,
        turbidity,
        fluoride,
        copper,
        odor,
        sulphate,
        conductivity,
        chlorine,
        manganese,
        total_dissolved_solids,
        source,
        water_temperature,
        air_temperature,
        month,
        date,
        time_of_the_day,
    ]
    return np.array(features, dtype=float).reshape(1, -1)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    model_ready = _cached_model is not None
    if not model_ready and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model_ready = not f.read(len(LFS_POINTER_PREFIX)).startswith(
                LFS_POINTER_PREFIX
            )
    return jsonify({"status": "ok", "model_available": model_ready}), 200


@app.route("/predict", methods=["POST"])
def get_prediction():
    try:
        features = build_feature_vector(request.form)
        prediction = predict(features)
        return render_template("result.html", prediction=prediction)
    except ValidationError as exc:
        logger.warning("Validation error on /predict: %s", exc)
        return f"Bad request: {exc}", 400
    except ModelNotAvailableError as exc:
        logger.error("Model unavailable on /predict: %s", exc)
        return str(exc), 503
    except Exception:
        logger.exception("Unexpected error during prediction")
        return "Internal server error.", 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400
    try:
        features = build_feature_vector(payload)
        prediction = predict(features)
        return jsonify(
            {
                "prediction": prediction,
                "potable": prediction == "drinkable water",
            }
        ), 200
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except ModelNotAvailableError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        logger.exception("Unexpected error during API prediction")
        return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    app.run(host=host, port=port, debug=debug)
