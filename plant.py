# app.py
"""
AI-Powered Plant Security & Health Guardian - Backend (Flask)
Single-file example backend that:
 - accepts an uploaded image at /analyze
 - runs a plant-disease classifier (TensorFlow/Keras) if provided
 - runs an intrusion detector (YOLOv8 via ultralytics) if provided
 - falls back to simulated results if models aren't available
 - returns JSON with health result, suggestions, intrusion detections, and a small base64 thumbnail
Notes:
 - You must provide your own trained Keras model (saved_model or .h5) and/or YOLO weights for production.
 - This is a minimal example for development and integration with the single-file frontend.
"""

import io
import os
import base64
import time
from datetime import datetime
from typing import List, Dict, Any

from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# Optional imports; handled below with try/except so code runs even if missing.
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
except Exception:
    tf = None

try:
    # ultralytics package provides YOLO class (v8)
    from ultralytics import YOLO
except Exception:
    YOLO = None

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

# ---------- CONFIGURATION ----------
# Update these paths if you have real models
PLANT_MODEL_PATH = os.environ.get("PLANT_MODEL_PATH", "models/plant_classifier.h5")
YOLO_WEIGHTS_PATH = os.environ.get("YOLO_WEIGHTS_PATH", "models/yolov8n.pt")

# Labels for your plant classifier (adjust to your trained model's class order)
# Example: ['healthy', 'leaf_spot', 'pest', 'dry', 'sunlight_stress']
PLANT_LABELS = os.environ.get("PLANT_LABELS", "Healthy,Leaf Spot,Pest,Dry Soil,Sunlight Stress").split(",")

# Simple remedy mapping for labels (customize for your project)
REMEDY_MAP = {
    "Healthy": "No action needed. Keep regular watering and sunlight.",
    "Leaf Spot": "Remove affected leaves; apply neem oil spray weekly.",
    "Pest": "Use organic pesticide or neem solution; isolate affected plants.",
    "Dry Soil": "Water thoroughly early morning; check soil moisture sensors.",
    "Sunlight Stress": "Move plant to partial shade; avoid harsh midday sun."
}

# Load models if available
plant_model = None
yolo_model = None

def try_load_models():
    global plant_model, yolo_model
    # Load plant classifier
    if tf is not None and os.path.exists(PLANT_MODEL_PATH):
        try:
            plant_model = load_model(PLANT_MODEL_PATH)
            app.logger.info(f"Loaded plant model from {PLANT_MODEL_PATH}")
        except Exception as e:
            app.logger.warning(f"Failed to load plant model: {e}")
            plant_model = None
    else:
        app.logger.info("No TensorFlow model found or TensorFlow not installed. Using simulated plant predictions.")

    # Load YOLO model
    if YOLO is not None and os.path.exists(YOLO_WEIGHTS_PATH):
        try:
            yolo_model = YOLO(YOLO_WEIGHTS_PATH)
            app.logger.info(f"Loaded YOLO model from {YOLO_WEIGHTS_PATH}")
        except Exception as e:
            app.logger.warning(f"Failed to load YOLO model: {e}")
            yolo_model = None
    else:
        app.logger.info("No YOLO weights found or ultralytics not installed. Using simulated intrusion detection.")


# Helper: image -> base64 thumbnail (for quickly previewing on frontend)
def image_to_base64_thumb(img: Image.Image, size=(320, 240)) -> str:
    thumb = ImageOps.contain(img, size)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"

# Helper: preprocess for keras model (adjust as per your model's requirements)
def preprocess_for_plant_model(img: Image.Image, target_size=(224,224)):
    img = img.convert("RGB")
    img = ImageOps.fit(img, target_size, Image.ANTIALIAS)
    arr = tf.keras.preprocessing.image.img_to_array(img) if tf else None
    if arr is None:
        raise RuntimeError("TensorFlow not available for preprocessing.")
    arr = arr / 255.0
    arr = arr[None, ...]  # batch dim
    return arr

# Simulated plant classifier (used if real model is absent)
def simulated_plant_prediction() -> Dict[str, Any]:
    import random
    idx = random.randrange(len(PLANT_LABELS))
    label = PLANT_LABELS[idx].strip()
    confidence = round(random.uniform(0.6, 0.99), 2)
    return {"label": label, "confidence": confidence}

# Simulated intrusion detection
def simulated_intrusion_detection() -> List[Dict[str, Any]]:
    import random
    results = []
    # 20% chance of human detection, 15% chance of animal detection
    if random.random() < 0.20:
        results.append({"class": "person", "confidence": round(random.uniform(0.6, 0.98),2), "bbox": [50, 30, 200, 400]})
    if random.random() < 0.15:
        results.append({"class": "animal", "confidence": round(random.uniform(0.5, 0.95),2), "bbox": [210, 60, 360, 420]})
    return results

# Real inference functions
def run_plant_model_inference(img: Image.Image) -> Dict[str, Any]:
    if plant_model is None:
        return simulated_plant_prediction()
    # preprocess, predict
    prep = preprocess_for_plant_model(img, target_size=(224,224))
    preds = plant_model.predict(prep)  # shape -> (1, num_classes)
    # handle different output shapes
    if preds.ndim == 2 and preds.shape[1] > 1:
        idx = int(preds[0].argmax())
        prob = float(preds[0][idx])
    else:
        # binary/single-output model: treat sigmoid as two-class softmax
        prob = float(preds[0][0])
        idx = 0 if prob >= 0.5 else 1
    label = PLANT_LABELS[idx].strip() if idx < len(PLANT_LABELS) else f"class_{idx}"
    return {"label": label, "confidence": round(prob, 3)}

def run_yolo_intrusion_detection(img: Image.Image) -> List[Dict[str, Any]]:
    if yolo_model is None:
        return simulated_intrusion_detection()
    # ultralytics YOLO supports PIL.Image directly
    results = yolo_model.predict(img, imgsz=640, conf=0.35)  # adjust conf/size as needed
    detections = []
    for r in results:
        # r.boxes contains boxes; r.boxes.cls => class ids; r.boxes.xyxy => boxes; r.boxes.conf => confidences
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        for b in boxes:
            cls_id = int(b.cls.cpu().numpy()) if hasattr(b, "cls") else None
            conf = float(b.conf.cpu().numpy()) if hasattr(b, "conf") else float(b[4])
            xyxy = b.xyxy.cpu().numpy().tolist()[0] if hasattr(b, "xyxy") else [0,0,0,0]
            # map class id to name using model.names
            class_name = yolo_model.names[cls_id] if (hasattr(yolo_model, "names") and cls_id in yolo_model.names) else str(cls_id)
            # Keep only human/animal-ish classes; you can decide which classes to treat as intrusion
            if class_name.lower() in ("person", "cat", "dog", "cow", "sheep", "horse", "goat", "pig"):
                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 3),
                    "bbox": [int(x) for x in xyxy]  # [x1,y1,x2,y2]
                })
    return detections


# ---------- API Endpoints ----------

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "ok", "time": datetime.utcnow().isoformat() + "Z"})


@app.route('/')
def index():
    return send_from_directory('.', 'index.html')


@app.route("/analyze", methods=["POST"])
def analyze_image():
    """
    Expects: multipart/form-data with key 'image' (file)
    Optional query params / headers could be used to specify which checks to run.
    Response:
    {
      "timestamp": "...",
      "plant": {"label": "...", "confidence": 0.95, "remedy": "..."},
      "intrusions": [ {class, confidence, bbox}, ... ],
      "thumbnail": "data:image/jpeg;base64,..."
    }
    """
    start_ts = time.time()
    if "image" not in request.files:
        return jsonify({"error": "No image provided (key 'image')."}), 400
    file = request.files["image"]
    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Failed to read image: {e}"}), 400

    # Run plant model
    try:
        plant_result = run_plant_model_inference(img)
    except Exception as e:
        app.logger.exception("Plant model inference failed.")
        plant_result = simulated_plant_prediction()
        plant_result["note"] = "simulated_due_to_error"

    # Add remedy suggestion (if available)
    label_key = plant_result.get("label", "").strip()
    remedy = REMEDY_MAP.get(label_key, "Follow general plant care: water, sunlight, trim affected parts.")
    plant_result["remedy"] = remedy

    # Run intrusion detection
    try:
        intrusions = run_yolo_intrusion_detection(img)
    except Exception as e:
        app.logger.exception("YOLO inference failed.")
        intrusions = simulated_intrusion_detection()

    # thumbnail
    thumb_b64 = image_to_base64_thumb(img)

    total_time = round(time.time() - start_ts, 3)
    response = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "processing_time_seconds": total_time,
        "plant": plant_result,
        "intrusions": intrusions,
        "thumbnail": thumb_b64
    }
    return jsonify(response)


# Run model loading on startup
try_load_models()

if __name__ == "__main__":
    print("Starting flask server...")
    app.run(debug=True, host="0.0.0.0", port=5000)