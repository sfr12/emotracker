import os
import re
import base64
import hashlib
import secrets

import numpy as np
import tensorflow as tf
import cv2
from fer.fer import FER
from flask import Flask, jsonify, request
from flask_cors import CORS
from pymongo import MongoClient
from werkzeug.security import generate_password_hash, check_password_hash
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

# ============================================================
# FLASK SETUP
# ============================================================
app = Flask(__name__)
CORS(app)

# ============================================================
# DATABASE
# ============================================================
try:
    client = MongoClient("mongodb://127.0.0.1:27017/")
    db = client["emotracker"]
    print("✅ MongoDB connected")
except Exception as e:
    print("❌ MongoDB error:", e)
    db = None

# ============================================================
# LOAD CNN MODEL
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "new_model1.keras")

try:
    cnn_model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ CNN model loaded")
except Exception as e:
    print("❌ CNN model load failed:", e)
    cnn_model = None

# ============================================================
# FER (FALLBACK)
# ============================================================
try:
    fer_detector = FER(mtcnn=True)
    print("✅ FER ready")
except:
    fer_detector = None
    print("⚠️ FER not available")

# ============================================================
# CONSTANTS
# ============================================================
EMOTION_LABELS = [
    "angry", "contempt", "disgust", "fear",
    "happy", "neutral", "sad", "surprise"
]

IMG_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = 0.55

# ============================================================
# IMAGE HELPERS
# ============================================================
def decode_base64_image(image_b64):
    image_b64 = re.sub(r"^data:image/.+;base64,", "", image_b64)
    img_bytes = base64.b64decode(image_b64)
    np_img = np.frombuffer(img_bytes, np.uint8)
    return cv2.imdecode(np_img, cv2.IMREAD_COLOR)

def detect_face(img):
    if fer_detector:
        try:
            faces = fer_detector.detect_emotions(img)
            if faces:
                x, y, w, h = faces[0]["box"]
                return img[y:y+h, x:x+w]
        except:
            pass

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        return img[y:y+h, x:x+w]

    return img

def preprocess_face(img):
    img = cv2.resize(img, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)

# ============================================================
# EMOTION API
# ============================================================
@app.route("/api/analyze-face", methods=["POST"])
def analyze_face():
    if cnn_model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data = request.get_json()
    img_b64 = data.get("image")

    if not img_b64:
        return jsonify({"error": "No image provided"}), 400

    img = decode_base64_image(img_b64)
    face = detect_face(img)
    model_input = preprocess_face(face)

    # CNN prediction
    probs = cnn_model.predict(model_input, verbose=0)[0]
    probs = probs / np.sum(probs)

    top_idx = int(np.argmax(probs))
    dominant_emotion = EMOTION_LABELS[top_idx]
    confidence = float(probs[top_idx])

    # FER fallback if confidence is low
    if fer_detector and confidence < CONFIDENCE_THRESHOLD:
        try:
            res = fer_detector.detect_emotions(face)
            if res:
                emo = max(res[0]["emotions"], key=res[0]["emotions"].get)
                dominant_emotion = emo
                confidence = res[0]["emotions"][emo]
        except:
            pass

    return jsonify({
        "dominant_emotion": dominant_emotion,
        "confidence": round(confidence * 100, 2),
        "emotions": {
            label: round(float(prob) * 100, 2)
            for label, prob in zip(EMOTION_LABELS, probs)
        }
    })

# ============================================================
# AUTH HELPERS
# ============================================================
GOOGLE_CLIENT_ID = "549572094418-9nn50a7p3qlktv5euua7jifonn130go7.apps.googleusercontent.com"

def generate_token(email):
    return hashlib.sha256(
        f"{email}{secrets.token_hex(16)}".encode()
    ).hexdigest()

# ============================================================
# REGISTER
# ============================================================
@app.route("/api/register", methods=["POST"])
def register():
    d = request.json
    if not all(k in d for k in ["fullName", "email", "password"]):
        return jsonify({"error": "Missing fields"}), 400

    if db.users.find_one({"email": d["email"]}):
        return jsonify({"error": "User exists"}), 400

    token = generate_token(d["email"])
    db.users.insert_one({
        "fullName": d["fullName"],
        "email": d["email"],
        "password": generate_password_hash(d["password"]),
        "token": token
    })

    return jsonify({"message": "OK", "token": token})

# ============================================================
# LOGIN
# ============================================================
@app.route("/api/login", methods=["POST"])
def login():
    d = request.json
    user = db.users.find_one({"email": d["email"]})
    if not user:
        return jsonify({"error": "User not found"}), 400

    if not check_password_hash(user["password"], d["password"]):
        return jsonify({"error": "Wrong password"}), 400

    token = generate_token(d["email"])
    db.users.update_one({"email": d["email"]}, {"$set": {"token": token}})

    return jsonify({"message": "OK", "token": token})

# ============================================================
# GOOGLE AUTH
# ============================================================
@app.route("/api/google-auth", methods=["POST"])
def google_auth():
    try:
        tok = request.json.get("token")
        info = id_token.verify_oauth2_token(
            tok, google_requests.Request(), GOOGLE_CLIENT_ID
        )

        email = info["email"]
        name = info.get("name", "User")
        token = generate_token(email)

        db.users.update_one(
            {"email": email},
            {"$set": {"fullName": name, "token": token}},
            upsert=True
        )

        return jsonify({"message": "OK", "token": token})
    except Exception as e:
        print("Google auth error:", e)
        return jsonify({"error": "Google login failed"}), 500

# ============================================================
# START SERVER
# ============================================================
if __name__ == "__main__":
    print("🚀 Server running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=True)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

