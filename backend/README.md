EmoTracker 🎭  
Real-Time Facial Emotion Detection Web Application

EmoTracker is a production-ready web application that detects **human emotions from facial images** using a **deep learning CNN model**.  
The system exposes a REST API built with Flask that accepts a base64 image and returns the **dominant emotion with confidence scores**.

---

## 🔥 Features

- Real-time facial emotion detection
- Deep Learning CNN model (TensorFlow / Keras)
- Face detection using FER (MTCNN) with OpenCV Haarcascade fallback
- REST API using Flask
- Email & Google OAuth authentication
- MongoDB integration
- Cloud deployable (Render / Railway / EC2)

---

## 🧠 Emotions Detected

The model predicts **8 emotions**:

| Index | Emotion |
|------:|---------|
| 0 | Angry |
| 1 | Contempt |
| 2 | Disgust |
| 3 | Fear |
| 4 | Happy |
| 5 | Neutral |
| 6 | Sad |
| 7 | Surprise |

---

## 🏗️ System Architecture

Frontend (HTML / JS)
↓ (Base64 Image)
Flask API
↓
Face Detection (FER / Haarcascade)
↓
CNN Emotion Model (new_model1.keras)
↓
Softmax Probabilities
↓
JSON Response


---

## 🧠 Model Details

- Framework: TensorFlow / Keras
- Model file: `new_model1.keras`
- Input shape: 224 × 224 × 3 (RGB)
- Output: Softmax probabilities for 8 emotions
- Mode: Inference only (training code excluded from production)

### Image Preprocessing
1. Face crop
2. Resize to 224×224
3. Convert BGR → RGB
4. Normalize to range [0, 1]

---

## 🧍 Face Detection Strategy

1. **Primary:** FER library using MTCNN
2. **Fallback:** OpenCV Haarcascade (`haarcascade_frontalface_default.xml`)
3. **Last fallback:** Entire image (if no face detected)

This ensures stability in real-world images.

---

## 📁 Project Structure (Production)

EmoTracker/
│
├── backend/
│ ├── app.py
│ ├── new_model1.keras
│ ├── haarcascade_frontalface_default.xml
│ ├── labels.txt
│ ├── requirements.txt
│
├── frontend/
│ ├── index.html
│ ├── home.html
│ ├── login.html
│ ├── register.html
│
├── README.md
└── .gitignore


---

## 📦 Required Python Imports (app.py)

```python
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
Import Purpose
tensorflow → CNN inference

cv2 → Image processing & face detection

FER → MTCNN-based face detection

flask → REST API

pymongo → MongoDB database

google-auth → Google OAuth login

🚀 API Endpoint
POST /api/analyze-face
Request
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ..."
}
Response
{
  "dominant_emotion": "happy",
  "confidence": 91.82,
  "emotions": {
    "angry": 0.52,
    "contempt": 0.12,
    "disgust": 0.34,
    "fear": 0.66,
    "happy": 91.82,
    "neutral": 4.21,
    "sad": 1.18,
    "surprise": 1.15
  }
}
🛠️ Installation (Local)
git clone https://github.com/yourusername/emotracker.git
cd emotracker/backend
pip install -r requirements.txt
python app.py
Server runs at:

http://127.0.0.1:5000
📦 requirements.txt
flask==3.0.0
flask-cors==4.0.0
tensorflow==2.15.0
opencv-python-headless==4.9.0.80
numpy==1.26.4
fer==22.5.1
mtcnn==0.1.1
pymongo==4.6.1
dnspython==2.4.2
google-auth==2.27.0
werkzeug==3.0.1
☁️ Deployment (Render)
Build Command
pip install -r requirements.txt
Start Command
python backend/app.py
Environment Variables
MONGO_URI=<MongoDB Atlas connection string>
PORT=<auto assigned>
🧹 Removed Components (Intentional)
XGBoost model (feature mismatch issues)

Training scripts in production

Redundant CNN models

Local virtual environments

Only inference-related files are deployed.

