from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# Load the trained model
model = joblib.load("emotion_model.pkl")

# 🧠 In-memory user database (temporary, resets when server restarts)
users = {}

@app.route('/')
def home():
    return "NeuroNudge Emotion Detection Backend is Running!"

# -------------------------------
# 🔐 USER AUTHENTICATION ROUTES
# -------------------------------

@app.route("/signup", methods=["POST"])
def signup():
    data = request.json
    username = data.get("username")
    password = data.get("password")

    if username in users:
        return jsonify({"success": False, "message": "User already exists"})
    users[username] = password
    return jsonify({"success": True})

@app.route("/login", methods=["POST"])
def login():
    data = request.json
    username = data.get("username")
    password = data.get("password")

    if users.get(username) == password:
        return jsonify({"success": True})
    else:
        return jsonify({"success": False, "message": "Invalid credentials"})

# -------------------------------
# 😄 EMOTION PREDICTION ROUTE
# -------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    features = [[data["happy_score"], data["sad_score"], data["angry_score"], data["neutral_score"]]]
    emotion = model.predict(features)[0]

    # Wellness recommendations
    recommendations = {
        "happy": [
            "Keep spreading your positive energy 🌞",
            "Take a moment to share your joy with someone!",
            "Try a gratitude journal today 💛"
        ],
        "sad": [
            "Take a deep breath and listen to calm music 🎧",
            "Go for a short walk and feel the fresh air 🍃",
            "Talk to a friend — expressing helps 💬"
        ],
        "angry": [
            "Pause and count to ten before reacting 🧘‍♀️",
            "Try deep breathing or meditation 🕊️",
            "Channel your energy into exercise or journaling 🏃‍♂️"
        ],
        "stress": [
            "Practice mindfulness for 5 minutes 🕯️",
            "Drink some water and stretch your body 💧",
            "Take a short digital break 📵"
        ],
        "neutral": [
            "Try something creative today 🎨",
            "Keep observing your thoughts calmly ☁️",
            "Balance your routine with small joys 💫"
        ]
    }

    suggested = recommendations.get(emotion, ["Take a moment to relax 😊"])

    return jsonify({
        "emotion": emotion,
        "recommendations": suggested
    })


if __name__ == "__main__":
    app.run(debug=True)
