#                                               .\venv\Scripts\activate
# .\venv\Scripts\activate
from flask import Flask, render_template, request
import joblib
import numpy as np
import firebase_admin
from firebase_admin import credentials, db

app = Flask(__name__)

# -----------------------------
# Firebase Initialization
# -----------------------------
cred = credentials.Certificate("firebase/firebase_credentials.json")
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://fyptwo-47601-default-rtdb.firebaseio.com/'
})

# -----------------------------
# Reverse Model Loading
# -----------------------------
reverse_model_path = "models/reverse_crop_model.joblib"
model_data = joblib.load(reverse_model_path)
reverse_model = model_data["model"]
label_encoder = model_data["label_encoder"]

# -----------------------------
# Routes
# -----------------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/sensor-data")
def sensor_data():
    # Fetch real-time sensor values from Firebase
    sensor_ref = db.reference("/SoilData")
    sensor_data = sensor_ref.get()

    if sensor_data:
        # Rename Firebase keys to match template
        renamed_data = {
            "N": sensor_data.get("Nitrogen", 0),
            "P": sensor_data.get("Phosphorus", 0),
            "K": sensor_data.get("Potassium", 0),
            "Temperature": sensor_data.get("Temperature", 0),
            "Humidity": sensor_data.get("Humidity", 0),
            "pH": sensor_data.get("PH", 0)
        }
    else:
        renamed_data = None

    return render_template("sensor_data.html", data=renamed_data)

@app.route("/crop-prediction")
def crop_prediction():
    predictions_ref = db.reference("/Predictions")
    prediction_data = predictions_ref.get()

    if prediction_data:
        predictions = [
            (item.get("crop", "Unknown"), item.get("probability", 0))
            for item in prediction_data
        ]
    else:
        predictions = []

    return render_template("crop_prediction.html", predictions=predictions)


@app.route("/feature-prediction", methods=["GET", "POST"])
def feature_prediction():
    result = None
    if request.method == "POST":
        crop_name = request.form["crop_name"]
        try:
            crop_encoded = label_encoder.transform([crop_name])[0]
            input_array = np.array([[crop_encoded]])
            predicted_features = reverse_model.predict(input_array)[0]
            result = {
                "N": round(predicted_features[0], 2),
                "P": round(predicted_features[1], 2),
                "K": round(predicted_features[2], 2),
                "Temperature": round(predicted_features[3], 2),
                "Humidity": round(predicted_features[4], 2),
                "pH": round(predicted_features[5], 2)
            }
        except Exception as e:
            result = {"error": str(e)}

    return render_template("feature_prediction.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
