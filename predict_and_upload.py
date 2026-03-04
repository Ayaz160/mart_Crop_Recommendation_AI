import joblib
import numpy as np
import time
import firebase_admin
from firebase_admin import credentials, db

# ----------------------------
# Firebase Initialization
# ----------------------------
cred = credentials.Certificate("firebase/firebase_credentials.json")
firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://fyptwo-47601-default-rtdb.firebaseio.com/'
})

# ----------------------------
# Load Trained Model
# ----------------------------
model = joblib.load("models/crop_recommendation_best_model (1).pkl")

print("📡 Starting continuous crop prediction (every 10 seconds)... (Ctrl + C to stop)\n")

try:
    while True:
        # ----------------------------
        # Fetch Real-time Sensor Data
        # ----------------------------
        sensor_ref = db.reference("/SoilData")
        sensor_data = sensor_ref.get()

        if not sensor_data:
            print("⚠️ No sensor data found in Firebase.")
            time.sleep(10)
            continue

        try:
            N = float(sensor_data['Nitrogen'])
            P = float(sensor_data['Phosphorus'])
            K = float(sensor_data['Potassium'])
            temperature = float(sensor_data['Temperature'])
            humidity = float(sensor_data['Humidity'])
            ph = float(sensor_data['PH'])
        except KeyError as e:
            print(f"⚠️ Missing key in sensor data: {e}")
            time.sleep(10)
            continue

        input_data = np.array([[N, P, K, temperature, humidity, ph]])

        # ----------------------------
        # Make Prediction
        # ----------------------------
        try:
            probabilities = model.predict_proba(input_data)[0]
            top_5_indices = np.argsort(probabilities)[-5:][::-1]
            top_5_predictions = [
                {
                    "crop": str(model.classes_[i]),
                    "probability": round(probabilities[i] * 100, 2)
                }
                for i in top_5_indices
            ]
            print("✅ Top 5 Predictions:")
            for item in top_5_predictions:
                print(f"{item['crop']}: {item['probability']}%")

            # ----------------------------
            # Upload Predictions to Firebase
            # ----------------------------
            predictions_ref = db.reference("/Predictions")
            predictions_ref.set(top_5_predictions)
            print("📤 Uploaded predictions to Firebase.\n")

        except Exception as e:
            print("❌ Error during prediction:", e)

        time.sleep(5)

except KeyboardInterrupt:
    print("\n🛑 Stopped continuous prediction.")
