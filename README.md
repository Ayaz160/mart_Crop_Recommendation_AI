# Smart Crop Recommendation AI

## Description
AI-based crop recommendation system using Machine Learning and Flask.  
Predicts the top 5 crops based on soil nutrients and environmental parameters.

## Features
- Predict crops using soil nutrients: Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH
- Deployed ML model with Flask
- Clean web interface for input & output
- Probability-based crop recommendation

## Tech Stack
- Python
- Flask
- Scikit-learn
- Pandas & NumPy
- Firebase (optional)

## How to Run
1. Install required libraries:  pip install -r requirements.txt

2. Run Flask app: python app.py

3. Open browser and go to: [http://127.0.0.1:5000](http://127.0.0.1:5000)  

4. Enter soil parameters → view top 5 crop predictions

## Model Details
- Models trained: Logistic Regression, Decision Tree, Random Forest  
- Selected best: Random Forest Classifier  
- Performance metrics: Accuracy, Confusion Matrix, Feature Importance (see notebook)

## Folder Structure  
Smart_Crop_Recommendation_AI/
│
├── app.py
├── predict_and_upload.py
├── models/ # Trained ML models (.pkl / .joblib)
├── templates/ # HTML files
├── static/ # CSS/JS/images
├── data/ # Dataset CSV (optional)
├── notebooks/ # Jupyter notebooks
├── video_demo/ # Demo video
├── requirements.txt
└── README.md


## Demo Video
https://youtu.be/Rto7CurmC0k?si=-lwQtiRimhVnX5S1

## Author
Ayaz Ahmed — AI/ML Developer