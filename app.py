from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model and encoder
model = joblib.load("model/model.pkl")
encoder = joblib.load("model/encoder.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    age = float(request.form['age'])
    education = request.form['education']
    experience = float(request.form['experience'])

    # Encode education level
    education_encoded = encoder.transform([education])[0]

    # Prepare input for prediction
    features = np.array([[age, education_encoded, experience]])
    prediction = model.predict(features)[0]

    return render_template("result.html", salary=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)
