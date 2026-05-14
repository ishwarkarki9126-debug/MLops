from flask import Flask, request, jsonify
import joblib

# Load trained model
model = joblib.load("student_model.pkl")

app = Flask(__name__)

@app.route("/")
def home():
    return "ML API is running!"

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    hours = data["hours"]

    prediction = model.predict([[hours]])

    return jsonify({
        "predicted_score": round(prediction[0], 2)
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)