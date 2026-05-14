import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Sample dataset
data = {
    "hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "score": [10, 20, 30, 40, 50, 60, 70, 80]
}

df = pd.DataFrame(data)

# Features and target
X = df[["hours"]]
y = df["score"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
joblib.dump(model, "student_model.pkl")

print("Model trained and saved!")