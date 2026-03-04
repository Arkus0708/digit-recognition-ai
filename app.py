from flask import Flask, render_template, request
import numpy as np
import cv2

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Load dataset
digits = load_digits()
X = digits.data
y = digits.target

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = SVC()
model.fit(X_train, y_train)

print("Model trained successfully")


@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None

    if request.method == "POST":

        file = request.files["image"]

        img = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8),
            cv2.IMREAD_GRAYSCALE
        )

        img = cv2.resize(img, (8,8))

        img = img / 16.0

        img = img.flatten().reshape(1,-1)

        img = scaler.transform(img)

        prediction = model.predict(img)[0]

    return render_template("index.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)