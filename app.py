import numpy as np
from flask import Flask, request, render_template
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import GaussianNB

app = Flask(__name__)

# Load dataset
iris = load_iris()
X = iris.data
Y = iris.target

# Train test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=1
)

# Train model
model = GaussianNB()
model.fit(X_train, Y_train)

# Predictions
Y_train_pred = model.predict(X_train)
Y_test_pred = model.predict(X_test)

# Accuracy
train_accuracy = accuracy_score(Y_train, Y_train_pred)
test_accuracy = accuracy_score(Y_test, Y_test_pred)

# Confusion Matrix
cm = confusion_matrix(Y_test, Y_test_pred)


@app.route("/")
def home():
    return render_template(
        "index.html",
        dataset_size=len(X),
        train_accuracy=round(train_accuracy, 3),
        test_accuracy=round(test_accuracy, 3),
        confusion_matrix=cm
    )


@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["sepal_length"]),
        float(request.form["sepal_width"]),
        float(request.form["petal_length"]),
        float(request.form["petal_width"])
    ]

    final_features = np.array(features).reshape(1, -1)
    prediction = model.predict(final_features)

    return render_template(
        "index.html",
        dataset_size=len(X),
        train_accuracy=round(train_accuracy, 3),
        test_accuracy=round(test_accuracy, 3),
        confusion_matrix=cm,
        prediction_text=f"Predicted Class: {prediction[0]}"
    )


if __name__ == "__main__":
    app.run(debug=True)