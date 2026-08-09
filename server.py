#!/usr/bin/env python3
"""Flask API server for spam SMS detection on port 6031."""
import pickle
import os
from flask import Flask, request, jsonify
from src.loader import load_data
from src.models import create_naive_bayes, create_logistic_regression, create_vectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

MODEL_PATH = "models"
nb_data, lr_data = None, None


def load_models():
    global nb_data, lr_data
    with open(f"{MODEL_PATH}/naive_bayes_model.pkl", "rb") as f:
        nb_data = pickle.load(f)
    with open(f"{MODEL_PATH}/logistic_regression_model.pkl", "rb") as f:
        lr_data = pickle.load(f)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    msg = data.get("message", "")
    model_name = data.get("model", "naive_bayes")

    # Extract numeric features
    words = msg.split()
    word_count = len(words)
    has_link = int("http" in msg or "www." in msg or ".com" in msg)
    has_phone = int(any(c.isdigit() for c in msg) and len([c for c in msg if c.isdigit()]) >= 7)
    uppercase_ratio = sum(1 for c in msg if c.isupper()) / max(len(msg), 1)
    special_chars = sum(1 for c in msg if not c.isalnum() and not c.isspace()) / max(len(msg), 1)
    num_exclaim = msg.count("!")

    if model_name == "naive_bayes":
        vec = nb_data["vectorizer"]
        X = vec.transform([msg]).toarray()
        model = nb_data["model"]
        proba = model.predict_proba(X)[0]
        pred = model.predict(X)[0]
        prob = float(max(proba))
    else:
        # logistic regression uses numeric features
        scaler = lr_data["scaler"]
        features = [[word_count, has_link, has_phone, uppercase_ratio, special_chars, num_exclaim]]
        X = scaler.transform(features)
        model = lr_data["model"]
        proba = model.predict_proba(X)[0]
        pred = model.predict(X)[0]
        prob = float(max(proba))

    return jsonify({
        "prediction": "spam" if pred == 1 else "ham",
        "probability": round(prob, 4),
        "model": model_name,
    })


@app.route("/evaluate", methods=["POST"])
def evaluate():
    df = load_data(seed=42)
    vec = nb_data["vectorizer"]
    X = vec.transform(df["message"]).toarray()
    y = df["spam"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    model = nb_data["model"]
    model.fit(X_tr, y_tr)
    yp = model.predict(X_te)

    return jsonify({
        "model": "naive_bayes",
        "accuracy": round(accuracy_score(y_te, yp), 4),
        "precision": round(precision_score(y_te, yp), 4),
        "recall": round(recall_score(y_te, yp), 4),
        "f1": round(f1_score(y_te, yp), 4),
    })


if __name__ == "__main__":
    load_models()
    print("Starting Spam SMS Detection API on port 6031...")
    app.run(host="0.0.0.0", port=6031, debug=False)
