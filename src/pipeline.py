"""Training pipeline for spam SMS detection."""
import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.loader import load_data
from src.models import create_naive_bayes, create_logistic_regression, create_vectorizer


def get_feature_cols():
    return ["word_count", "has_link", "has_phone", "uppercase_ratio", "special_chars", "num_exclaim"]


def train():
    df = load_data(seed=42)

    # TF-IDF on messages
    vectorizer = create_vectorizer()
    X_text = vectorizer.fit_transform(df["message"]).toarray()
    y = df["spam"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42
    )

    # For numeric features (Logistic Regression)
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    X_num = scaler.fit_transform(df[get_feature_cols()].values)
    X_train_num, X_test_num, y_train_n, y_test_n = train_test_split(
        X_num, y, test_size=0.2, random_state=42
    )

    # Naive Bayes — TF-IDF
    nb = create_naive_bayes()
    nb.fit(X_train, y_train)
    nb_pred = nb.predict(X_test)

    # Logistic Regression — numeric features
    lr = create_logistic_regression()
    lr.fit(X_train_num, y_train_n)
    lr_pred = lr.predict(X_test_num)

    # Metrics
    print("=== Naive Bayes (TF-IDF) ===")
    print(f"  Accuracy:  {accuracy_score(y_test, nb_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, nb_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, nb_pred):.4f}")
    print(f"  F1:        {f1_score(y_test, nb_pred):.4f}")

    print("=== Logistic Regression (numeric) ===")
    print(f"  Accuracy:  {accuracy_score(y_test, lr_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, lr_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, lr_pred):.4f}")
    print(f"  F1:        {f1_score(y_test, lr_pred):.4f}")

    # Save
    out = "models"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/naive_bayes_model.pkl", "wb") as f:
        pickle.dump({"model": nb, "vectorizer": vectorizer}, f)
    with open(f"{out}/logistic_regression_model.pkl", "wb") as f:
        pickle.dump({"model": lr, "scaler": scaler, "feature_cols": get_feature_cols()}, f)
    with open(f"{out}/tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\nModels saved to {out}/")
    return nb, lr, vectorizer, scaler


if __name__ == "__main__":
    train()
