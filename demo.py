#!/usr/bin/env python3
"""Demo: run spam SMS detection predictions (no server needed)."""
import pickle
import os

def main():
    # Train first if models missing
    if not os.path.exists("models/naive_bayes_model.pkl"):
        print("Models not found, running train.py first...")
        from src.pipeline import train
        train()

    with open("models/naive_bayes_model.pkl", "rb") as f:
        nb_data = pickle.load(f)
    with open("models/logistic_regression_model.pkl", "rb") as f:
        lr_data = pickle.load(f)

    vec = nb_data["vectorizer"]
    nb_model = nb_data["model"]
    scaler = lr_data["scaler"]

    test_messages = [
        "FREE iPhone claim now!! Click here http://bit.ly/claim NOW!!!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been compromised. Verify NOW!",
        "Thanks for the dinner last night, it was great!",
        "CONGRATULATIONS! You won $1000000 lottery!!! Call 1-800-555-0199",
    ]

    print("\n=== Spam SMS Detection Demo ===\n")
    for msg in test_messages:
        # NB prediction
        X = vec.transform([msg]).toarray()
        nb_pred = int(nb_model.predict(X)[0])
        nb_prob = float(max(nb_model.predict_proba(X)[0]))

        # LR prediction (numeric features)
        words = msg.split()
        word_count = len(words)
        has_link = int("http" in msg or "www." in msg or ".com" in msg)
        has_phone = int(any(c.isdigit() for c in msg) and len([c for c in msg if c.isdigit()]) >= 7)
        uppercase_ratio = sum(1 for c in msg if c.isupper()) / max(len(msg), 1)
        special_chars = sum(1 for c in msg if not c.isalnum() and not c.isspace()) / max(len(msg), 1)
        num_exclaim = msg.count("!")
        features = [[word_count, has_link, has_phone, uppercase_ratio, special_chars, num_exclaim]]
        X_num = scaler.transform(features)
        lr_pred = int(lr_data["model"].predict(X_num)[0])
        lr_prob = float(max(lr_data["model"].predict_proba(X_num)[0]))

        print(f"  Message: {msg[:60]}...")
        print(f"    Naive Bayes → {'SPAM' if nb_pred else 'HAM'} ({nb_prob:.2f})")
        print(f"    Log. Reg.   → {'SPAM' if lr_pred else 'HAM'} ({lr_prob:.2f})")
        print()


if __name__ == "__main__":
    main()
