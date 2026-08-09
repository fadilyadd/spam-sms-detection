# Spam SMS Detection — Specification

## Project Overview
Binary classification project to detect spam SMS messages. Uses synthetic training data generated with numpy (seed=42) and TF-IDF vectorization.

## Data
- **Samples**: 1000 synthetic SMS messages
- **Features** (from text): word_count, has_link, has_phone, uppercase_ratio, special_chars, num_exclaim
- **Target**: spam (0 = ham, 1 = spam)
- **Text**: Generated "message" text, vectorized via TF-IDF

## Models
1. **Naive Bayes** (MultinomialNB) — baseline, fast
2. **Logistic Regression** — higher accuracy

## Metrics
- Accuracy
- Precision
- Recall
- F1 Score

## Output
- `models/naive_bayes_model.pkl`
- `models/logistic_regression_model.pkl`
- `models/tfidf_vectorizer.pkl`

## API (port 6031)
- `GET /health` → `{"status": "ok"}`
- `POST /predict` → `{"prediction": "spam|ham", "probability": float, "model": str}`
- `POST /evaluate` → full metrics

## Demo
`python demo.py` — runs 5 test predictions
