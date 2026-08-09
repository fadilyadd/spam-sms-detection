# Spam SMS Detection

Binary classification: detect spam vs legitimate SMS using Naive Bayes + Logistic Regression with TF-IDF features.

## Quick Start

```bash
pip install -r requirements.txt
python train.py      # Train models and save to models/
python server.py     # Start API server on port 6031
python demo.py       # Run demo predictions
```

## API

```
POST /predict
Body: {"message": "FREE iPhone claim now!! Click here http://bit.ly/..."}
Response: {"prediction": "spam", "probability": 0.92, "model": "naive_bayes"}
```

```
GET /health
Response: {"status": "ok"}
```

## Models

- `models/naive_bayes_model.pkl` — Naive Bayes with TF-IDF
- `models/logistic_regression_model.pkl` — Logistic Regression with TF-IDF
- `models/tfidf_vectorizer.pkl` — TF-IDF vectorizer

## Metrics

- Accuracy, Precision, Recall, F1 Score
