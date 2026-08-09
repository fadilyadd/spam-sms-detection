"""Models for spam SMS detection."""
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer


def create_naive_bayes():
    return MultinomialNB()


def create_logistic_regression():
    return LogisticRegression(max_iter=1000, random_state=42)


def create_vectorizer():
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
