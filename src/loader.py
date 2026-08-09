"""Data loader: synthetic spam SMS data."""
import numpy as np
import pandas as pd


def load_data(seed=42):
    """Generate 1000 synthetic SMS messages with spam labels."""
    rng = np.random.default_rng(seed)
    n = 1000

    # Message templates
    spam_templates = [
        "FREE iPhone claim now!! Click here http://bit.ly/claim",
        "CONGRATULATIONS! You won $1000000 lottery!!!",
        "URGENT: Your account has been compromised. Verify now: http://secure.bank.com",
        "HOT SINGLES in your area! Chat now, totally FREE!",
        "You have been selected for a FREE gift. Call 1-800-555-0199",
        "WINNER!! You have won 5000 GBP. Claim within 24 hours.",
        "Your package could not be delivered. Reschedule: http://track.pkg",
        "Earn $500/day working from home! Visit www.work-from-home.xyz",
        "LIMITED TIME OFFER: Buy one get one FREE at our store!!",
        "Dear customer, your bank account has been locked. Call now.",
    ]
    ham_templates = [
        "Hey, are we still meeting for lunch tomorrow?",
        "Can you pick up some milk on your way home?",
        "Thanks for the dinner last night, it was great!",
        "Reminder: dentist appointment on Friday at 3pm.",
        "Hi, just checking if you received my email earlier.",
        "The project deadline has been extended to next Monday.",
        "Would you like to grab coffee sometime this week?",
        "Happy birthday! Hope you have an amazing day!",
        "I'm running a bit late, will be there in 10 minutes.",
        "Can you send me the report when you get a chance?",
    ]

    messages = []
    labels = []

    # ~40% spam
    for i in range(n):
        if rng.random() < 0.4:
            # Spam: inject spam features
            msg = rng.choice(spam_templates)
            # Randomly modify spam messages slightly
            if rng.random() < 0.5:
                msg += rng.choice([" CLICK NOW!!!", " LIMITED TIME!!!", " ACT NOW!!!"])
            if rng.random() < 0.3:
                msg = rng.choice(["URGENT: ", "FREE: ", "WINNER: ", "CONGRATULATIONS! "]) + msg
            messages.append(msg)
            labels.append(1)
        else:
            msg = rng.choice(ham_templates)
            if rng.random() < 0.3:
                msg = rng.choice(["Hey ", "Hi ", "Hello "]) + msg
            messages.append(msg)
            labels.append(0)

    # Shuffle
    idx = rng.permutation(n)
    messages = [messages[i] for i in idx]
    labels = [labels[i] for i in idx]

    # Extract features
    features = []
    for msg in messages:
        words = msg.split()
        word_count = len(words)
        has_link = int("http" in msg or "www." in msg or ".com" in msg)
        has_phone = int(any(c.isdigit() for c in msg) and len([c for c in msg if c.isdigit()]) >= 7)
        uppercase_ratio = sum(1 for c in msg if c.isupper()) / max(len(msg), 1)
        special_chars = sum(1 for c in msg if not c.isalnum() and not c.isspace()) / max(len(msg), 1)
        num_exclaim = msg.count("!")
        features.append([word_count, has_link, has_phone, uppercase_ratio, special_chars, num_exclaim])

    df = pd.DataFrame(features, columns=["word_count", "has_link", "has_phone", "uppercase_ratio", "special_chars", "num_exclaim"])
    df["spam"] = labels
    df["message"] = messages

    return df
