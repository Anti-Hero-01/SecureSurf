import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import re

# Enhanced feature extraction function
def extract_features(data):
    features = []
    for url in data:
        features.append({
            "url_length": len(url),
            "num_special_chars": len(re.findall(r"[#@!$%^&*]", url)),
            "num_subdomains": url.count("."),
            "contains_https": 1 if "https" in url else 0,
            "contains_login": 1 if "login" in url.lower() else 0,
            "contains_bank": 1 if re.search(r"bank|secure|account", url.lower()) else 0,
            "contains_suspicious_ext": 1 if re.search(r".exe|.zip|.rar", url.lower()) else 0
        })
    return pd.DataFrame(features)

# Dataset of URLs
data = {
    "url": [
        "http://example.com",
        "https://trustedwebsite.com/login",
        "http://malicious.com/phishing",
        "http://untrusted-source.org/download",
        "https://safe-site.net",
        "http://fakebanking.net/login",
        "https://securebank.net/account",
        "http://randomsite.org/file.zip"
    ],
    "label": [0, 0, 1, 1, 0, 1, 1, 1]  # 0: Safe, 1: Malicious
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Extract features
X_text = df["url"]
X_additional = extract_features(X_text)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X_text)

# Combine features
X_combined = np.hstack([X_tfidf.toarray(), X_additional.values])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, stratify=y, random_state=42)

# Logistic Regression
model = LogisticRegression(class_weight='balanced')
model.fit(X_train, y_train)

# Cross-validation
scores = cross_val_score(model, X_combined, y, cv=3, scoring='accuracy')
print("Cross-validation Accuracy:", np.mean(scores))

# Test set predictions
y_pred = model.predict(X_test)
print("Accuracy on Test Set:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# User input for URL check
user_url = input("Enter a URL to check if it is safe or not: ")
user_features = extract_features([user_url])
user_vectorized = vectorizer.transform([user_url])
user_combined = np.hstack([user_vectorized.toarray(), user_features.values])
user_prediction = model.predict(user_combined)
print(f"Prediction for '{user_url}':", "Malicious" if user_prediction[0] == 1 else "Safe")
