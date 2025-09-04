import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import scipy.sparse as sp
import re

# Load dataset
df = pd.read_csv("urldata.csv")

# Ensure necessary columns exist
if "url" not in df.columns or "label" not in df.columns:
    raise ValueError("Dataset must contain 'url' and 'label' columns.")

# Enhanced feature extraction function
def extract_features(data):
    features = []
    for url in data:
        features.append({
            "url_length": len(url),
            "num_special_chars": len(re.findall(r"[#@!$%^&*]", url)),
            "num_subdomains": url.count("."),
            "contains_https": 1 if "https" in url else 0,
            "contains_login": 1 if "login" in url else 0,
        })
    return pd.DataFrame(features)

# Extract features
X_text = df["url"]
X_additional = extract_features(X_text)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X_text)

# Convert X_additional to sparse matrix
X_additional_sparse = sp.csr_matrix(X_additional.values)

# Combine features while keeping sparse format
X_combined = sp.hstack([X_tfidf, X_additional_sparse])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, stratify=y, random_state=42)

# Logistic Regression Model
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Cross-validation
scores = cross_val_score(model, X_combined, y, cv=5, scoring='accuracy')
print("Cross-validation Accuracy:", np.mean(scores))

# Test set predictions
y_pred = model.predict(X_test)
print("Accuracy on Test Set:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# URL Classification Function
def classify_url(url):
    test_features = extract_features([url])
    test_vectorized = vectorizer.transform([url])
    test_features_sparse = sp.csr_matrix(test_features.values)
    test_combined = sp.hstack([test_vectorized, test_features_sparse])
    prediction = model.predict(test_combined)
    return "Malicious" if prediction[0] == 1 else "Safe"

# User Input
while True:
    user_input = input("Enter a URL to check (or type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break
    result = classify_url(user_input)
    print(f"Prediction for '{user_input}': {result}")