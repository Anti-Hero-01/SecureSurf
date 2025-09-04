import numpy as np
import pandas as pd
import scipy.sparse as sp
import re
import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("urldata.csv")

# Feature extraction function
def extract_features(data):
    features = []
    for url in data:
        features.append({
            "url_length": len(url),
            "num_special_chars": len(re.findall(r"[#@!$%^&*]", url)),
            "num_subdomains": url.count(". "),
            "contains_https": 1 if "https" in url else 0,
            "contains_login": 1 if "login" in url else 0,
        })
    return pd.DataFrame(features)

# Preprocessing
X_text = df["url"]
X_additional = extract_features(X_text)
vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X_text)
X_additional_sparse = sp.csr_matrix(X_additional.values)
X_combined = sp.hstack([X_tfidf, X_additional_sparse])
y = df["label"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(X_combined, y, test_size=0.2, stratify=y, random_state=42)
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# Function to classify URL
def classify_url():
    url = entry.get()
    if not url:
        messagebox.showerror("Input Error", "Please enter a URL")
        return
    
    test_features = extract_features([url])
    test_vectorized = vectorizer.transform([url])
    test_features_sparse = sp.csr_matrix(test_features.values)
    test_combined = sp.hstack([test_vectorized, test_features_sparse])
    prediction = model.predict(test_combined)
    
    result_label.config(text=f"Prediction: {'Malicious' if prediction[0] == 1 else 'Safe'}")

# GUI setup
root = tk.Tk()
root.title("URL Safety Checker")
root.geometry("400x200")

tk.Label(root, text="Enter URL:").pack(pady=5)
entry = tk.Entry(root, width=50)
entry.pack(pady=5)

tk.Button(root, text="Check URL", command=classify_url).pack(pady=10)
result_label = tk.Label(root, text="", font=("Arial", 12, "bold"))
result_label.pack(pady=10)

root.mainloop()
