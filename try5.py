import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import re
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk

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

# Model Evaluation
cross_val_scores = cross_val_score(model, X_combined, y, cv=3, scoring='accuracy')
accuracy = np.mean(cross_val_scores)
y_pred = model.predict(X_test)
report = classification_report(y_test, y_pred, target_names=["Safe", "Malicious"], zero_division=0)

# GUI setup
root = tk.Tk()
root.title("SecureSurf - AI Powered Safe Browsing Extension")
root.geometry("500x450")
root.configure(bg="#2b2b2b")

bg_image = Image.open("background.webp")
bg_image = bg_image.resize((500, 450))
bg = ImageTk.PhotoImage(bg_image)
bg_label = tk.Label(root, image=bg)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

frame = tk.Frame(root, bg="#333333", bd=5)
frame.place(relx=0.5, rely=0.35, anchor=tk.CENTER)

# URL Input and Classification
tk.Label(frame, text="Enter URL :-", bg="#333333", fg="white", font=("Arial", 12)).pack(pady=5)
entry = tk.Entry(frame, width=50, font=("Arial", 10))
entry.pack(pady=5)

def classify_url():
    user_url = entry.get()
    user_features = extract_features([user_url])
    user_vectorized = vectorizer.transform([user_url])
    user_combined = np.hstack([user_vectorized.toarray(), user_features.values])
    prediction = model.predict(user_combined)
    result = "Malicious" if prediction[0] == 1 else "Safe"
    result_label.config(text=f"Result: {result}", fg="red" if result == "Malicious" else "green")

tk.Button(frame, text="Check URL", command=classify_url, bg="#444444", fg="white", font=("Arial", 10), relief=tk.RAISED).pack(pady=10)

# Display Results
result_label = tk.Label(root, text="", font=("Arial", 14, "bold"), fg="white", bg="#2b2b2b")
result_label.place(relx=0.5, rely=0.75, anchor=tk.CENTER)

accuracy_label = tk.Label(root, text=f"Model Accuracy: {accuracy:.2f}", font=("Arial", 12, "bold"), fg="cyan", bg="#2b2b2b")
accuracy_label.place(relx=0.5, rely=0.85, anchor=tk.CENTER)

report_label = tk.Label(root, text=f"\nClassification Report:\n{report}", font=("Arial", 10), fg="light gray", bg="#2b2b2b", justify=tk.LEFT)
report_label.place(relx=0.5, rely=0.95, anchor=tk.CENTER)

root.mainloop()
