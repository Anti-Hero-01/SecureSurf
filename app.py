from flask import Flask, request, jsonify, render_template
import numpy as np
import pandas as pd
import re
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

# Initialize Flask app
app = Flask(__name__)

# Load dataset
df = pd.read_csv("urldata.csv")

# Ensure necessary columns exist
if "url" not in df.columns or "label" not in df.columns:
    raise ValueError("Dataset must contain 'url' and 'label' columns.")

# Feature extraction function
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

# Train model
X_text = df["url"]
X_additional = extract_features(X_text)

vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(X_text)
X_additional_sparse = sp.csr_matrix(X_additional.values)
X_combined = sp.hstack([X_tfidf, X_additional_sparse])
y = df["label"]

model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_combined, y)

# Save model & vectorizer
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    url = data.get("url", "")
    test_features = extract_features([url])
    test_vectorized = vectorizer.transform([url])
    test_features_sparse = sp.csr_matrix(test_features.values)
    test_combined = sp.hstack([test_vectorized, test_features_sparse])
    prediction = model.predict(test_combined)[0]
    result = "Malicious" if prediction == 1 else "Safe"
    return jsonify({"prediction": result})

if __name__ == '__main__':
    app.run(debug=True)
