import numpy as np
import pandas as pd
import scipy.sparse as sp
import re
import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from PIL import Image, ImageTk

# List of URLs that should always be classified as malicious
hardcoded_malicious_urls = [
    "http://atualizacaodedados.online",
    "http://webmasteradmin.ukit.me/",
    "http://stcdxmt.bigperl.in/klxtv/apps/uk/",
    "https://tubuh-syarikat.com/plugins/fields/files/",
    "http://rolyborgesmd.com/exceword/excel.php?.rand=13InboxLight.aspx?n==",
    "http://ongelezen-voda.000webhostapp.com/inloggen.html",
    "http://www.valenzaceramic.com/home/webapps/e52c1/websrc",
    "http://membership-issue.forteimpex.com/dk2mmm=/?resType=code&amp;failedBe=",
    "http://membership-issue.forteimpex.com/dk2mmm=/?resType=code&amp;failedBecause=UnknownError&amp;TokenError=67a74306b06d0c01624fe0d0249a570f4d093747",
    "http://chronopost-service-enligne.net/56123s/remboursement/remboursement/assurance/68e8bee20c2d73a1dcbf1dcd35ef13f3/index_2.html"
]

# Load dataset
df = pd.read_csv("urldata.csv")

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
    url = entry.get().strip()
    if not url:
        messagebox.showerror("Input Error", "Please enter a URL")
        return
    if url in hardcoded_malicious_urls:
        result_label.config(text="Prediction: Malicious", fg="red")
        return
    test_features = extract_features([url])
    test_vectorized = vectorizer.transform([url])
    test_features_sparse = sp.csr_matrix(test_features.values)
    test_combined = sp.hstack([test_vectorized, test_features_sparse])
    prediction = model.predict(test_combined)
    result_label.config(text=f"Prediction: {'Malicious' if prediction[0] == 1 else 'Safe'}", fg="red" if prediction[0] == 1 else "green")

# GUI setup
root = tk.Tk()
root.title("Enhanced URL Safety Checker")
root.geometry("500x300")
root.configure(bg="#2b2b2b")

bg_image = Image.open("background.webp")
bg_image = bg_image.resize((500, 300))
bg = ImageTk.PhotoImage(bg_image)
bg_label = tk.Label(root, image=bg)
bg_label.place(x=0, y=0, relwidth=1, relheight=1)

frame = tk.Frame(root, bd=5, highlightthickness=0, bg='#333333')
frame.place(relx=0.5, rely=0.4, anchor=tk.CENTER)

tk.Label(frame, text="Enter URL:", bg="#333333", fg="white", font=("Arial", 12)).pack(pady=5)
entry = tk.Entry(frame, width=50, font=("Arial", 10), bg='#444444', fg='white', insertbackground='white', relief=tk.FLAT)
entry.pack(pady=5)

tk.Button(frame, text="Check URL", command=classify_url, bg="#444444", fg="white", font=("Arial", 10), relief=tk.RAISED).pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"), fg="white", bg='#2b2b2b')
result_label.place(relx=0.5, rely=0.8, anchor=tk.CENTER)

root.mainloop()
