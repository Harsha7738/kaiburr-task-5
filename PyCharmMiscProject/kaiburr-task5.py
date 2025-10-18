# kaiburr_task5.py
# Full dataset + automatic library installation + optimized random forest training

import sys
import subprocess

# ---- STEP 1: Install necessary libraries ----
required_libs = [
    "pandas", "numpy", "scikit-learn", "nltk"
]

for lib in required_libs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", lib])

# ---- STEP 2: Import libraries ----
import pandas as pd
import numpy as np
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import time

# ---- STEP 3: Download NLTK data ----
nltk.download('stopwords')
from nltk.corpus import stopwords

# ---- STEP 4: Load dataset ----
print("Loading dataset...")
data = pd.read_csv("/Users/harsha_ramisetti/Downloads/complaints.csv")

# Ensure required columns exist
if 'Consumer complaint narrative' not in data.columns or 'Product' not in data.columns:
    raise ValueError("Dataset must contain 'Consumer complaint narrative' and 'Product' columns")

# Drop missing values
data = data.dropna(subset=['Consumer complaint narrative', 'Product'])

# ---- STEP 5: Preprocess text ----
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    return " ".join([word.lower() for word in str(text).split() if word.lower() not in stop_words])

data['clean_text'] = data['Consumer complaint narrative'].apply(preprocess_text)

# ---- STEP 6: Encode labels ----
data['label'] = data['Product'].astype('category').cat.codes
label_mapping = dict(zip(data['Product'].unique(), data['label'].unique()))
print("\nLabel mapping:", label_mapping)

# ---- STEP 7: Vectorize text ----
print("\nVectorizing text using TF-IDF...")
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(data['clean_text'])
y = data['label']

# ---- STEP 8: Sampling (limit dataset size for faster training) ----
sample_size = min(100000, X.shape[0])  # ✅ Fixed sparse matrix issue
X_sample = X[:sample_size]
y_sample = y[:sample_size]

# ---- STEP 9: Split dataset ----
X_train, X_test, y_train, y_test = train_test_split(X_sample, y_sample, test_size=0.2, random_state=42)

# ---- STEP 10: Train Random Forest ----
print("\nTraining Random Forest Classifier... (This may take a few minutes)")
start = time.time()

rf = RandomForestClassifier(
    n_estimators=50,       # Reduced trees for speed
    max_depth=10,          # Limit depth for faster performance
    n_jobs=-1,             # Use all cores
    random_state=42
)
rf.fit(X_train, y_train)

end = time.time()
print(f"\nTraining completed in {(end - start):.2f} seconds")

# ---- STEP 11: Evaluate model ----
y_pred = rf.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
