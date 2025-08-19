import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
import joblib
import os
from collections import Counter

# ----------------- Load CSV -----------------
csv_path = "records/sessions.csv"
if not os.path.exists(csv_path):
    raise FileNotFoundError(f"❌ CSV file not found at {csv_path}")

# Use python engine for safety (analysis column may have commas)
df = pd.read_csv(csv_path, encoding="utf-8", engine="python", on_bad_lines="skip")

# ----------------- Feature Handling -----------------
# Ensure consistent columns
expected_cols = [
    "session_id", "user_id", "blink_count", "avg_ear",
    "voice_duration", "voice_energy", "voice_pitch",
    "v_pitch_std", "jitter", "shimmer", "mfccs",
    "analysis", "risk_level", "voice_file"
]
for col in expected_cols:
    if col not in df.columns:
        df[col] = np.nan

# --- Parse MFCCs into numeric features ---
def parse_mfcc(mfcc_str):
    if pd.isna(mfcc_str) or str(mfcc_str).strip() == "":
        return [0, 0, 0, 0, 0]
    try:
        return [float(x) for x in str(mfcc_str).split(",")[:5]]
    except Exception:
        return [0, 0, 0, 0, 0]

mfcc_features = df["mfccs"].apply(parse_mfcc)
mfcc_array = np.vstack(mfcc_features.values)

# --- Base + advanced features ---
feature_cols = [
    "blink_count", "avg_ear",
    "voice_duration", "voice_energy", "voice_pitch",
    "v_pitch_std", "jitter", "shimmer"
]

X_base = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values

# Final feature matrix = base + mfccs
X = np.hstack([X_base, mfcc_array])

# ----------------- Target Labels -----------------
# Clean emojis/text → plain labels
df["risk_level"] = df["risk_level"].astype(str)
df["risk_level"] = (
    df["risk_level"]
    .str.replace("🟢 ", "")
    .str.replace("🟡 ", "")
    .str.replace("🔴 ", "")
)

# Encode to integers: Green=0, Yellow=1, Red=2
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["risk_level"])

print("✅ Classes:", list(label_encoder.classes_))

# ----------------- ML Pipeline -----------------
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
])

# ----------------- Train-test split with safe stratify -----------------
counts = Counter(y)
print("📊 Class counts:", counts)

if min(counts.values()) < 2:
    print("⚠ Not enough samples per class for stratify → disabling stratify.")
    stratify_opt = None
else:
    stratify_opt = y

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=stratify_opt
)

pipeline.fit(X_train, y_train)

# ----------------- Evaluation -----------------
acc = pipeline.score(X_test, y_test)
cv_scores = cross_val_score(pipeline, X, y, cv=5)

print("✅ Test Accuracy:", round(acc * 100, 2), "%")
print("✅ Cross-Validation Accuracy:", round(np.mean(cv_scores) * 100, 2), "%")

# ----------------- Save Model + Encoder -----------------
model_path = "records/health_classifier.pkl"
encoder_path = "records/label_encoder.pkl"
joblib.dump(pipeline, model_path)
joblib.dump(label_encoder, encoder_path)

print(f"✅ Model saved as {model_path}")
print(f"✅ Label encoder saved as {encoder_path}")
