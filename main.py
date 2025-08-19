# main.py
import os, time, math, csv, sqlite3, hashlib
import cv2
import mediapipe as mp
import scipy.io.wavfile as wav

# ===== Encryption (optional via Fernet) =====
FERNET = None
try:
    from cryptography.fernet import Fernet
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "records")
    os.makedirs(DATA_DIR, exist_ok=True)
    KEY_FILE = os.path.join(DATA_DIR, "secret.key")
    if not os.path.exists(KEY_FILE):
        with open(KEY_FILE, "wb") as f:
            f.write(Fernet.generate_key())
    with open(KEY_FILE, "rb") as f:
        FERNET = Fernet(f.read())
except Exception:
    FERNET = None  # gracefully degrade if cryptography not available

def encrypt_text(text: str) -> str:
    if not text:
        return ""
    if FERNET is None:
        return text
    try:
        return FERNET.encrypt(text.encode("utf-8")).decode("utf-8")
    except Exception:
        return text

def decrypt_text(text: str) -> str:
    if not text:
        return ""
    if FERNET is None:
        return text
    try:
        return FERNET.decrypt(text.encode("utf-8")).decode("utf-8")
    except Exception:
        return text

# ================== Paths & Files ==================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "records")
os.makedirs(DATA_DIR, exist_ok=True)

CSV_FILE = os.path.join(DATA_DIR, "sessions.csv")
DB_FILE  = os.path.join(DATA_DIR, "neuro.db")

# ================== CSV Init ==================
def init_csv():
    """Ensure sessions.csv exists with the expected header."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(CSV_FILE):
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "session_id", "user_id", "blink_count", "avg_ear",
                "voice_duration", "voice_energy", "voice_pitch",
                "analysis", "risk_level", "voice_file"
            ])

# ================== Auth / Users (SQLite) ==================
def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

def init_db():
    """Create DB and tables; add 'role' column if needed."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'patient',
            created_at INTEGER NOT NULL
        );
        """)
        c.execute("PRAGMA table_info(users);")
        cols = [row[1] for row in c.fetchall()]
        if "role" not in cols:
            c.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'patient';")
        conn.commit()

def register_user(username: str, password: str, role: str = "patient") -> bool:
    if not username or not password:
        return False
    init_db()
    try:
        with sqlite3.connect(DB_FILE) as conn:
            c = conn.cursor()
            c.execute(
                "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, ?, ?)",
                (username, _hash_password(password), role, int(time.time()))
            )
            conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def authenticate_user(username: str, password: str):
    """Return (id, username, role) on success or None on failure."""
    init_db()
    with sqlite3.connect(DB_FILE) as conn:
        c = conn.cursor()
        c.execute("SELECT id, username, password_hash, role FROM users WHERE username = ?", (username,))
        row = c.fetchone()
    if row and row[2] == _hash_password(password):
        return (row[0], row[1], row[3])
    return None



# ================== Voice ==================
# voice_features.py

import librosa
import parselmouth   # Praat via Python
from parselmouth.praat import call

def extract_voice_features(filename: str):
    """
    Extracts advanced voice features for NeuroID analysis.
    Returns a dict with duration, energy, pitch, mfccs, jitter, shimmer, etc.
    """
    features = {}

    # --- Load audio ---
    y, sr = librosa.load(filename, sr=16000)  # resample for consistency
    if len(y) == 0:
        return {"error": "Empty audio"}

    # Normalize
    y = y / np.max(np.abs(y))

    # --- Duration ---
    features["duration"] = len(y) / sr

    # --- Energy (RMS) ---
    features["energy"] = float(np.mean(librosa.feature.rms(y=y)))

    # --- Pitch (Fundamental frequency F0) ---
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[magnitudes > np.median(magnitudes)]
    features["pitch_mean"] = float(np.mean(pitch_values)) if pitch_values.size > 0 else 0.0
    features["pitch_std"] = float(np.std(pitch_values)) if pitch_values.size > 0 else 0.0

    # --- MFCCs ---
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    features["mfcc_mean"] = [float(np.mean(m)) for m in mfccs]
    features["mfcc_std"] = [float(np.std(m)) for m in mfccs]

    # --- Jitter/Shimmer via Praat ---
    snd = parselmouth.Sound(filename)

    point_process = call(snd, "To PointProcess (periodic, cc)", 75, 500)

    jitter_local = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer_local = call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)

    features["jitter_local"] = float(jitter_local)
    features["shimmer_local"] = float(shimmer_local)

    return features


# Quick test
if __name__ == "__main__":
    test_file = "test_recording.wav"
    feats = extract_voice_features(test_file)
    for k, v in feats.items():
        print(k, ":", v)


# ================== Blink (Streamlit-safe) ==================
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def _calculate_ear(landmarks, eye_points, w, h):
    p = lambda i: (int(landmarks[i].x * w), int(landmarks[i].y * h))
    vertical1 = math.dist(p(eye_points[1]), p(eye_points[5]))
    vertical2 = math.dist(p(eye_points[2]), p(eye_points[4]))
    horizontal = math.dist(p(eye_points[0]), p(eye_points[3]))
    if horizontal == 0:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)

def get_blink_features(duration=5):
    """
    Capture from default webcam and estimate blinks & avg EAR.
    Returns (blink_count, avg_ear).
    """
    print("🎥 Opening camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # On Windows
    if not cap.isOpened():
        print("❌ Camera not available.")
        return 0, 0.0

    blink_count = 0
    ear_list = []
    start_time = time.time()
    blink_start = None
    closed = False

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("⚠️ Failed to read frame")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                h, w, _ = frame.shape
                for lm in results.multi_face_landmarks:
                    left_ear = _calculate_ear(lm.landmark, LEFT_EYE, w, h)
                    right_ear = _calculate_ear(lm.landmark, RIGHT_EYE, w, h)
                    ear = (left_ear + right_ear) / 2.0
                    ear_list.append(ear)

                    # ---- Adaptive Threshold ----
                    avg_open_ear = np.mean(ear_list[-15:]) if len(ear_list) > 15 else ear
                    blink_threshold = avg_open_ear * 0.75  # 25% lower than open eye

                    if ear < blink_threshold and not closed:
                        closed = True
                        blink_start = time.time()

                    elif ear >= blink_threshold and closed:
                        blink_duration = time.time() - blink_start
                        if 0.05 < blink_duration < 0.4:  # typical blink range
                            blink_count += 1
                            print(f"👁 Blink detected! Total: {blink_count}")
                        closed = False

            if time.time() - start_time > duration:
                break

    cap.release()
    cv2.destroyAllWindows()
    avg_ear = float(sum(ear_list) / len(ear_list)) if ear_list else 0.0
    print(f"✅ Done. Blinks: {blink_count}, Avg EAR: {avg_ear:.3f}")
    return blink_count, avg_ear

# ================== Health Analysis ==================
def health_analysis(blink_count, avg_ear, v_energy, v_pitch, v_dur,
                    v_pitch_std=None, jitter=None, shimmer=None, mfccs=None):
    status = []
    tips = []
    risk = "🟢 Green"

    # ----------- Fatigue / Drowsiness -----------
    if blink_count > 25 or avg_ear < 0.17:   # was >20 / 0.18
        status.append("⚠ Possible Fatigue / Drowsiness")
        tips.append("💤 Take a short break and rest your eyes (20-20-20 rule).")
        risk = "🟡 Yellow"
    if blink_count > 35:   # was 30
        status.append("⚠ Severe Fatigue → Rest Needed")
        tips.append("😴 Please get adequate sleep tonight and limit screen time.")
        risk = "🔴 Red"

    # ----------- Eye Strain -----------
    if avg_ear < 0.15:
        status.append("⚠ Eye Strain / Sleepiness")
        tips.append("👓 Reduce screen brightness or use anti-glare/blue-light filters.")
        risk = "🟡 Yellow"

    # ----------- Parkinson’s Disease -----------
    if blink_count < 4:   # was <5
        status.append("⚠ Very Low Blinking → Possible Parkinson’s (screening signal)")
        tips.append("🧠 Consult a neurologist if symptom persists.")
        risk = "🔴 Red"

    # ----------- Alzheimer’s / Dementia -----------
    if blink_count < 3 or blink_count > 35:   # was >25
        status.append("⚠ Irregular Blinking → Possible Cognitive Decline (screening signal)")
        tips.append("📝 Practice memory & focus exercises; consider a professional checkup.")
        risk = "🔴 Red"

    # ----------- Depression / Anxiety -----------
    if v_energy < 0.01:
        status.append("⚠ Low Energy Voice → Possible Depression/Anxiety")
        tips.append("💬 Talk to a friend or counselor; add short daily walks.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- Stress / PTSD -----------
    if v_pitch > 320:   # was 300
        status.append("⚠ High Pitch → Possible Stress / PTSD")
        tips.append("🧘 Try 4-4-6 breathing exercises for 5 cycles.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- Aphasia / Speech Disorders -----------
    if v_dur < 3:
        status.append("⚠ Very Short Speech → Possible Speech Disorder (Aphasia)")
        tips.append("🎤 Practice slow, clear reading aloud for 5 minutes daily.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- Respiratory Issues (COPD, etc.) -----------
    if v_energy < 0.005:
        status.append("⚠ Very Weak Voice → Possible Respiratory Problem (COPD, Asthma)")
        tips.append("🏥 Seek medical advice if breathing feels difficult.")
        risk = "🔴 Red"

    # ----------- ALS (Motor Neuron Disease) -----------
    if v_dur > 5 and v_energy < 0.008:
        status.append("⚠ Weak + Prolonged Voice → Possible ALS Screening Signal")
        tips.append("🧠 Early detection is key, consult a neurologist if persistent.")
        risk = "🔴 Red"

    # ----------- Traumatic Brain Injury (TBI) -----------
    if blink_count > 40 and v_pitch < 100:   # was >35
        status.append("⚠ Abnormal Blink + Flat Voice → Possible TBI Screening Signal")
        tips.append("🛑 If recent trauma, seek immediate medical attention.")
        risk = "🔴 Red"

    # ----------- Migraine -----------
    if blink_count > 30 and avg_ear < 0.16:   # was >25 & 0.17
        status.append("⚠ Possible Migraine (excessive blinking + eye strain)")
        tips.append("💡 Reduce screen brightness, hydrate, and rest in a dark room.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- Combined Neuro Risk -----------
    if (blink_count < 4 and v_energy < 0.01):   # was <5
        status.append("⚠ Neurological Decline Risk (Blink + Voice combined)")
        tips.append("🧠 Schedule a neurological checkup if this repeats.")
        risk = "🔴 Red"

    # ================== NEW ADVANCED FEATURES ==================

    # ----------- Flat Pitch (Depression marker) -----------
    if v_pitch_std is not None and v_pitch_std < 5:
        status.append("⚠ Very Flat Pitch → Possible Depression/Fatigue")
        tips.append("🎶 Try speaking/reading aloud daily to exercise vocal range.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- High Jitter/Shimmer (Neuro + Voice Disorders) -----------
    if jitter is not None and jitter > 0.02:
        status.append("⚠ High Voice Jitter → Possible Parkinson’s/ALS Screening Signal")
        tips.append("🧠 If persistent, consult a neurologist for early screening.")
        risk = "🔴 Red"

    if shimmer is not None and shimmer > 0.05:
        status.append("⚠ High Voice Shimmer → Possible Voice Strain/Disorder")
        tips.append("🎤 Rest your voice, hydrate, and consult ENT if persistent.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- MFCC Abnormality (early warning only) -----------
    if mfccs is not None and np.std(mfccs) < 1.0:
        status.append("⚠ Monotone Speech Pattern (MFCCs flat) → Possible Cognitive/Mood Issue")
        tips.append("🎶 Engage in conversations, singing, or reading to increase variability.")
        if risk != "🔴 Red":
            risk = "🟡 Yellow"

    # ----------- Healthy State -----------
    if not status:
        status.append("✅ Healthy / No Issues Detected")
        tips.append("🌟 Keep up good sleep, hydration, and short breaks.")
        risk = "🟢 Green"

    return status, risk, tips



# ================== Save / Delete Sessions ==================
import pandas as pd
import os

import os, pandas as pd, numpy as np

def save_session(user_id, timestamp, blink_count, avg_ear,
                 v_dur, v_energy, v_pitch,
                 analysis, risk, audio_file_path,
                 anonymize=False,
                 v_pitch_std=None, jitter=None, shimmer=None, mfccs=None):
    """
    Save session details into sessions.csv
    Includes legacy fields + new advanced features.
    """

    os.makedirs("records", exist_ok=True)
    csv_path = "records/sessions.csv"

    # --- Flatten MFCCs (store first 5 coeffs only for compactness) ---
    mfcc_str = None
    if mfccs is not None:
        if isinstance(mfccs, (list, tuple, np.ndarray)):
            mfcc_str = ",".join([f"{x:.4f}" for x in mfccs[:5]])
        else:
            mfcc_str = str(mfccs)

    # --- Build row ---
    row = {
        "session_id": timestamp,          # keep old name for compatibility
        "user_id": user_id,
        "blink_count": blink_count,
        "avg_ear": avg_ear,
        "voice_duration": v_dur,          # renamed for consistency
        "voice_energy": v_energy,
        "voice_pitch": v_pitch,
        "v_pitch_std": v_pitch_std,
        "jitter": jitter,
        "shimmer": shimmer,
        "mfccs": mfcc_str,
        "analysis": " | ".join(analysis) if not anonymize else "",
        "risk_level": risk,               # keep old "risk_level" name
        "voice_file": "" if anonymize else audio_file_path
    }

    # --- Append safely ---
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path, encoding="utf-8", on_bad_lines="skip")
        except Exception:
            df = pd.DataFrame()
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    # Save cleanly with quoting so commas in analysis don’t break rows
    df.to_csv(csv_path, index=False, encoding="utf-8")

def delete_user_records(user_id: int):
    """Utility for per-user data deletion."""
    if not os.path.exists(CSV_FILE):
        return
    import pandas as pd
    df = pd.read_csv(CSV_FILE, encoding="utf-8", on_bad_lines="skip")
    if "user_id" not in df.columns:
        return
    df = df[df["user_id"] != user_id]
    df.to_csv(CSV_FILE, index=False)

# ================== Initialize on import ==================
init_csv()
init_db()

if __name__ == "__main__":
    # Minimal CLI sanity test (no Streamlit)
    session_id = int(time.time())
    bcount, avg = get_blink_features(duration=3)
    vdur, veng, vpitch = 3.0, 0.02, 180.0
    analysis, risk, tips = health_analysis(bcount, avg, veng, vpitch, vdur)
    save_session(0, session_id, bcount, avg, vdur, veng, vpitch, analysis, risk, "", anonymize=False)
    print("Saved test row to:", CSV_FILE)
