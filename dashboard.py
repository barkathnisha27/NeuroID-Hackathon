# dashboard.py
import os, time, base64
import pandas as pd
import streamlit as st
from st_audiorec import st_audiorec
import plotly.express as px

# TTS deps
try:
    import pyttsx3
except Exception:
    pyttsx3 = None
try:
    from gtts import gTTS
except Exception:
    gTTS = None

# ---- Import backend (main.py functions) ----
from main import (
    get_blink_features, extract_voice_features, health_analysis,
    save_session, init_csv, CSV_FILE,
    authenticate_user, register_user,
    decrypt_text  # for displaying analysis/voice path nicely
)

# ---------------- Init storage ----------------
os.makedirs("records", exist_ok=True)
init_csv()

# ---------------- Page & Theme ----------------
st.set_page_config(page_title="NeuroID", page_icon="🧠", layout="wide")

if "video_bg" not in st.session_state:
    try:
        with open("hackvi.mp4", "rb") as vf:
            video_bytes = base64.b64encode(vf.read()).decode()
        st.session_state["video_bg"] = f"""
        <style>
        .video-background {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            object-fit: cover;
            z-index: -1;
            opacity: 0.35;
        }}
        </style>
        <video autoplay loop muted playsinline class="video-background">
            <source src="data:video/mp4;base64,{video_bytes}" type="video/mp4">
        </video>
        """
    except Exception as e:
        st.session_state["video_bg"] = f"<p style='color:red;'>⚠️ Background video error: {e}</p>"

# Inject the background video only once
st.markdown(st.session_state["video_bg"], unsafe_allow_html=True)

# ---------------- Custom Theme & Fonts ----------------
st.markdown("""
<style>
/* ====== GLOBAL RESET: keep video background ====== */
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"],
section.main, div.block-container, .main, .block-container {
    background: transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
    border: none !important;
    font-family: 'Inter', system-ui, sans-serif;
}

/* ====== HEADINGS (gradient) ====== */
h1, h2, h3, h4 {
    font-weight: 700;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #22c55e, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
/* ====== HEADING ("NeuroID Login") ====== */
h1, h2, h3, h4 {
    font-weight: 800;
    letter-spacing: -0.5px;
    font-size: 2.2rem;
    background: linear-gradient(90deg, #0ea5e9, #22c55e); /* blue → green gradient */
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-shadow: 0px 2px 6px rgba(0,0,0,0.4); /* subtle professional glow */
}

/* ====== LOGIN BUTTON ====== */
.stButton button {
    background: linear-gradient(90deg, #0ea5e9, #22c55e); /* blue → green */
    color: white !important;
    border-radius: 12px;
    font-size: 18px;
    font-weight: 700;
    padding: 12px 28px;
    border: none;
    transition: all 0.3s ease-in-out;
    box-shadow: 0 0 12px rgba(14,165,233,0.4); /* soft blue glow */
}
.stButton button:hover {
    background: linear-gradient(90deg, #22c55e, #0ea5e9); /* swap on hover */
    transform: translateY(-2px);
    box-shadow: 0 0 20px rgba(34,197,94,0.5); /* green glow hover */
}

/* ====== LOGIN/SIGNUP TABS ====== */
.stTabs [role="tab"] {
    font-weight: 700 !important;
    color: #1e293b !important;  /* dark gray text */
}
.stTabs [role="tab"][aria-selected="true"] {
    color: #0ea5e9 !important; /* blue for active tab */
    border-bottom: 3px solid #22c55e !important; /* green underline */
}



/* ====== FORM TEXT (dark + bold) ====== */
label, legend, .stTabs [role="tab"], .stSelectbox label {
    color: #1e293b !important;   /* dark slate */
    font-weight: 700 !important;
    font-size: 15px !important;
}

/* ====== INPUT FIELDS ====== */
.stTextInput > div > div > input,
.stPassword > div > div > input,
.stTextArea > div > textarea {
    background: rgba(255, 255, 255, 0.95) !important;  /* light background */
    border: 1px solid rgba(0,0,0,0.15) !important;
    border-radius: 10px !important;
    color: #111827 !important;   /* dark text */
    font-weight: 600 !important;
    font-size: 16px !important;
    padding: 10px 14px !important;
}

/* Placeholder text */
.stTextInput > div > div > input::placeholder,
.stPassword > div > div > input::placeholder,
.stTextArea > div > textarea::placeholder {
    color: #374151 !important;   /* dark gray */
    font-weight: 500 !important;
}

/* ====== SELECTBOX (Dropdowns) ====== */
.stSelectbox > div > div {
    background: rgba(255, 255, 255, 0.95) !important; /* light box */
    border: 1px solid rgba(0,0,0,0.15) !important;
    border-radius: 10px !important;
    color: #111827 !important;   /* dark text */
    font-weight: 600 !important;
}
.stSelectbox [role="listbox"] {
    background: rgba(255, 255, 255, 0.98) !important; /* light dropdown */
    color: #111827 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(0,0,0,0.15) !important;
}
.stSelectbox [role="option"] {
    background: transparent !important;
    color: #111827 !important;
    font-weight: 600 !important;
}
.stSelectbox [role="option"]:hover {
    background: rgba(34,197,94,0.15) !important; /* green hover */
    color: #065f46 !important; /* dark green */
}

/* ====== BUTTONS ====== */
.stButton button {
    background: linear-gradient(90deg, #22c55e, #06b6d4);
    color: white !important;
    border-radius: 12px;
    font-size: 18px;
    font-weight: 600;
    padding: 12px 24px;
    border: none;
    transition: 0.3s;
}
.stButton button:hover {
    background: linear-gradient(90deg, #06b6d4, #22c55e);
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(34, 197, 94, 0.4);
}

/* ====== SIDEBAR (kept semi-dark glass) ====== */
[data-testid="stSidebar"] {
    background: rgba(15,23,42,0.7) !important;
    backdrop-filter: blur(12px);
    color: #1e293b !important;
}
[data-testid="stSidebar"] h1, 
[data-testid="stSidebar"] h2, 
[data-testid="stSidebar"] h3 {
    color: #22c55e !important;
    font-weight: 700;
}
[data-testid="stSidebar"] p, 
[data-testid="stSidebar"] label, 
[data-testid="stSidebar"] div {
    color: #1e293b !important; /* dark text */
    font-size: 16px !important;
    font-weight: 600;
}
div[role="radiogroup"] > label {
    color: #1e293b !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 6px 12px;
    border-radius: 8px;
    transition: all 0.2s ease-in-out;
}
div[role="radiogroup"] > label:hover {
    background: rgba(34,197,94,0.2);
    color: #065f46 !important;
}
div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) {
    background: rgba(34,197,94,0.3);
    color: #065f46 !important;
    font-weight: 700 !important;
}

/* ====== FOOTER ====== */
.footer { 
    color:#1e293b; 
    font-size:12px; 
    text-align:center; 
    margin-top:24px; 
    font-weight: 600;
}
/* ====== ABOUT PAGE TEXT (Forcing Dark Professional Style) ====== */

/* General text */
.about-section p, 
.about-section span, 
.about-section div {
    color: #000000 !important;   /* Pure black */
    font-size: 18px !important;
    font-weight: 700 !important; /* Bold */
    line-height: 1.6 !important;
    text-shadow: 0px 1px 3px rgba(255,255,255,0.6); /* glow for visibility */
}

/* Headings or emphasized words */
.about-section strong, 
.about-section b {
    color: #000000 !important;   /* Pure black */
    font-weight: 800 !important; /* Extra bold */
    text-shadow: 0px 1px 4px rgba(255,255,255,0.5);
}

/* Bullet points */
.about-section li {
    color: #000000 !important;   /* Solid black */
    font-size: 18px !important;
    font-weight: 700 !important;
    margin-bottom: 6px;
    text-shadow: 0px 1px 3px rgba(255,255,255,0.6);
}

</style>
""", unsafe_allow_html=True)

      
# ---------------- Authentication Layer ----------------
if "user_id" not in st.session_state: st.session_state["user_id"] = None
if "username" not in st.session_state: st.session_state["username"] = None
if "role" not in st.session_state: st.session_state["role"] = "patient"

if st.session_state["user_id"] is None:
    st.title("🔐 NeuroID Login")

    tab1, tab2 = st.tabs(["Login", "Sign Up"])

    with tab1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            user = authenticate_user(username, password)
            if user:
                st.session_state["user_id"] = user[0]
                st.session_state["username"] = user[1]
                st.session_state["role"] = user[2]
                st.success(f"Welcome back, {username}!")
                st.rerun()
            else:
                st.error("❌ Invalid username or password")

    with tab2:
        new_username = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")
        role = st.selectbox("Role", ["patient", "doctor"])
        if st.button("Sign Up"):
            success = register_user(new_username, new_password, role)
            if success:
                st.success("✅ Account created! Please log in.")
            else:
                st.error("❌ Username already exists")

    st.stop()

# ---------------- Sidebar ----------------
if "page" not in st.session_state:
    st.session_state["page"] = "🏠 Home"

pages = ["🏠 Home", "🔐 Live Scan", "📊 Records", "📈 Insights", "🤖 AI Health Chat", "ℹ️ About"]
if st.session_state["role"] == "doctor":
    pages.insert(2, "👨‍⚕️ Doctor Dashboard")

st.sidebar.title(f"🧭 Welcome, {st.session_state['username']} ({st.session_state['role']})")
page = st.sidebar.radio("Go to", pages, index=pages.index(st.session_state["page"]))

if st.sidebar.button("🚪 Logout"):
    st.session_state["user_id"] = None
    st.session_state["username"] = None
    st.session_state["role"] = "patient"
    st.session_state["page"] = "🏠 Home"
    st.rerun()

st.sidebar.markdown('<div class="footer">NeuroID • Hackathon build</div>', unsafe_allow_html=True)

# ---------------- Helpers ----------------
def read_records():
    if not os.path.exists(CSV_FILE):
        return pd.DataFrame()
    try:
        df = pd.read_csv(CSV_FILE, on_bad_lines="skip", encoding="utf-8")
        expected_cols = [
            "session_id", "user_id", "blink_count", "avg_ear",
            "voice_duration", "voice_energy", "voice_pitch",
            "analysis", "risk_level", "voice_file"
        ]
        for col in expected_cols:
            if col not in df.columns:
                df[col] = None
        # decrypt text fields for display
        df["analysis"] = df["analysis"].apply(lambda x: decrypt_text(str(x)) if pd.notna(x) else "")
        df["voice_file"] = df["voice_file"].apply(lambda x: decrypt_text(str(x)) if pd.notna(x) else "")
        return df
    except Exception as e:
        st.error(f"⚠️ Error reading records: {e}")
        return pd.DataFrame()

def reset_my_records():
    if not os.path.exists(CSV_FILE):
        return
    df = pd.read_csv(CSV_FILE, on_bad_lines="skip", encoding="utf-8")
    if "user_id" in df.columns:
        df = df[df["user_id"] != st.session_state["user_id"]]
        df.to_csv(CSV_FILE, index=False)

# ---------- Helpers: TTS ----------
def tts_reply(text: str) -> str:
    """
    Generate a spoken reply and return the file path.
    Prefers offline pyttsx3 (WAV). Falls back to gTTS (MP3).
    """
    os.makedirs("records", exist_ok=True)
    ts = int(time.time())
    wav_path = f"records/tts_{ts}.wav"
    mp3_path = f"records/tts_{ts}.mp3"

    # Try pyttsx3 (offline)
    if pyttsx3 is not None:
        try:
            engine = pyttsx3.init()
            rate = engine.getProperty("rate")
            engine.setProperty("rate", int(rate * 0.9))
            engine.save_to_file(text, wav_path)
            engine.runAndWait()
            if os.path.exists(wav_path) and os.path.getsize(wav_path) > 0:
                return wav_path
        except Exception:
            pass

    # Fallback: gTTS (needs internet)
    if gTTS is not None:
        try:
            tts = gTTS(text=text)
            tts.save(mp3_path)
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
                return mp3_path
        except Exception:
            pass

    return ""

# ---------- Helpers: STT (optional Vosk) ----------
def stt_transcribe_wav(wav_path: str) -> str:
    """
    If VOSK is installed + model path set, do offline transcription.
    Otherwise return empty string.
    """
    try:
        import json
        from vosk import Model, KaldiRecognizer
        import wave

        model_path = os.getenv("VOSK_MODEL_PATH", "")
        if not model_path or not os.path.isdir(model_path):
            return ""

        wf = wave.open(wav_path, "rb")
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() not in [8000, 16000, 32000, 44100, 48000]:
            # try to convert to mono/16k using ffmpeg if available
            tmp_path = wav_path.replace(".wav", "_16k.wav")
            os.system(f'ffmpeg -y -i "{wav_path}" -ac 1 -ar 16000 "{tmp_path}" >nul 2>&1')
            if os.path.exists(tmp_path):
                wf = wave.open(tmp_path, "rb")
            else:
                return ""

        model = Model(model_path)
        rec = KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)

        result_text = ""
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                r = rec.Result()
                try:
                    result_text += json.loads(r).get("text", "") + " "
                except Exception:
                    pass
        # final bits
        try:
            r = rec.FinalResult()
            result_text += json.loads(r).get("text", "")
        except Exception:
            pass
        return result_text.strip()
    except Exception:
        return ""
# ---------- Helpers: ML Model Loader ----------
def get_or_train_model():
    """
    Loads the ML model if available.
    If not, trains one from sessions.csv automatically.
    """
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    import numpy as np

    model_path = "records/health_classifier.pkl"
    csv_path = CSV_FILE

    # If already exists → load it
    if os.path.exists(model_path):
        return joblib.load(model_path)

    # Otherwise, try training from sessions.csv
    if not os.path.exists(csv_path):
        return None

    try:
        df = pd.read_csv(csv_path, on_bad_lines="skip")
        if df.empty:
            return None

        # Features (must match Live Scan vector)
        feature_cols = [
            "blink_count", "avg_ear", "v_dur", "v_energy",
            "v_pitch", "v_pitch_std", "jitter", "shimmer"
        ]
        # Ensure all exist
        for c in feature_cols:
            if c not in df.columns:
                df[c] = 0.0

        # Add MFCCs (stored as string → parse)
        mfcc_features = []
        for idx, row in df.iterrows():
            try:
                vals = [float(x) for x in str(row.get("mfccs","")).split(",") if x.strip()]
                mfcc_features.append(vals[:5] + [0]*(5-len(vals)))
            except:
                mfcc_features.append([0,0,0,0,0])
        mfcc_features = np.array(mfcc_features)

        X = df[feature_cols].fillna(0).values
        X = np.hstack([X, mfcc_features])

        # Risk as binary target
        y = df["risk"].apply(lambda r: 1 if "Red" in str(r) else 0).values

        if len(set(y)) < 2:
            return None  # not enough labels

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
        clf.fit(X_train, y_train)

        joblib.dump(clf, model_path)
        return clf
    except Exception as e:
        print("⚠️ Auto-train failed:", e)
        return None

# ---------------- Pages ----------------
# ====== HOME ======
if page == "🏠 Home":
    st.markdown(f"""
    <div style="text-align:center; padding:36px 0 12px;">
      <h1 style="font-size:50px; color:#22c55e; text-shadow:0 0 20px rgba(34,197,94,0.6); margin:0;">
        🧠 NeuroID
      </h1>
      <h3 style="color:#94a3b8; margin:6px 0 6px;">
        One glance, one blink, one voice — your mind and identity revealed.
      </h3>
      <p style="color:#000000; max-width:800px; margin: 0 auto;">
        Secure blink biometrics + voice-driven mental & neuro screening. Privacy-first, runs locally, no wearables.
      </p>
    </div>
    """, unsafe_allow_html=True)

# ====== LIVE SCAN ======
# ====== LIVE SCAN ======
elif page == "🔐 Live Scan":
    st.markdown("<h2 style='color:#e2e8f0;'>🔐 Live Scan</h2>", unsafe_allow_html=True)

    # privacy toggle
    anonymize = st.checkbox("🔒 Do not store analysis text or audio path (privacy mode)", value=False)

    # --- Blink Scan ---
    if st.button("▶️ Start Blink Scan"):
        with st.spinner("📸 Please look into the camera. Capturing for 5 seconds..."):
            try:
                bcount, avg_ear = get_blink_features(duration=5)
            except Exception:
                st.error("❌ Camera unavailable. Using demo data instead.")
                bcount, avg_ear = 12, 0.25  # fallback values

        st.session_state.blink_count = bcount
        st.session_state.avg_ear = avg_ear
        st.success(f"Blink Count: {bcount} | Avg EAR: {avg_ear:.2f}")

    # --- Voice Recording ---
    wav_bytes = st_audiorec()
    if wav_bytes is not None:
        timestamp = int(time.time())
        audio_file_path = f"records/voice_{timestamp}.wav"
        with open(audio_file_path, "wb") as f:
            f.write(wav_bytes)
        st.audio(audio_file_path)

        try:
            # --- Extract advanced features ---
            features = extract_voice_features(audio_file_path)
        except Exception:
            st.error("❌ Voice analysis failed. Using demo sample.")
            features = {
                "duration": 3.2,
                "energy": 0.015,
                "pitch_mean": 180,
                "pitch_std": 12,
                "jitter_local": 0.01,
                "shimmer_local": 0.04,
                "mfcc_mean": [1.1, 0.8, -0.3, 0.5, 0.9],
            }

        # --- Use blink values from earlier step ---
        blink_count = st.session_state.get("blink_count", 0)
        avg_ear = st.session_state.get("avg_ear", 0.0)

        # --- Rule-based Health Analysis ---
        analysis, risk, tips = health_analysis(
            blink_count, avg_ear,
            features.get("energy", 0.0),         # v_energy
            features.get("pitch_mean", 0.0),    # v_pitch
            features.get("duration", 0.0),      # v_dur
            v_pitch_std=features.get("pitch_std"),
            jitter=features.get("jitter_local"),
            shimmer=features.get("shimmer_local"),
            mfccs=features.get("mfcc_mean")
        )

        # --- ML Model Prediction (3-class: Green, Yellow, Red) ---
        import joblib, numpy as np
        ml_risk, ml_prob = None, None
        try:
            model = joblib.load("records/health_classifier.pkl")
            label_encoder = joblib.load("records/label_encoder.pkl")

            # Build feature vector (same as training)
            feat_list = [
                blink_count, avg_ear,
                features.get("duration", 0.0),
                features.get("energy", 0.0),
                features.get("pitch_mean", 0.0),
                features.get("pitch_std", 0.0),
                features.get("jitter_local", 0.0),
                features.get("shimmer_local", 0.0),
            ]

            # add MFCCs
            mfccs = features.get("mfcc_mean", [0, 0, 0, 0, 0])
            if isinstance(mfccs, (list, np.ndarray)):
                mfccs = list(mfccs[:5]) + [0] * (5 - len(mfccs))
            else:
                mfccs = [0, 0, 0, 0, 0]

            X_live = np.array(feat_list + mfccs).reshape(1, -1)

            # Predict
            ml_pred = model.predict(X_live)[0]
            ml_prob_all = model.predict_proba(X_live)[0]

            pred_label = label_encoder.inverse_transform([ml_pred])[0]
            ml_risk = f"🤖 ML Prediction: {pred_label}"
            ml_prob = round(max(ml_prob_all) * 100, 2)

        except Exception as e:
            ml_risk = f"⚠️ ML model unavailable: {e}"

        # Save results so report shows up
        st.session_state["last_result"] = (analysis, risk, tips, ml_risk, ml_prob)

        # --- Save session to CSV ---
        save_session(
            st.session_state["user_id"], timestamp,
            blink_count, avg_ear,
            features.get("duration", 0.0),
            features.get("energy", 0.0),
            features.get("pitch_mean", 0.0),
            analysis, risk, audio_file_path,
            anonymize=anonymize,
            v_pitch_std=features.get("pitch_std"),
            jitter=features.get("jitter_local"),
            shimmer=features.get("shimmer_local"),
            mfccs=features.get("mfcc_mean")
        )

    # ---- RESULTS DISPLAY ----
    st.subheader("🧾 Detailed Health Report")

    if "last_result" in st.session_state:
        analysis, risk, tips, ml_risk, ml_prob = st.session_state["last_result"]

        # Rule-based issues
        for issue in analysis:
            st.markdown(f"""
            <div style="
                background: #1e293b;
                border-left: 6px solid {'#ef4444' if '⚠' in issue else '#22c55e'};
                padding: 12px;
                border-radius: 10px;
                margin-bottom: 10px;
            ">
                <p style="color:#e2e8f0; font-size:16px; margin:0;">{issue}</p>
            </div>
            """, unsafe_allow_html=True)

        # Show rule-based risk
        st.markdown(f"""
        <div style="
            background:#0f172a; border:1px solid #334155;
            border-radius:12px; padding:16px; margin-top:20px;
            text-align:center; font-size:18px; color:#f1f5f9;">
            🛡️ <b>Rule-based Risk Level: {risk}</b>
        </div>
        """, unsafe_allow_html=True)

        # Show ML risk
        if ml_risk:
            st.markdown(f"""
            <div style="
                background:#111827; border:1px solid #4b5563;
                border-radius:12px; padding:16px; margin-top:20px;
                text-align:center; font-size:18px; color:#fbbf24;">
                {ml_risk}<br>
                {"Confidence: " + str(ml_prob) + "%" if ml_prob is not None else ""}
            </div>
            """, unsafe_allow_html=True)

        if tips:
            st.markdown("<h4 style='color:#22c55e;'>💡 Personalized Tips:</h4>", unsafe_allow_html=True)
            for t in tips:
                st.markdown(f"- {t}")

        # Export Report as PDF
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        pdf_file = f"records/report_{int(time.time())}.pdf"

        def generate_pdf():
            c = canvas.Canvas(pdf_file, pagesize=letter)
            c.setFont("Helvetica", 12)
            c.drawString(30, 780, "⚠️ Disclaimer: Prototype only – Not a medical diagnosis")

            c.drawString(30, 750, f"🧠 NeuroID Health Report for {st.session_state['username']}")
            c.drawString(30, 730, f"Rule-based Risk: {risk}")
            if ml_risk:
                if ml_prob:
                    c.drawString(30, 710, f"ML Risk: {ml_risk} | Conf: {ml_prob}%")
                else:
                    c.drawString(30, 710, f"ML Risk: {ml_risk}")
            y = 690
            c.drawString(30, y, "Findings:")
            for issue in analysis:
                y -= 20
                c.drawString(50, y, f"- {issue}")
            y -= 30
            c.drawString(30, y, "Tips:")
            for t in tips:
                y -= 20
                c.drawString(50, y, f"- {t}")
            c.save()
            return pdf_file

        if st.button("📥 Download PDF Report"):
            path = generate_pdf()
            with open(path, "rb") as f:
                st.download_button("⬇️ Save My Report", f, file_name="neuro_report.pdf")

    else:
        st.info("⚠️ Please complete a scan to see your health report.")

# ====== DOCTOR DASHBOARD ======
elif page == "👨‍⚕️ Doctor Dashboard":
    st.markdown("<h2 style='color:#e2e8f0;'>👨‍⚕️ Doctor Dashboard</h2>", unsafe_allow_html=True)
    if st.session_state["role"] != "doctor":
        st.error("Access denied. Doctor role required.")
    else:
        df = read_records()
        if df.empty:
            st.info("No patient records yet.")
        else:
            st.dataframe(df, use_container_width=True)

# ====== RECORDS ======
elif page == "📊 Records":
    st.markdown("<h2 style='color:#e2e8f0;'>📊 Records</h2>", unsafe_allow_html=True)
    df = read_records()
    df = df[df["user_id"] == st.session_state["user_id"]]
    if df.empty:
        st.info("No records yet. Run a Live Scan first.")
    else:
        if "session_id" in df.columns:
            df["time"] = pd.to_datetime(df["session_id"], unit="s", errors="coerce")
        st.dataframe(df.tail(20), use_container_width=True)

        numeric_cols = ["blink_count", "avg_ear", "voice_duration", "voice_energy", "voice_pitch"]
        for c in numeric_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        if "blink_count" in df.columns and "time" in df.columns:
            fig = px.line(df.sort_values("time"), x="time", y="blink_count", title="Blink Count Over Time")
            st.plotly_chart(fig, use_container_width=True)

    if st.button("🗑️ Reset My Records"):
        reset_my_records()
        st.success("✅ Your records have been reset.")
        st.rerun()

# ====== INSIGHTS ======
elif page == "📈 Insights":
    st.markdown("<h2 style='color:#e2e8f0;'>📈 Insights</h2>", unsafe_allow_html=True)
    df = read_records()
    df = df[df["user_id"] == st.session_state["user_id"]]
    if df.empty:
        st.info("No records yet. Run a Live Scan first.")
    else:
        if "session_id" in df.columns:
            df["time"] = pd.to_datetime(df["session_id"], unit="s", errors="coerce")
        for c in ["blink_count", "voice_energy"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna(subset=["blink_count", "voice_energy"])
        if df.empty:
            st.warning("Not enough valid data for insights.")
        else:
            st.metric("Average Blink Count", f"{df['blink_count'].mean():.1f}")
            fig = px.line(df.sort_values("time"), x="time", y="voice_energy", title="Voice Energy Over Time")
            st.plotly_chart(fig, use_container_width=True)

# ====== AI HEALTH CHAT (Voice + Smart Replies) ======
elif page == "🤖 AI Health Chat":
    st.markdown("<h2 style='color:#22c55e;'>🤖 AI Health Chat</h2>", unsafe_allow_html=True)

    # --- State ---
    if "chat" not in st.session_state:
        st.session_state["chat"] = []
    if "last_tts_path" not in st.session_state:
        st.session_state["last_tts_path"] = None

    # --- Symptom mapping ---
    symptom_map = {
        "headache": "This may indicate migraine, stress, or dehydration. 💧 Stay hydrated and rest.",
        "dizziness": "Could be fatigue, dehydration, or neurological. 🛑 Take rest and check hydration.",
        "fatigue": "Frequent blinking signals fatigue 😴. Follow the 20-20-20 eye rule.",
        "anxiety": "Raised pitch in your voice may indicate anxiety. 🧘 Try short breathing cycles.",
        "stress": "Stress affects voice pitch/energy ⚡. Practice mindfulness or deep breathing.",
        "depression": "Low voice energy can suggest depression 💬. Stay active & socially connected.",
        "sleep": "Poor sleep worsens blinking irregularity 😪. Aim for 7–8 hrs nightly.",
        "migraine": "Blinking + eye strain → migraines possible 💡. Rest in a dark room & hydrate."
    }

    # ---------- Input row: text OR voice ----------
    col1, col2 = st.columns([3, 2], vertical_alignment="center")
    with col1:
        user_text = st.text_input("💬 Type your question:", key="chat_input")

    with col2:
        st.write("🎙️ Speak your question:")
        wav_bytes = st_audiorec()  # returns WAV bytes when recorded & released

    # If voice given, save and try STT
    voice_text = ""
    if wav_bytes is not None:
        ts = int(time.time())
        voice_in_path = f"records/ask_{ts}.wav"
        with open(voice_in_path, "wb") as f:
            f.write(wav_bytes)
        st.audio(voice_in_path)
        with st.spinner("🧠 Transcribing…"):
            voice_text = stt_transcribe_wav(voice_in_path)
        if voice_text:
            st.success(f"📝 You said: {voice_text}")
        else:
            st.info("ℹ️ Couldn’t transcribe automatically. You can still type your question above.")

    # Final question to process = text input > voice transcription
    final_question = (user_text or voice_text).strip()

    # ---------- Process & Respond ----------
    if st.button("Send", key="chat_send") and final_question:
        q_lower = final_question.lower()
        reply = None

        # Symptom rule hits first
        for symptom, response in symptom_map.items():
            if symptom in q_lower:
                reply = response
                break

        # Pull context from last scan if needed
        last_result = st.session_state.get("last_result", ([], "🟢 Green", [], None, None))
        if len(last_result) == 3:
         analysis, risk, tips = last_result
         ml_risk, ml_prob = None, None
        else:
          analysis, risk, tips, ml_risk, ml_prob = last_result

        if not reply:
            if analysis:
                reply = (
                    f"Based on your last scan ⚠: {'; '.join(analysis)}.\n"
                    f"💡 Tips: {', '.join(tips)}"
                )
            elif risk == "🟢 Green":
                reply = "✅ You seem healthy. Keep up hydration, proper sleep, and short screen breaks."
            else:
                reply = "⚠ I couldn’t detect a specific symptom, but continue monitoring your scans."

        # Adaptive tone
        if risk == "🟢 Green":
            reply = "🌟 " + reply
        elif risk in ["🟡 Yellow", "🔴 Red"]:
            reply = "⚠ " + reply

        # Save chat
        st.session_state["chat"].append(("You", final_question))
        st.session_state["chat"].append(("NeuroID", reply))

        # Speak the reply
        with st.spinner("🔊 Generating voice reply…"):
            audio_path = tts_reply(reply)
        if audio_path:
            st.session_state["last_tts_path"] = audio_path
        else:
            st.session_state["last_tts_path"] = None

    # ---------- Styles: WhatsApp-like bubbles ----------
    st.markdown("""
    <style>
      .user-bubble {
          background-color: #22c55e; color: white; padding: 10px 15px;
          border-radius: 20px; margin: 8px 0; max-width: 70%; text-align: right;
          margin-left: auto; font-size: 15px;
      }
      .bot-bubble {
          background-color: #1e293b; color: #e2e8f0; padding: 10px 15px;
          border-radius: 20px; margin: 8px 0; max-width: 70%; text-align: left;
          margin-right: auto; font-size: 15px;
      }
    </style>
    """, unsafe_allow_html=True)

    # ---------- Show conversation ----------
    for sender, msg in st.session_state["chat"]:
        if sender == "You":
            st.markdown(f"<div class='user-bubble'>{msg}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='bot-bubble'>{msg}</div>", unsafe_allow_html=True)

    # Play latest TTS (if exists)
    if st.session_state.get("last_tts_path"):
        st.audio(st.session_state["last_tts_path"])

# ====== ABOUT ======
elif page == "ℹ️ About":
    st.markdown("""
    <div class="block-card" style="color:#000000;">
      <p><b>NeuroID</b> fuses secure blink biometrics with voice-based mental & neurological screening — all from a laptop or phone. No wearables. Privacy-first.</p>
      <ul>
        <li>Authentication: Eye micro-movement signature</li>
        <li>Health: Voice & ocular markers (fatigue, stress, early neuro signals)</li>
        <li>Doctor dashboard for patient monitoring</li>
        <li>AI-powered health assistant chat</li>
        <li>Optional encryption of analysis & audio path</li>
        <li>Mobile-friendly & multiple webcam support</li>
      </ul>
    </div>
    """, unsafe_allow_html=True)
