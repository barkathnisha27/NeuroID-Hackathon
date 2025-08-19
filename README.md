# 🧠 NeuroID – Hackathon Prototype

> ⚠️ Disclaimer: This is a **prototype wellness tool** created for hackathon purposes.  
> It is **not a medical device** and should not be used for diagnosis.

---

## 🚀 Overview
NeuroID is a **multi-modal health screening assistant** that analyzes:
- 👁️ Eye blinks (using camera)
- 🎙️ Voice features (using microphone)
- 🧠 Rule-based + ML-based risk scoring
- 📊 Visual dashboards + downloadable PDF reports

Our goal: **explore how everyday devices can provide early wellness insights** in a responsible, privacy-first way.

---

## ✨ Features
- 🔐 **Live Scan**: Blink + voice analysis in real-time  
- 🤖 **ML Predictions**: Risk classification (Green, Yellow, Red)  
- 📥 **PDF Export**: Personalized report with disclaimer  
- 🛡️ **Privacy Mode**: Skip saving audio/text if enabled  
- 📊 **Data Logs**: Saved sessions for tracking over time  

---

## 🛠️ Tech Stack
- [Python 3.10+](https://www.python.org/)
- [Streamlit](https://streamlit.io/) – web app UI  
- [OpenCV](https://opencv.org/) – eye blink detection  
- [Librosa](https://librosa.org/) – audio feature extraction  
- [scikit-learn](https://scikit-learn.org/) – ML classification  
- [ReportLab](https://www.reportlab.com/) – PDF generation  

---

## ⚡ How to Run
Clone the repository and install dependencies:

```bash
git clone https://github.com/barkathnisha27/NeuroID-Hackathon.git
cd NeuroID-Hackathon
pip install -r requirements.txt
