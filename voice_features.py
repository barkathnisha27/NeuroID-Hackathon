import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import time
import os
import csv

# Make sure folders exist
if not os.path.exists("recordings"):
    os.makedirs("recordings")

CSV_FILE = "recordings/voice_features.csv"

# Create CSV file with headers if it doesn't exist
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "duration", "energy", "pitch"])  # headers


def record_voice(device_id=None, duration=5, fs=16000):
    # Unique filename with timestamp
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"recordings/voice_{timestamp}.wav"

    print("🎤 Recording started...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16", device=device_id)
    sd.wait()
    wav.write(filename, fs, recording)
    print(f"✅ Recording saved as {filename}")

    return filename


def extract_features(filename):
    fs, audio = wav.read(filename)
    duration = len(audio) / fs

    # Normalize audio
    audio = audio.astype(float)
    audio = audio / np.max(np.abs(audio))

    # Energy
    energy = np.sum(audio**2) / len(audio)

    # Pitch (via FFT peak)
    fft_spectrum = np.fft.rfft(audio.flatten())
    freq = np.fft.rfftfreq(len(audio), 1 / fs)
    peak_freq = freq[np.argmax(np.abs(fft_spectrum))]

    return duration, energy, peak_freq


def save_features_to_csv(filename, features):
    duration, energy, pitch = features
    with open(CSV_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([filename, duration, energy, pitch])
    print(f"📊 Features saved to {CSV_FILE}")


if __name__ == "__main__":
    mic_id = 1  # change to 17 if you want external mic
    filename = record_voice(device_id=mic_id, duration=5)
    features = extract_features(filename)
    print("🎶 Voice Features:", features)
    save_features_to_csv(filename, features)