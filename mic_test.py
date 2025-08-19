import sounddevice as sd
from scipy.io.wavfile import write

# Settings
fs = 44100  # Sample rate (Hz)
seconds = 5  # Duration of recording

print("🎤 Recording... Speak now!")
recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
sd.wait()  # Wait until recording is finished

write("test_recording.wav", fs, recording)  # Save as WAV file
print("✅ Recording finished! Saved as test_recording.wav")