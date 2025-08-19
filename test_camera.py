import cv2

print("🎥 Starting camera test...")

cap = cv2.VideoCapture(0)  # try default webcam

if not cap.isOpened():
    print("❌ Camera not opened. Try changing index to 1 or 2.")
else:
    print("✅ Camera opened successfully.")

ret, frame = cap.read()
if ret:
    print("✅ Frame captured:", frame.shape)
else:
    print("❌ Failed to grab frame.")

cap.release()
print("🔒 Camera released.")
