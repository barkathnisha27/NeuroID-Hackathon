import cv2
import mediapipe as mp
import time
import math

# Initialize Mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)

# EAR calculation function
def calculate_EAR(landmarks, eye_indices, image_w, image_h):
    # Convert normalized coords -> pixel coords
    def p(index):
        return (int(landmarks[index].x * image_w), int(landmarks[index].y * image_h))

    # Points
    A = p(eye_indices[1])
    B = p(eye_indices[5])
    C = p(eye_indices[2])
    D = p(eye_indices[4])
    E = p(eye_indices[0])
    F = p(eye_indices[3])

    # Distances
    def euclidean(p1, p2):
        return math.dist(p1, p2)

    ear = (euclidean(A, B) + euclidean(C, D)) / (2.0 * euclidean(E, F))
    return ear

# Eye landmark indices (from Mediapipe FaceMesh)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Thresholds
EAR_THRESHOLD = 0.21
CONSEC_FRAMES = 2

blink_counter = 0
frame_counter = 0

# Open webcam
cap = cv2.VideoCapture(0)

# Open file to save
file = open("blink_pattern.txt", "w")
file.write("Time(s), EAR, Blink\n")

start_time = time.time()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    blink_status = "NO"
    ear = None

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            leftEAR = calculate_EAR(face_landmarks.landmark, LEFT_EYE, w, h)
            rightEAR = calculate_EAR(face_landmarks.landmark, RIGHT_EYE, w, h)
            ear = (leftEAR + rightEAR) / 2.0

            if ear < EAR_THRESHOLD:
                frame_counter += 1
            else:
                if frame_counter >= CONSEC_FRAMES:
                    blink_counter += 1
                    blink_status = "YES"
                frame_counter = 0

            # Show EAR on screen
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Blinks: {blink_counter}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Save to file
    if ear is not None:
        current_time = round(time.time() - start_time, 2)
        file.write(f"{current_time}, {ear:.2f}, {blink_status}\n")

    cv2.imshow("Blink Pattern Recorder", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
file.close()
cap.release()
cv2.destroyAllWindows()