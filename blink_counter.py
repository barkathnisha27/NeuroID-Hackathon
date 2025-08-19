import cv2
import mediapipe as mp
import math
import time

mp_face_mesh = mp.solutions.face_mesh

# Indices for eye landmarks (upper & lower eyelids)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Function to calculate EAR (Eye Aspect Ratio)
def calculate_ear(landmarks, eye_points, frame_width, frame_height):
    # Convert normalized points to pixel coords
    p1 = (int(landmarks[eye_points[0]].x * frame_width), int(landmarks[eye_points[0]].y * frame_height))
    p2 = (int(landmarks[eye_points[1]].x * frame_width), int(landmarks[eye_points[1]].y * frame_height))
    p3 = (int(landmarks[eye_points[2]].x * frame_width), int(landmarks[eye_points[2]].y * frame_height))
    p4 = (int(landmarks[eye_points[3]].x * frame_width), int(landmarks[eye_points[3]].y * frame_height))
    p5 = (int(landmarks[eye_points[4]].x * frame_width), int(landmarks[eye_points[4]].y * frame_height))
    p6 = (int(landmarks[eye_points[5]].x * frame_width), int(landmarks[eye_points[5]].y * frame_height))

    # EAR formula
    vertical1 = math.dist(p2, p6)
    vertical2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p4)

    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

cap = cv2.VideoCapture(0)

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as face_mesh:

    blink_count = 0
    blink_start_time = None

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks = face_landmarks.landmark
                h, w, _ = frame.shape

                left_ear = calculate_ear(landmarks, LEFT_EYE, w, h)
                right_ear = calculate_ear(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0

                # Draw EAR on screen
                cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Blink detection threshold
                if ear < 0.21:  # tweak if needed
                    if blink_start_time is None:
                        blink_start_time = time.time()
                else:
                    if blink_start_time is not None:
                        blink_duration = time.time() - blink_start_time
                        if blink_duration > 0.15:  # valid blink
                            blink_count += 1
                            print("Blink Detected! Count:", blink_count)
                        blink_start_time = None

        cv2.imshow("Blink Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()