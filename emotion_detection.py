import cv2
import numpy as np
from tensorflow.keras.models import load_model
from collections import deque
import csv
import time
import os

# -----------------------------
# Load emotion model
# -----------------------------
model = load_model("emotion_model.h5", compile=False)

emotion_labels = [
    "Angry", "Disgust", "Fear",
    "Happy", "Sad", "Surprise", "Neutral"
]

# -----------------------------
# Load OpenCV DNN face detector
# -----------------------------
prototxt = "deploy.prototxt"
weights = "res10_300x300_ssd_iter_140000.caffemodel"
face_net = cv2.dnn.readNetFromCaffe(prototxt, weights)

# -----------------------------
# Temporal smoothing + tracking
# -----------------------------
emotion_window = deque(maxlen=10)
prev_face_center = None

# -----------------------------
# CSV logging
# -----------------------------
csv_file = "emotion_log.csv"
write_header = not os.path.exists(csv_file)

csv_fp = open(csv_file, "a", newline="")
csv_writer = csv.writer(csv_fp)

if write_header:
    csv_writer.writerow(
        ["timestamp", "emotion", "emotion_confidence", "engagement_score"]
    )

# -----------------------------
# Thresholds
# -----------------------------
FACE_CONF_TH = 0.6
EMO_CONF_TH = 0.4

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    frame_center = np.array([w // 2, h // 2])

    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    face_net.setInput(blob)
    detections = face_net.forward()

    for i in range(detections.shape[2]):
        face_conf = detections[0, 0, i, 2]
        if face_conf < FACE_CONF_TH:
            continue

        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        # -----------------------------
        # Head pose & gaze proxy
        # -----------------------------
        face_center = np.array([(x1 + x2) // 2, (y1 + y2) // 2])

        head_stable = 1.0
        if prev_face_center is not None:
            movement = np.linalg.norm(face_center - prev_face_center)
            head_stable = max(0.0, 1.0 - movement / 50.0)

        prev_face_center = face_center

        gaze_offset = np.linalg.norm(face_center - frame_center)
        looking_forward = 1.0 if gaze_offset < 0.25 * w else 0.0

        # -----------------------------
        # Emotion inference
        # -----------------------------
        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64))
        gray = gray / 255.0
        gray = gray.reshape(1, 64, 64, 1)

        preds = model.predict(gray, verbose=0)
        emotion_window.append(preds)
        avg_preds = np.mean(emotion_window, axis=0)

        emo_idx = np.argmax(avg_preds)
        emotion = emotion_labels[emo_idx]
        emo_conf = float(np.max(avg_preds))

        # -----------------------------
        # Engagement score (0–100)
        # -----------------------------
        engagement = (
            40 +
            30 * emo_conf +
            20 * head_stable +
            10 * looking_forward
        )
        engagement = int(min(100, max(0, engagement)))

        # -----------------------------
        # Display
        # -----------------------------
        if emo_conf < EMO_CONF_TH:
            text = f"Uncertain | Eng:{engagement}"
        else:
            text = f"{emotion} ({emo_conf:.2f}) | Eng:{engagement}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 0, 0),
            2
        )

        # -----------------------------
        # Log to CSV
        # -----------------------------
        csv_writer.writerow(
            [time.time(), emotion, f"{emo_conf:.3f}", engagement]
        )
        csv_fp.flush()

    cv2.imshow("Emotion + Engagement Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
csv_fp.close()
cv2.destroyAllWindows()
