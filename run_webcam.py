import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os

# Load models
emotion_model = tf.keras.models.load_model("models/emotion_model.h5")
sign_model = tf.keras.models.load_model("models/sign_language_model.h5")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
sign_labels = sorted(os.listdir("data"))  # auto labels

# Face detector
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

# MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# Webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Camera not working")
    exit()

print("🎥 Running... Press Q to Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (800, 500))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # -------- EMOTION --------
    emotion = "No Face"
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        pred = emotion_model.predict(face, verbose=0)
        emotion = emotion_labels[np.argmax(pred)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

    # -------- HAND (MediaPipe) --------
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    sign = "No Hand"

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            h, w, _ = frame.shape

            x_list = [int(lm.x * w) for lm in hand_landmarks.landmark]
            y_list = [int(lm.y * h) for lm in hand_landmarks.landmark]

            x1, x2 = min(x_list), max(x_list)
            y1, y2 = min(y_list), max(y_list)

            x1, y1 = max(0, x1-20), max(0, y1-20)
            x2, y2 = min(w, x2+20), min(h, y2+20)

            hand_img = frame[y1:y2, x1:x2]

            try:
                hand_gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
                hand_gray = cv2.resize(hand_gray, (64, 64))
                hand_gray = hand_gray / 255.0
                hand_gray = np.reshape(hand_gray, (1, 64, 64, 1))

                pred = sign_model.predict(hand_gray, verbose=0)
                sign = sign_labels[np.argmax(pred)]
            except:
                sign = "Error"

            cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
            cv2.putText(frame, sign, (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    # -------- DISPLAY --------
    cv2.putText(frame, f"Emotion: {emotion}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Emotion + Sign Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()