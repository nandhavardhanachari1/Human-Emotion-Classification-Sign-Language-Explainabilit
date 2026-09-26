import cv2
import numpy as np
import tensorflow as tf
import os

MODEL_PATH = "models/sign_language_model.h5"
DATASET_PATH = "data/sign_language"
IMG_SIZE = 64

model = tf.keras.models.load_model(MODEL_PATH)

class_names = sorted(os.listdir(DATASET_PATH))

cap = cv2.VideoCapture(0)

print("🎥 Sign Language Webcam Started (Press Q to Quit)")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)
    class_index = np.argmax(prediction)
    label = class_names[class_index]

    cv2.putText(
        frame,
        f"Prediction: {label}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
