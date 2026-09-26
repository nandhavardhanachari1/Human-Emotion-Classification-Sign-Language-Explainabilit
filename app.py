import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque, Counter
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase

# ---------------- PAGE CONFIG (UI/UX IMPROVEMENT) ----------------
st.set_page_config(
    page_title="AI Emotion & Sign Language",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- CUSTOM CSS (MODERN UI) ----------------
st.markdown("""
<style>
.main {
    background: linear-gradient(to right, #0f2027, #203a43, #2c5364);
}
.block-container {
    padding-top: 1rem;
}
h1, h2, h3 {
    color: white;
}
.stMetric {
    background-color: rgba(255,255,255,0.08);
    padding: 10px;
    border-radius: 12px;
}
.css-1d391kg {
    background-color: #111827;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODELS ----------------
emotion_model = tf.keras.models.load_model("models/emotion_model.h5")
sign_model = tf.keras.models.load_model("models/sign_language_model.h5")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
sign_labels = ["Hello", "Bye", "Thanks", "OK", "I Love You"]

# ---------------- MEDIA PIPE ----------------
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

# ---------------- SIDEBAR UI ----------------
with st.sidebar:
    st.title("⚙️ Control Panel")
    mode = st.selectbox("Select Mode", ["Emotion + Sign", "Emotion Only", "Sign Only"])
    st.info("Live AI Detection System")
    st.success("Model Loaded Successfully")

# ---------------- HEADER UI ----------------
st.title("🤖 Emotion & Sign Language AI System")
st.markdown("Real-time detection using Deep Learning + MediaPipe")

col1, col2, col3 = st.columns(3)
col1.metric("Status", "Live 🟢")
col2.metric("Model", "CNN + LSTM")
col3.metric("Input", "Webcam 📷")

st.markdown("---")

# ---------------- VIDEO PROCESSOR ----------------
class VideoProcessor(VideoTransformerBase):

    def __init__(self):
        self.pred_queue = deque(maxlen=10)
        self.prev_sign = ""
        self.sentence = ""

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.resize(img, (640, 360))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        emotion = "No Face"
        sign = "No Hand"

        # -------- EMOTION --------
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            pred = emotion_model.predict(face, verbose=0)
            emotion = emotion_labels[np.argmax(pred)]

            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(img, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # -------- HAND --------
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                h, w, _ = img.shape

                x_list = [int(lm.x * w) for lm in hand_landmarks.landmark]
                y_list = [int(lm.y * h) for lm in hand_landmarks.landmark]

                x1, x2 = min(x_list), max(x_list)
                y1, y2 = min(y_list), max(y_list)

                x1, y1 = max(0, x1-30), max(0, y1-30)
                x2, y2 = min(w, x2+30), min(h, y2+30)

                try:
                    hand_img = img[y1:y2, x1:x2]
                    hand_gray = cv2.cvtColor(hand_img, cv2.COLOR_BGR2GRAY)
                    hand_gray = cv2.resize(hand_gray, (64, 64))
                    hand_gray = hand_gray / 255.0
                    hand_gray = np.reshape(hand_gray, (1, 64, 64, 1))

                    pred = sign_model.predict(hand_gray, verbose=0)
                    current = sign_labels[np.argmax(pred)]

                    self.pred_queue.append(current)
                    sign = Counter(self.pred_queue).most_common(1)[0][0]

                    if sign != self.prev_sign:
                        self.sentence += sign + " "
                        self.prev_sign = sign

                except:
                    pass

                cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,0), 2)
                cv2.putText(img, sign, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)

        # -------- UI OVERLAY --------
        cv2.putText(img, f"Emotion: {emotion}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        cv2.putText(img, f"Sign: {sign}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(img, f"Sentence: {self.sentence[-50:]}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,255), 2)

        return img

# ---------------- FOOTER UI ----------------
st.markdown("---")
st.info("💡 Tip: Ensure good lighting for better accuracy")

# ---------------- START STREAM ----------------
webrtc_streamer(
    key="ai-stream",
    video_processor_factory=VideoProcessor,
    media_stream_constraints={"video": True, "audio": False}
)
