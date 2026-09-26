'''import cv2, os, numpy as np, tensorflow as tf

emotion_model = tf.keras.models.load_model("models/emotion_model.h5")
sign_model = tf.keras.models.load_model("models/sign_language_model.h5")

emotions = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
sign_labels = sorted(os.listdir("data/sign_language"))

face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces:
        face = gray[y:y+h,x:x+w]
        face = cv2.resize(face,(48,48))
        face = face/255.0
        face = face.reshape(1,48,48,1)

        emotion = emotions[np.argmax(emotion_model.predict(face,verbose=0))]
        cv2.putText(frame,f"Emotion: {emotion}",(10,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

    sign_img = cv2.resize(frame,(64,64))/255.0
    sign_img = sign_img.reshape(1,64,64,3)
    sign = sign_labels[np.argmax(sign_model.predict(sign_img,verbose=0))]

    cv2.putText(frame,f"Sign: {sign}",(10,80),
                cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.imshow("Emotion + Sign Language", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
''