# Human Emotion Classification and Sign Language Detection with Explainability
A computer-vision project that combines facial emotion classification
and hand sign-language recognition. The goal is to identify a person's
facial expression and a hand gesture from camera input and display the
predictions in an easy-to-understand interface.
Project status: Update this README as you verify each module on
your computer. Add screenshots from actual program runs in the
outputs/ folder. Do not use example or generated images as measured
results.

Features
- Facial emotion classification using a trained deep-learning model.
- Sign-language alphabet classification using a trained model.
- Combined webcam mode to display emotion and sign predictions in one
  window.
- Face detection using OpenCV Haar Cascade.
- Prediction labels and model confidence scores (where supported by
  the model).
- Screenshot section for documenting actual outputs.
Technologies
- Python
- OpenCV
- NumPy
- TensorFlow / Keras
- Haar Cascade face detection
- Convolutional Neural Networks (CNN)
Project structure
The following is a suggested structure based on the project files. Keep
the names aligned with the files that actually exist in your repository.
Human-Emotion-Classification-Sign-Language-Explainability/
│
├── data/
│   └── sign_language/
│       ├── A/
│       ├── B/
│       ├── C/
│       └── ... 
│
├── models/
│   ├── emotion_model.h5
│   └── sign_language_model.h5
│
├── src/
│   ├── emotion_webcam.py
│   ├── sign_language_webcam.py
│   └── combined_webcam.py
│
├── outputs/
│   ├── emotion_detection.png
│   ├── sign_language_detection.png
│   └── combined_detection.png
│
├── app.py
├── run_webcam.py
├── train_sign_model.py
├── test_model.py
├── haarcascade_frontalface_default.xml
├── requirements.txt
└── README.md
Your local setup may store the model files inside src/models/ instead
of the repository-root models/ folder. The Python paths must match the
actual location.
Requirements
- Python 3.9 or a version compatible with your installed TensorFlow
  release.
- A webcam.
- A computer capable of running TensorFlow.
- Trained model files for emotion and sign-language classification.
Installation
Clone the repository:
git clone https://github.com/nandhavardhanachari1/Human-Emotion-Classification-Sign-Language-Explainability.git
cd Human-Emotion-Classification-Sign-Language-Explainability
Create and activate a virtual environment (Windows PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1
Install the main dependencies:
pip install opencv-python numpy tensorflow
If you maintain a requirements.txt file, install from it instead:
pip install -r requirements.txt
Model files and dataset
Before running the webcam programs, make sure the trained model files
are present in the paths expected by the scripts.

Expected model names:
- emotion_model.h5
- sign_language_model.h5
The sign-language class labels must be in the same order used during
model training. Do not assume that alphabetically sorting dataset
folders always matches the model's training label order. Save and reuse
the original class-to-index mapping where possible.

Dataset note: Keep large datasets and model files out of Git if they
exceed GitHub's file-size limits or are not permitted for
redistribution. Add instructions explaining where users can obtain them.
Run the programs
Run commands from the repository root. Adjust the paths if your scripts
or models are stored in different folders.

Emotion detection:
python src/emotion_webcam.py
Sign-language detection:
python src/sign_language_webcam.py
Combined emotion and sign-language detection:
python src/combined_webcam.py
If your project uses run_webcam.py as its main entry point, check that
file and use its documented command instead.

Press Q in the webcam window to close the application.
Output screenshots
Create an outputs folder in the repository root. Save screenshots
captured from your actual running application in that folder.
1. Emotion detection output
Save a screenshot as outputs/emotion_detection.png.

Shows the face detection box and the emotion predicted by the trained
model.
2. Sign-language detection output
Save a screenshot as outputs/sign_language_detection.png.

Shows the hand sign presented to the webcam and the predicted class.
3. Combined detection output
Save a screenshot as outputs/combined_detection.png.

Shows the emotion and sign-language predictions together in the same
webcam window.
If an image is not available yet, upload it using the exact filename
above. GitHub will then display it automatically. Alternatively,
change the image path in this README to match your filename.

How to upload output images to GitHub
1. Run the relevant Python program and wait for the webcam window to
   open.
2. Present a clear face or hand gesture and wait for the prediction to
   appear.
3. Capture a screenshot of the application window.
4. In the repository on GitHub, open or create the outputs folder.
5. Select Add file → Upload files.
6. Upload the screenshot using one of these exact names:
   - emotion_detection.png
   - sign_language_detection.png
   - combined_detection.png
7. Commit the changes.
8. Open the README preview and confirm that each image is displayed.
For a combined screenshot, run combined_webcam.py and capture the
window showing both predictions at once.
How the system works
Emotion classification
1. Capture a frame from the webcam.
2. Detect a face using the Haar Cascade classifier.
3. Convert the detected face to grayscale.
4. Resize and normalize the face image to match the emotion model's
   input.
5. Pass the image to the trained emotion model.
6. Display the predicted emotion.
Sign-language classification
1. Capture a webcam frame.
2. Prepare the image to match the sign model's input size and color
   format.
3. Pass the prepared image to the trained sign-language model.
4. Map the model output to its corresponding sign label.
5. Display the predicted label.
Combined operation
The combined program loads both trained models and processes the webcam
input for emotion and sign predictions in one application window.

Important implementation note: If the sign model was trained on
cropped hand images, the combined program must detect and crop the hand
before prediction. Passing the full webcam frame to a model trained on
isolated hand images can produce unreliable results.
Troubleshooting
  Problem                             What to check
  Model file not found                Confirm the model file exists and the path in the script is
correct.

  Haar Cascade file not found         Use
cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
or provide the correct XML path.

  Dataset folder not found            Check the dataset location and update the path relative to the
script or project root.

  Webcam does not open                Check camera permissions, connection, and whether another
application is using the camera.

  Incorrect predicted labels          Verify the model's training label order and preprocessing steps.

  Predictions are unreliable          Check lighting, camera framing, input size, normalization, and
whether the input matches the training data.
KeyboardInterrupt appears         The program was interrupted, commonly by pressing Ctrl+C. It is
not by itself proof of a model error.
TensorFlow informational messages and deprecation warnings are not
necessarily fatal errors. Focus on the final traceback when diagnosing a
crash.
Limitations
- Prediction quality depends on the training data and model.
- Lighting, camera quality, distance, and occlusion can affect
  results.
- The model can only classify the emotion and signs represented in its
  training classes.
- Static image classification does not automatically provide
  continuous sign-language sentence translation.
- Confidence scores are model outputs and should not be treated as
  guaranteed probabilities of correctness.
Future improvements
- Add hand detection and hand-region cropping before sign
  classification.
- Support dynamic gestures and continuous sign-language sentence
  recognition.
- Improve performance under different lighting and backgrounds.
- Add voice or text-to-speech output.
- Expand and balance the training datasets.
- Add explainability visualizations and document the method used to
  generate them.
Contributing
Suggestions and improvements are welcome. Before submitting changes,
verify that the code paths, model input formats, class-label mapping,
and screenshots match the actual implementation.
Author
Nandhavardhan Achari

GitHub: @nandhavardhanachari1
Repository
Human Emotion Classification - Sign Language
Explainability
