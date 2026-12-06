
<div align="center">

# Human Emotion Classification & Sign Language Detection

### An Integrated Deep Learning and Computer Vision System with Explainable AI

<p>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv" />
  <img src="https://img.shields.io/badge/AI-Computer%20Vision-purple" />
  <img src="https://img.shields.io/badge/Project-Academic-success" />
</p>

**Real-Time Facial Emotion Recognition | Sign Language Classification | Combined AI Detection**

</div>

---

## About the Project

The **Human Emotion Classification and Sign Language Detection** project is an integrated Artificial Intelligence application that combines facial emotion recognition and hand gesture classification using Deep Learning and Computer Vision.

The system processes webcam input to identify facial expressions and recognize sign-language alphabet gestures. Its combined detection module brings both capabilities together in a single application.

The project explores the application of AI in accessible communication, visual recognition, and human-computer interaction.

## Key Features

| Feature | Description |
|---|---|
| Facial Emotion Recognition | Identifies facial expressions using a trained CNN model |
| Sign Language Detection | Classifies hand gestures into sign-language alphabet classes |
| Combined Detection | Performs emotion and sign classification in one application |
| Face Detection | Detects facial regions using OpenCV Haar Cascade |
| Real-Time Processing | Processes live webcam input |
| Prediction Visualization | Displays predicted labels and confidence scores where supported |
| Explainable AI | Supports integration of model interpretation techniques |

## Project Output Screenshots

### 1. Sign Language Detection

<p align="center">
  <img src="https://github.com/user-attachments/assets/64a8d37d-e294-481f-8469-94bc6c660b46" width="90%" alt="Sign Language Detection Output 1"/>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/87024656-d7ed-44f2-8697-494d484d7fc8" width="90%" alt="Sign Language Detection Output 2"/>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/18bf020f-facb-4c98-bca8-2ab5e79ec9d7" width="90%" alt="Sign Language Detection Output 3"/>
</p>

### 2. Human Emotion Detection

<p align="center">
  <img src="https://github.com/user-attachments/assets/ec55faae-c220-4128-9bea-6257078c3372" width="90%" alt="Human Emotion Detection Output 1"/>
</p>

<p align="center">
  <img src="https://github.com/user-attachments/assets/df1c6a2c-0c38-4a52-988d-0de0aa01e05a" width="90%" alt="Human Emotion Detection Output 2"/>
</p>

### 3. Combined Emotion and Sign Language Detection

<p align="center">
  <img src="https://github.com/user-attachments/assets/30527a2c-78aa-4aa2-8e15-6b30f6609e16" width="90%" alt="Combined Emotion and Sign Language Detection"/>
</p>

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| TensorFlow / Keras | Deep Learning and model inference |
| OpenCV | Image processing and webcam access |
| NumPy | Numerical operations |
| CNN | Image classification |
| Haar Cascade | Face detection |
| Matplotlib | Visualization |

## System Architecture

```text
             WEBCAM INPUT
                   |
                   v
          IMAGE PREPROCESSING
                   |
          +--------+--------+
          |                 |
          v                 v
    FACE DETECTION     HAND GESTURE INPUT
          |                 |
          v                 v
    FACE CROPPING      IMAGE PROCESSING
          |                 |
          v                 v
    EMOTION CNN        SIGN LANGUAGE CNN
          |                 |
          v                 v
    EMOTION LABEL      SIGN PREDICTION
          |                 |
          +--------+--------+
                   |
                   v
          COMBINED OUTPUT
                   |
                   v
          RESULT VISUALIZATION
```

## Project Structure

```text
Human-Emotion-Classification-Sign-Language-Explainability/
│
├── data/
├── models/
├── src/
│   ├── emotion_webcam.py
│   ├── sign_language_webcam.py
│   └── combined_webcam.py
│
├── outputs/
│   ├── emotion_detection.png
│   ├── emotion_detection.png (2).png
│   ├── sign_language_detection.png
│   ├── sign_language_detection.png (2).png
│   ├── sign_language_detection.png (3).png
│   └── combined_detection.png
│
├── app.py
├── run_webcam.py
├── train_sign_model.py
├── test_model.py
├── requirements.txt
└── README.md
```

*Note: This structure is illustrative. Adjust filenames and locations to match the actual repository.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nandhavardhanachari1/Human-Emotion-Classification-Sign-Language-Explainability.git
```

### 2. Navigate to the project directory

```bash
cd Human-Emotion-Classification-Sign-Language-Explainability
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows PowerShell**

```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD**

```cmd
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install tensorflow opencv-python numpy matplotlib
```

Alternatively:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the scripts from the project root directory. Adjust the commands to match your actual file locations.

**Emotion Detection**

```bash
python src/emotion_webcam.py
```

**Sign Language Detection**

```bash
python src/sign_language_webcam.py
```

**Combined Emotion and Sign Language Detection**

```bash
python src/combined_webcam.py
```

If `app.py` or `run_webcam.py` is the actual application entry point, use the appropriate command instead.

Press **Q** to close the webcam window.

## How the System Works

### Emotion Recognition

1. Capture a webcam frame.
2. Detect the face using Haar Cascade.
3. Extract and preprocess the facial region.
4. Pass the processed image to the trained emotion model.
5. Display the predicted emotion.

### Sign Language Recognition

1. Capture webcam input.
2. Prepare the hand gesture image.
3. Resize and normalize the image according to model requirements.
4. Perform prediction using the trained sign-language model.
5. Map the output to its corresponding sign class.

### Combined Detection

The combined module loads both trained models and performs emotion and sign-language predictions in a unified application.

**Implementation consideration:** If the sign-language model was trained using cropped hand images, the combined application must crop the hand region before prediction.

## Model and Dataset Information

The project uses trained Deep Learning models for facial emotion classification and sign-language recognition.

Expected model files:

- `emotion_model.h5`
- `sign_language_model.h5`

The actual model paths must match the paths configured in the Python scripts.

**Important:** The sign-language model's class-index mapping and preprocessing steps must remain consistent with the training configuration.

Large datasets, virtual environments, and oversized model files should not be committed directly to GitHub. Provide separate download instructions where necessary.

## Explainable AI

Explainability is an important aspect of developing transparent AI systems.

Possible techniques for this project include:

- Grad-CAM visualization for CNN-based image predictions.
- Feature activation visualization.
- Visual interpretation of image regions influencing model predictions.

Only claim an explainability technique as implemented after integrating and testing it in the application.

## Applications

- Assistive communication systems.
- Sign-language learning applications.
- Human-computer interaction.
- Facial expression analysis.
- Computer Vision research.
- AI-based accessibility solutions.

## Limitations

- Recognition performance depends on training data and image quality.
- Lighting and camera positioning can affect predictions.
- Only classes represented in the training data can be recognized.
- Static gesture classification does not provide full continuous sign-language translation.
- Model confidence is not a guarantee of prediction correctness.
- Facial expression predictions should not be treated as definitive measurements of a person's internal emotional state.

## Future Enhancements

- Develop a professional web-based dashboard.
- Improve hand detection and gesture segmentation.
- Support dynamic sign-language recognition.
- Integrate Grad-CAM-based explainability.
- Add text-to-speech functionality.
- Improve model accuracy and real-time performance.
- Expand the training datasets.
- Support additional sign languages.

## Author

**Nandhavardhan Achari**

GitHub: [@nandhavardhanachari1](https://github.com/nandhavardhanachari1)

## Repository

[Human Emotion Classification & Sign Language Detection with Explainability](https://github.com/nandhavardhanachari1/Human-Emotion-Classification-Sign-Language-Explainability)

---

<div align="center">

**Developed using Python, Deep Learning and Computer Vision**

</div>
