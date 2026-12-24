# 😊 Emotional Classifier - Facial Emotion Recognition Web App

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00.svg)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Emotional Classifier** is a deep learning-based facial emotion recognition system trained on the **FER-2013** dataset. A pretrained CNN model classifies facial expressions across six emotions, and users interact with the model through a Streamlit web app where they can upload an image or take a picture to get a real-time prediction.

---

## ✨ Key Features

### 🎯 1. Deep Learning Emotion Recognition
- CNN-based model classifies faces into six emotions: **angry**, **fear**, **happy**, **neutral**, **sad**, and **surprise**.
- Trained on FER-2013. The saved model reaches **63.0% accuracy** and a macro F1 of 0.61 on the 7,067 FER-2013 test images of these six emotions.

### ⚡ 2. Pretrained Model Support
- Ships with the ready-to-use `Emotions_classifier.h5` Keras model.
- Loads the pretrained weights on startup, so no training is required to run the app.

### 🔍 3. Interactive Streamlit Web App
- Users can either **upload an image** or **take a picture** with their camera.
- Displays the uploaded image and the predicted emotion with a clear markdown result.

### 📊 4. Image Preprocessing Pipeline
- Images are resized to 224×224, converted to grayscale, and normalized.
- A batch and channel dimension are added to match the model input format.

### 🧪 5. Feedback & Customization
- Users can flag a prediction as **correct** or **incorrect**, triggering celebratory balloons or an informative apology message.
- A custom Streamlit theme is configured via `.streamlit/config.toml`.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[User Image Upload or Camera Capture] --> B[Preprocessing - Resize / Grayscale / Normalize]
    B --> C[CNN Model - Emotions_classifier.h5]
    C --> D[Emotion Prediction]
    D --> E[Streamlit Web Interface]
    E --> F[Display Predicted Emotion]
```

---

## 🛠️ Technology Stack

### Backend / Core
- **Deep Learning**: TensorFlow / Keras
- **Programming Language**: Python

### Data & Processing
- **Image Processing**: PIL, NumPy
- **Data Handling**: pandas

### Frontend / Interface
- **Web Framework**: Streamlit
- **Visualization**: matplotlib

---

## 🚀 Getting Started

### Prerequisites
- **Python**: 3.x

### 1. Repository Setup
```bash
git clone https://github.com/MarwanAbdellah/Emotional_Classifier.git
cd Emotional_Classifier
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Web Application
```bash
streamlit run Emotional_Classifier_app.py
```

Then upload an image (or take a picture) to get an emotion prediction.

---

## 📏 Results

`Emotions_classifier.h5` scored on 7,067 FER-2013 test images, with the same preprocessing as the app. The `disgust` images are left out, because the model has no such class.

| Emotion | Precision | Recall | F1 | Images |
|---|---|---|---|---|
| Angry | 0.463 | 0.700 | 0.558 | 958 |
| Fear | 0.497 | 0.420 | 0.455 | 1,024 |
| Happy | 0.815 | 0.874 | 0.843 | 1,774 |
| Neutral | 0.731 | 0.397 | 0.514 | 1,233 |
| Sad | 0.509 | 0.516 | 0.512 | 1,247 |
| Surprise | 0.731 | 0.807 | 0.767 | 831 |

**Accuracy: 0.630. Macro F1: 0.608.** Always answering "happy" would score 0.251. The model is good at happy and surprise, and often reads neutral, sad and fearful faces as angry.

The training code is not in this repo, so it can't be confirmed that none of these images were used in training. To repeat the test, run `python evaluate.py path/to/fer2013/test`.

---

## 🧪 Testing & Verification

There are no automated tests in this repository. To verify the pipeline:

- Launch the Streamlit app and confirm the model loads without errors.
- Upload a test image and verify that a predicted emotion label is displayed.
- Confirm the feedback buttons ("Correct Prediction" / "Incorrect Prediction") respond as expected.

---

## 📁 Project Structure

```text
Emotional_Classifier/
├── Emotional_Classifier_app.py        # Streamlit web application
├── Emotions_classifier.h5             # Pretrained CNN emotion classification model
├── requirements.txt                   # Python dependencies
├── .streamlit/
│   └── config.toml                    # Streamlit theme configuration
└── README.md
```

---

## 👤 Author

**Marwan Abdellah**
- **GitHub**: [@MarwanAbdellah](https://github.com/MarwanAbdellah)
- **LinkedIn**: [Marwan Abdellah](https://www.linkedin.com/in/marwan-abdellah/)

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.
