# SIGNOVA – Real-Time Sign Language Recognition and Translation System

SIGNOVA is an AI-powered system that recognizes sign language gestures in real time using MediaPipe and a deep learning model (CNN + BiLSTM). The system converts gestures into text and provides multilingual translation through a web interface.

## Overview

Communication barriers exist between individuals who use sign language and those who do not understand it. SIGNOVA aims to bridge this gap by recognizing sign language gestures in real time using computer vision and deep learning techniques.

The system captures gestures through a webcam, extracts body and hand keypoints using MediaPipe, and predicts sign language sentences using a trained neural network model. The predicted sentence can then be translated into multiple languages.

## Key Features

- Real-time sign language gesture recognition
- MediaPipe-based pose and hand landmark detection
- Deep learning model using CNN + Bidirectional LSTM
- Web-based interface for live gesture detection
- Multilingual translation support
- Real-time prediction display

- ## System Architecture

1. Webcam captures live video.
2. MediaPipe extracts pose and hand landmarks.
3. Keypoints are converted into feature sequences.
4. CNN + BiLSTM model predicts sign language gestures.
5. Predicted text is translated into selected language.
6. Results are displayed on the web dashboard.

   ## System Architecture

1. Webcam captures live video.
2. MediaPipe extracts pose and hand landmarks.
3. Keypoints are converted into feature sequences.
4. CNN + BiLSTM model predicts sign language gestures.
5. Predicted text is translated into selected language.
6. Results are displayed on the web dashboard.

   ## Technologies Used

- Python
- Django
- TensorFlow / Keras
- MediaPipe
- OpenCV
- JavaScript
- HTML / CSS
- Google Translate API

  ## Project Structure

SIGNOVA/
│
├── backend/
│   ├── inference/        # Prediction and translation modules
│   ├── signova_backend/  # Django configuration
│   └── manage.py
│
├── dataset/              # Gesture dataset
├── model/                # Trained model and label map
├── scripts/              # Training and preprocessing scripts
├── frontend/             # UI files
└── docs/                 # Documentation and images

## Usage

1. Select translation language.
2. Click Start Camera.
3. Perform sign language gestures.
4. The system predicts the gesture.
5. Translated text appears on the dashboard.

## Demo

Project Demo Video:
https://drive.google.com/file/d/1WuSiPKO58Q7V77lX2Jq93uaslgcPSr8J/view?usp=drivesdk


## Authors

- Vamshidhar Reddy  
- Varsha Gedela  
- Indhu Chowdhary  
- Reddysari Sasidhar Reddy  

Department of Computer Science  
Alliance University  
Bangalore, India
