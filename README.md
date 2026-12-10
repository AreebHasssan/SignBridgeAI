<<<<<<< HEAD
# ASL Sign Language Detector (Streamlit)

A real-time American Sign Language (ASL) detector built with MediaPipe, OpenCV, PyTorch/ONNX, and Streamlit.

## Project Structure

```
├── src/
│   ├── frontend/
│   │   └── app.py                  # Streamlit webcam detector app
│   ├── backend/
│   │   ├── collect.py              # Webcam image collector & dataset updater
│   │   ├── training.py             # FCNN (CSV) & SignCNN (words/) training script
│   │   └── check_accuracy.py       # Evaluates model accuracy on testingData.csv
│   ├── model/
│   │   ├── sign_language_model.onnx
│   │   └── hand_landmarker.task
│   ├── data-csv/
│   │   ├── hand_landmarks.csv.zip
│   │   └── testingData.csv
│   └── words/                      # Captured hand sign images by letter/word
└── README.md
```

## How to Run

### 1. Run the Streamlit App (Frontend)
```powershell
.\.venv\Scripts\streamlit.exe run src\frontend\app.py
```

### 2. Collect Custom Images (Backend)
```powershell
.\.venv\Scripts\python.exe src\backend\collect.py
```

### 3. Check Model Accuracy (Backend)
```powershell
.\.venv\Scripts\python.exe src\backend\check_accuracy.py
```

### 4. Retrain Model (Backend)
```powershell
.\.venv\Scripts\python.exe src\backend\training.py
```
=======
# SignBridgeAI
>>>>>>> a8461ca3795787f4df02c0d9aaf32cb5adb83384
