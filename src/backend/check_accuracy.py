import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch

# Resolve paths relative to src/ (src/backend/check_accuracy.py -> src/)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(SRC_DIR, "backend")
MODEL_DIR = os.path.join(SRC_DIR, "model")
DATA_DIR = os.path.join(SRC_DIR, "data-csv")
if BACKEND_DIR not in sys.path:
    sys.path.append(BACKEND_DIR)

from training import FCNN

PTH_MODEL_PATH = os.path.join(MODEL_DIR, "sign_language_model.pth")
ONNX_MODEL_PATH = os.path.join(MODEL_DIR, "sign_language_model.onnx")
TEST_CSV_PATH = os.path.join(DATA_DIR, "testingData.csv")

classes = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# 1. Use the new trained model (.pth) if it exists, otherwise use the old (.onnx) model
use_new_model = os.path.exists(PTH_MODEL_PATH)
if use_new_model:
    checkpoint = torch.load(PTH_MODEL_PATH, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        classes = [c.upper() for c in checkpoint["classes"]]
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model = FCNN(num_classes=len(classes))
    model.load_state_dict(state_dict)
    model.eval()
    print("Model: src/model/sign_language_model.pth (new trained)")
else:
    model = cv2.dnn.readNetFromONNX(ONNX_MODEL_PATH)
    print("Model: src/model/sign_language_model.onnx")

# 2. Load the test dataset
data = pd.read_csv(TEST_CSV_PATH)
features = data.iloc[:, 1:43].to_numpy(dtype=np.float32)
labels = data.iloc[:, 0].astype(str).str.strip().str.upper().tolist()

# 3. Check predictions one by one
correct = 0
total = len(features)

for i in range(total):
    row = features[i : i + 1]
    if use_new_model:
        with torch.no_grad():
            output = model(torch.tensor(row)).numpy()[0]
    else:
        model.setInput(row)
        output = model.forward()[0]

    predicted_label = classes[int(np.argmax(output))]
    if predicted_label == labels[i]:
        correct += 1

# 4. Print the accuracy
accuracy = (correct / total) * 100
print(f"Total Samples: {total}")
print(f"Correct      : {correct}")
print(f"Accuracy     : {accuracy:.2f}%")
