import os
import zipfile
import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as func
from torch.utils.data import DataLoader, Dataset

# Resolve paths relative to src/ (src/backend/training.py -> src/)
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(SRC_DIR, "model")
DATA_DIR = os.path.join(SRC_DIR, "data-csv")
WORDS_DIR = os.path.join(SRC_DIR, "words")

TRAIN_CSV_PATH = os.path.join(DATA_DIR, "hand_landmarks.csv.zip")
TEST_CSV_PATH = os.path.join(DATA_DIR, "testingData.csv")
PTH_OUTPUT_PATH = os.path.join(MODEL_DIR, "sign_language_model.pth")
ONNX_OUTPUT_PATH = os.path.join(MODEL_DIR, "sign_language_model.onnx")

# Paths for the CNN model trained on images saved in 'words/'
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "sign_cnn_model.pth")
CNN_ONNX_PATH = os.path.join(MODEL_DIR, "sign_cnn_model.onnx")

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_landmarks_csv(file_path):
    """Load landmarks from a CSV file or directly from the zipped dataset."""
    if file_path.endswith(".zip"):
        with zipfile.ZipFile(file_path, "r") as zf:
            with zf.open("hand_landmarks.csv") as csv_file:
                return pd.read_csv(csv_file)
    return pd.read_csv(file_path)


def build_class_list(labels):
    """Keep a-z as indices 0-25, then add any extra words (e.g. 'space') sorted."""
    base_letters = list("abcdefghijklmnopqrstuvwxyz")
    unique_labels = {str(lbl).strip().lower() for lbl in labels}
    extra_words = sorted(lbl for lbl in unique_labels if lbl not in base_letters)
    return base_letters + extra_words


class LanguageDataset(Dataset):
    """PyTorch Dataset that reads hand landmark coordinates and letter/word labels."""

    def __init__(self, annotations_file, classes=None):
        self.img_labels = load_landmarks_csv(annotations_file)
        all_labels = self.img_labels.iloc[:, 0].astype(str).str.strip().str.lower().tolist()
        self.classes = classes if classes is not None else build_class_list(all_labels)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        label = str(self.img_labels.iloc[idx, 0]).strip().lower()
        data = self.img_labels.iloc[idx, 1:43].to_numpy(dtype=np.float32)
        target = self.class_to_idx[label]
        return torch.tensor(data, dtype=torch.float32), torch.tensor(target, dtype=torch.long)


class FCNN(nn.Module):
    """Fully Connected Neural Network: 42 inputs (21 x,y points) -> output classes."""

    def __init__(self, num_classes=26):
        super(FCNN, self).__init__()
        self.fc1 = nn.Linear(42, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.fc4 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.dropout(func.relu(self.bn1(self.fc1(x))))
        x = self.dropout(func.relu(self.bn2(self.fc2(x))))
        x = self.dropout(func.relu(self.bn3(self.fc3(x))))
        x = self.fc4(x)
        return x


def train_loop(dataloader, model, loss_fn, optimizer, batch_size):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        if len(X) < 2:
            continue
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            current = batch * batch_size + len(X)
            print(f"loss: {loss.item()} [{current}/{size}]")


def test_loop(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error:\n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f}\n")


def main():
    learning_rate = 0.001
    batch_size = 50
    epochs = 50

    training_dataset = LanguageDataset(annotations_file=TRAIN_CSV_PATH)
    testing_dataset = LanguageDataset(
        annotations_file=TEST_CSV_PATH, classes=training_dataset.classes
    )

    train_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader = DataLoader(testing_dataset, batch_size=batch_size, shuffle=True)

    print(f"Training classes ({len(training_dataset.classes)}): {training_dataset.classes}")
    model = FCNN(num_classes=len(training_dataset.classes)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.01)

    for epoch in range(epochs):
        print(f"Epoch number {epoch + 1}")
        train_loop(train_dataloader, model, loss_fn, optimizer, batch_size)
        test_loop(test_dataloader, model, loss_fn)
        scheduler.step()

    print("Done")

    # Export trained model + class list to PyTorch (.pth) and ONNX (if installed)
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(
        {"model_state_dict": model.state_dict(), "classes": training_dataset.classes},
        PTH_OUTPUT_PATH,
    )
    print(f"PyTorch model saved to {PTH_OUTPUT_PATH}")

    model.eval()
    dummy_input = torch.randn(1, 42, device=device)
    try:
        torch.onnx.export(
            model,
            dummy_input,
            ONNX_OUTPUT_PATH,
            export_params=True,
            opset_version=10,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )
        print(f"Model exported to {ONNX_OUTPUT_PATH}")
    except Exception as err:
        print(f"ONNX export skipped ({err}). PyTorch weights are saved at {PTH_OUTPUT_PATH}.")


# =====================================================================
# Deep Learning CNN Model (Trained directly on images inside 'words/')
# =====================================================================

class WordsImageDataset(Dataset):
    """Load hand images from 'words/<letter>/' folders and resize to 64x64."""

    def __init__(self, words_dir=WORDS_DIR, image_size=64):
        self.image_size = image_size
        self.samples = []
        self.classes = []
        self.class_to_idx = {}

        if not os.path.isdir(words_dir):
            return

        # Only include folders (e.g. 'a', 'b', 'c') that actually contain images
        for class_name in sorted(os.listdir(words_dir)):
            folder = os.path.join(words_dir, class_name)
            if not os.path.isdir(folder):
                continue

            image_files = [
                f for f in sorted(os.listdir(folder))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if not image_files:
                continue

            label_idx = len(self.classes)
            self.classes.append(class_name)
            self.class_to_idx[class_name] = label_idx
            for file_name in image_files:
                self.samples.append((os.path.join(folder, file_name), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        # Normalize pixels to 0..1 and change shape from (H, W, C) to (C, H, W)
        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        return torch.tensor(image, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


class SignCNN(nn.Module):
    """Simple 3-layer Convolutional Neural Network for 64x64 RGB hand images."""

    def __init__(self, num_classes):
        super(SignCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16 -> 8x8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def split_train_test_indices(samples, num_classes, train_ratio=0.8):
    """Split each class into train and test indices so every letter is in both sets."""
    train_indices = []
    test_indices = []

    for label in range(num_classes):
        class_indices = [i for i, (_, y) in enumerate(samples) if y == label]
        np.random.shuffle(class_indices)
        split_at = max(1, int(len(class_indices) * train_ratio))
        if len(class_indices) > 1 and split_at == len(class_indices):
            split_at -= 1
        train_indices.extend(class_indices[:split_at])
        test_indices.extend(class_indices[split_at:] if len(class_indices) > 1 else class_indices)

    return train_indices, test_indices


def train_cnn(epochs=15, batch_size=16, lr=0.001):
    """Train the CNN model on images saved in the 'words/' directory."""
    dataset = WordsImageDataset(WORDS_DIR, image_size=64)
    if len(dataset) == 0 or len(dataset.classes) < 2:
        print(
            f"Need images in at least 2 folders inside {WORDS_DIR}. "
            "Capture images first using collect.py."
        )
        return

    print(f"Found {len(dataset)} images across classes: {dataset.classes}")

    train_idx, test_idx = split_train_test_indices(dataset.samples, len(dataset.classes))
    train_data = torch.utils.data.Subset(dataset, train_idx)
    test_data = torch.utils.data.Subset(dataset, test_idx)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    model = SignCNN(num_classes=len(dataset.classes)).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            if len(images) < 2:
                continue
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Check accuracy on test split
        model.eval()
        correct = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(1)
                correct += (preds == labels).sum().item()

        accuracy = 100.0 * correct / len(test_data)
        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {accuracy:.1f}%")

    # Save PyTorch weights and class names
    torch.save({"model_state_dict": model.state_dict(), "classes": dataset.classes}, CNN_MODEL_PATH)
    print(f"CNN model saved to {CNN_MODEL_PATH}")

    # Optional ONNX export (requires 'onnx' and 'onnxscript' packages)
    model.eval()
    dummy_input = torch.randn(1, 3, 64, 64, device=device)
    try:
        torch.onnx.export(
            model,
            dummy_input,
            CNN_ONNX_PATH,
            export_params=True,
            opset_version=10,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        )
        print(f"CNN model exported to {CNN_ONNX_PATH}")
    except Exception as err:
        print(f"ONNX export skipped ({err}). PyTorch CNN model is saved at {CNN_MODEL_PATH}.")


if __name__ == "__main__":
    # Run main() for the FCNN landmark model, or train_cnn() for the 'words/' image CNN model
    main()
