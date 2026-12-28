import os
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. SETTINGS
SEED = 42

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(2)

DEVICE = torch.device("cpu")
MODEL_NAME = "mobilenetv4_conv_small"
IMAGE_SIZE = 224
EPOCHS = 10
BATCH_SIZE = 8
LEARNING_RATE = 0.0001

# 2. IMAGE TRANSFORMS
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.1,
        contrast=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. FIND DATASET CSV
csv_files = glob.glob(
    "**/DATASAMPLE_labelled.csv",
    recursive=True
)

if not csv_files:
    raise FileNotFoundError(
        "DATASAMPLE_labelled.csv not found"
    )

csv_path = csv_files[0]
df = pd.read_csv(csv_path)

df["Image ID"] = pd.to_numeric(
    df["Image ID"], errors="coerce"
)

df = df.dropna(subset=["Image ID", "Label"])
df["Image ID"] = df["Image ID"].astype(int)

# 4. LABELS
classes = ["Anemia", "Non-Anemia"]

label_map = {
    "Anemia": 0,
    "Non-Anemia": 1
}

df["Label"] = df["Label"].astype(str).str.strip()
df = df[df["Label"].isin(classes)]

label_dict = dict(
    zip(df["Image ID"], df["Label"])
)

print("Total participant IDs:", len(label_dict))

# 5. FIND IMAGES
root = os.path.dirname(csv_path)
image_files = []

for path in glob.glob(
    os.path.join(root, "**", "*"),
    recursive=True
):
    if path.lower().endswith((".jpg", ".jpeg", ".png")):

        image_id = os.path.splitext(
            os.path.basename(path)
        )[0]

        if image_id.isdigit():
            image_id = int(image_id)

            if image_id in label_dict:
                image_files.append((path, image_id))

print("Matched images:", len(image_files))

if not image_files:
    raise ValueError(
        "No images matched with CSV Image IDs"
    )

# 6. SPLIT BY PARTICIPANT ID
ids_by_class = {
    name: list(
        df[df["Label"] == name]["Image ID"].unique()
    )
    for name in classes
}

train_ids = []
val_ids = []

for name, ids in ids_by_class.items():

    ids = list(ids)
    random.shuffle(ids)

    if len(ids) < 2:
        raise ValueError(
            "Not enough participant IDs in a class"
        )

    n_val = max(1, round(len(ids) * 0.2))

    val_ids.extend(ids[:n_val])
    train_ids.extend(ids[n_val:])

print("Training participants:", len(train_ids))
print("Validation participants:", len(val_ids))

# 7. CUSTOM IMAGE DATASET
class ImageDataset(Dataset):

    def __init__(self, files, allowed_ids, transform=None):

        self.files = [
            item for item in files
            if item[1] in allowed_ids
        ]

        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        path, image_id = self.files[index]

        with Image.open(path) as image:
            img = image.convert("RGB")

        img = img.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        if self.transform:
            img = self.transform(img)

        label = label_map[label_dict[image_id]]

        y = torch.tensor(
            label,
            dtype=torch.long
        )

        return img, y

# 8. CREATE DATASETS
train_data = ImageDataset(
    image_files,
    train_ids,
    transform=train_transform
)

val_data = ImageDataset(
    image_files,
    val_ids,
    transform=val_transform
)

if len(train_data) == 0 or len(val_data) == 0:
    raise ValueError(
        "Training or validation dataset is empty"
    )

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Training images:", len(train_data))
print("Validation images:", len(val_data))

# 9. LOAD MOBILENETV4
print("\nLoading MobileNetV4 model...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=2
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# 10. MODEL TRAINING
print("\nStarting model training...\n")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Training Loss: {average_loss:.4f}"
    )

# 11. MODEL EVALUATION
print("\nEvaluating model...")

model.eval()

all_labels = []
all_predictions = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_labels.extend(labels.numpy())
        all_predictions.extend(
            predictions.cpu().numpy()
        )

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

print("\n--- MODEL EVALUATION RESULTS ---")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")

print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1],
        target_names=classes,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1]
    )
)

# 12. SAVE TRAINED MODEL
MODEL_PATH = "anemia_mobilenetv4.pth"

torch.save(
    model.state_dict(),
    MODEL_PATH
)

print("\nTraining completed!")
print("Model saved:", MODEL_PATH)