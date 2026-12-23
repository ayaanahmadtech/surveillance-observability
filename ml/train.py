import argparse
import re

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from app.preprocessing import transform


EPOCHS = 15
BATCH_SIZE = 4
LEARNING_RATE = 0.001
MODEL_PATH = "parking_model.pth"

torch.manual_seed(42)

parser = argparse.ArgumentParser()
parser.add_argument("--train-only", action="store_true")
args = parser.parse_args()


# Training augmentation
train_transform = transforms.Compose([
    transforms.ColorJitter(
        brightness=0.25,
        contrast=0.25,
        saturation=0.15
    ),
    transform
])


# Load datasets with separate preprocessing
train_dataset = datasets.ImageFolder(
    "dataset",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    "dataset",
    transform=transform
)

classes = train_dataset.classes


# Extract capture dates from filenames
def get_date(path):
    match = re.search(
        r"_(\d{8})_\d{6}$",
        Path(path).stem
    )

    if not match:
        raise ValueError(f"Invalid filename: {path}")

    return match.group(1)


dates = sorted({
    get_date(path)
    for path, _ in train_dataset.samples
})


# Split by capture date
if args.train_only:

    train_indices = list(range(len(train_dataset)))
    val_indices = []

    print("WARNING: Experimental training-only mode.")
    print("No independent validation will be performed.")

else:

    if len(dates) < 2:
        raise SystemExit(
            "Collect another day's images or use "
            "python train.py --train-only"
        )

    validation_date = dates[-1]

    train_indices = [
        i for i, (path, _) in enumerate(train_dataset.samples)
        if get_date(path) != validation_date
    ]

    val_indices = [
        i for i, (path, _) in enumerate(val_dataset.samples)
        if get_date(path) == validation_date
    ]

    print("Validation date:", validation_date)


# Verify class coverage
train_classes = {
    train_dataset.samples[i][1]
    for i in train_indices
}

if train_classes != set(range(len(classes))):
    raise SystemExit(
        "Training data does not contain all classes."
    )

if val_indices:

    val_classes = {
        val_dataset.samples[i][1]
        for i in val_indices
    }

    if val_classes != set(range(len(classes))):
        raise SystemExit(
            "Validation data does not contain all classes."
        )


train_loader = DataLoader(
    Subset(train_dataset, train_indices),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    Subset(val_dataset, val_indices),
    batch_size=BATCH_SIZE
)


# Load pretrained MobileNetV3
model = models.mobilenet_v3_small(
    weights=models.MobileNet_V3_Small_Weights.DEFAULT
)


# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False


# Create our own classification layer
model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(classes)
)


criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier[3].parameters(),
    lr=LEARNING_RATE
)


def run_epoch(loader, training=False):

    model.eval()
    model.classifier[3].train(training)

    total_loss = 0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):

        for images, labels in loader:

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)

            correct += (
                outputs.argmax(1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        total_loss / total,
        correct / total * 100
    )


def save_model(epoch, val_accuracy=None):

    torch.save({
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "version": "v2",
        "architecture": "mobilenet_v3_small",
        "preprocessing": "letterbox_224",
        "epoch": epoch,
        "validation_accuracy": val_accuracy
    }, MODEL_PATH)


print("\nClasses:", classes)
print("Capture dates:", dates)
print("Training images:", len(train_indices))
print("Validation images:", len(val_indices))
print("\nStarting V2 training...\n")


best_accuracy = -1
best_loss = float("inf")


for epoch in range(1, EPOCHS + 1):

    train_loss, train_accuracy = run_epoch(
        train_loader,
        training=True
    )

    if val_indices:

        val_loss, val_accuracy = run_epoch(val_loader)

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.1f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.1f}%"
        )

        if (
            val_accuracy > best_accuracy
            or (
                val_accuracy == best_accuracy
                and val_loss < best_loss
            )
        ):

            best_accuracy = val_accuracy
            best_loss = val_loss

            save_model(epoch, val_accuracy)

            print("New best model saved!")

    else:

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.1f}%"
        )


if args.train_only:

    save_model(EPOCHS)

    print("\nExperimental model saved.")
    print("Model has not been independently validated.")

else:

    print(f"\nBest validation accuracy: {best_accuracy:.1f}%")

print("Model saved to:", MODEL_PATH)