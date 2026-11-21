import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.dynamic_resnet50 import DynamicResNet50
from utils.train_utils import BATCH_SIZE, DATA_DIR, DEVICE, IMAGE_SIZE


ROOT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = (
    ROOT_DIR / "experiments/deepening/checkpoints/parent_after_round_3.pth"
)
RESULT_DIR = ROOT_DIR / "experiments/deepening/results"


def get_eval_loader(split, data_dir=None):
    """Load a deterministic evaluation split using the project image pipeline."""
    transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BICUBIC,
        ),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
    ])
    dataset = datasets.ImageFolder((Path(data_dir) if data_dir is not None else DATA_DIR) / split, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE.type == "cuda"),
    )
    return loader, dataset.classes


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    total = 0
    labels = []
    predictions = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)
            outputs = model(images)
            total_loss += criterion(outputs, targets).item() * images.size(0)
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            labels.extend(targets.cpu().tolist())
            total += images.size(0)

    accuracy = sum(
        prediction == label
        for prediction, label in zip(predictions, labels)
    ) / total
    return total_loss / total, accuracy, labels, predictions


def save_confusion_matrix(labels, predictions, class_names, result_dir):
    matrix = confusion_matrix(labels, predictions, labels=range(len(class_names)))
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="D-DNN Test Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=30, ha="right")

    threshold = matrix.max() / 2 if matrix.max() else 0
    for row, column in zip(*matrix.nonzero()):
        axis.text(
            column,
            row,
            str(matrix[row, column]),
            ha="center",
            va="center",
            color="white" if matrix[row, column] > threshold else "black",
        )

    figure.tight_layout()
    figure.savefig(result_dir / "confusion_matrix.png", dpi=200)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a selected D-DNN parent network on validation and test data."
    )
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--result-dir", default=str(RESULT_DIR))
    parser.add_argument("--residual-blocks", type=int, default=3)
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    result_dir = Path(args.result_dir)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    result_dir.mkdir(parents=True, exist_ok=True)
    model = DynamicResNet50(
        num_classes=6,
        channels=64,
        num_residual_blocks=args.residual_blocks,
    )
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    val_loader, val_classes = get_eval_loader("val")
    test_loader, test_classes = get_eval_loader("test")
    if val_classes != test_classes:
        raise ValueError("Validation and test class mappings do not match")

    val_loss, val_accuracy, _, _ = evaluate(model, val_loader, criterion)
    test_loss, test_accuracy, labels, predictions = evaluate(
        model,
        test_loader,
        criterion,
    )
    result = {
        "model": "D-DNN (DynamicResNet50)",
        "checkpoint": str(checkpoint_path),
        "seed": args.seed,
        "residual_blocks": len(model.residual_blocks),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "precision_macro": precision_score(labels, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
    }

    (result_dir / "final_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (result_dir / "classification_report.txt").write_text(
        classification_report(
            labels,
            predictions,
            target_names=test_classes,
            digits=4,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    save_confusion_matrix(labels, predictions, test_classes, result_dir)

    print("D-DNN final evaluation complete")
    print(f"Validation accuracy: {val_accuracy:.4%}; loss: {val_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4%}; loss: {test_loss:.4f}")
    print(f"Macro F1: {result['f1_macro']:.4f}")
    print(f"Results saved to: {result_dir}")


if __name__ == "__main__":
    main()
