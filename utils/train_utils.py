
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ============================
# 1. 基础配置
# ============================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "datasets" / "NEU-CLS-split"

IMAGE_SIZE = 299
BATCH_SIZE = 16
NUM_WORKERS = 0
NUM_CLASSES = 6

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    """Set the random state used by Python, NumPy and PyTorch."""
    if not isinstance(seed, int):
        raise TypeError("seed 必须是整数")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================
# 2. 数据加载
# ============================

def get_dataloaders(batch_size=BATCH_SIZE, seed=None, data_dir=None):

    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR

    train_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BICUBIC
        ),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor()
    ])

    train_dataset = datasets.ImageFolder(
        data_dir / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        data_dir / "val",
        transform=eval_transform
    )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("训练集与验证集类别映射不一致")

    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    print("当前设备：", DEVICE)
    print("类别映射：", train_dataset.class_to_idx)
    print("训练集数量：", len(train_dataset))
    print("验证集数量：", len(val_dataset))

    return train_loader, val_loader


# ============================
# 3. 单轮训练
# ============================

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device=DEVICE
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ============================
# 4. 模型验证
# ============================

def evaluate(
    model,
    val_loader,
    criterion,
    device=DEVICE
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy
