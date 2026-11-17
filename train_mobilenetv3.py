import os
import json
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt


# ============================
# 1. 基础配置
# ============================

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "datasets" / "NEU-CLS-split"

RUN_ROOT = os.environ.get("MODE_DP_RUN_ROOT")

EXPERIMENT_DIR = (
    Path(RUN_ROOT) / "mobilenetv3"
    if RUN_ROOT
    else ROOT_DIR / "experiments" / "mobilenetv3"
)

CHECKPOINT_DIR = EXPERIMENT_DIR / "checkpoints"
LOG_DIR = EXPERIMENT_DIR / "logs"
RESULT_DIR = EXPERIMENT_DIR / "results"

for directory in [
    CHECKPOINT_DIR,
    LOG_DIR,
    RESULT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


IMAGE_SIZE = 299
BATCH_SIZE = 16
EPOCHS = 200

LEARNING_RATE = 0.001
RANDOM_SEED = int(os.environ.get("MODE_DP_SEED", "42"))

NUM_CLASSES = 6
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]


# ============================
# 2. 固定随机种子
# ============================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================
# 3. 数据预处理
# ============================

def get_dataloaders():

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
        DATA_DIR / "train",
        transform=train_transform
    )

    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=eval_transform
    )

    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=eval_transform
    )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("训练集与验证集类别映射不一致")

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("训练集与测试集类别映射不一致")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print("类别映射：", train_dataset.class_to_idx)

    print("训练集：", len(train_dataset))
    print("验证集：", len(val_dataset))
    print("测试集：", len(test_dataset))

    return train_loader, val_loader, test_loader


# ============================
# 4. 创建 mobilenetv3
# ============================

def create_model():
    model = models.mobilenet_v3_large(weights=None)

    model.classifier[-1] = nn.Linear(
        model.classifier[-1].in_features,
        NUM_CLASSES
    )

    return model.to(DEVICE)


# ============================
# 5. 训练一个 Epoch
# ============================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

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
# 6. 模型评估
# ============================

def evaluate(
    model,
    loader,
    criterion
):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_predictions = []

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * images.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    return (
        average_loss,
        accuracy,
        all_labels,
        all_predictions
    )


# ============================
# 7. 绘制训练曲线
# ============================

def save_training_curves(history):

    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)

    plt.plot(epochs, history["train_loss"], label="Train")
    plt.plot(epochs, history["val_loss"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)

    plt.plot(epochs, history["train_acc"], label="Train")
    plt.plot(epochs, history["val_acc"], label="Validation")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "training_curves.png",
        dpi=300
    )

    plt.close()


# ============================
# 8. 保存混淆矩阵
# ============================

def save_confusion_matrix(labels, predictions):

    matrix = confusion_matrix(
        labels,
        predictions
    )

    plt.figure(figsize=(8, 7))

    plt.imshow(matrix, interpolation="nearest")

    plt.title("MobileNetV3 Confusion Matrix")

    plt.colorbar()

    positions = np.arange(NUM_CLASSES)

    plt.xticks(
        positions,
        CLASS_NAMES,
        rotation=45
    )

    plt.yticks(
        positions,
        CLASS_NAMES
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()


# ============================
# 9. 计算模型参数量
# ============================

def calculate_parameters(model):

    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "parameters_M": total_params / 1e6
    }


# ============================
# 10. 计算 FLOPs 和推理速度
# ============================

def calculate_complexity(model):

    try:
        from thop import profile

        dummy_input = torch.randn(
            1,
            3,
            IMAGE_SIZE,
            IMAGE_SIZE
        ).to(DEVICE)

        flops, params = profile(
            model,
            inputs=(dummy_input,),
            verbose=False
        )

        flops_result = flops / 1e9

    except ImportError:

        flops_result = None

        print("未安装 thop，暂时跳过 FLOPs 统计")

    model.eval()

    dummy_input = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE
    ).to(DEVICE)

    # 预热
    with torch.no_grad():

        for _ in range(20):
            model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    repeat_times = 100

    with torch.no_grad():

        for _ in range(repeat_times):
            model(dummy_input)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    latency_ms = elapsed_time / repeat_times * 1000

    fps = 1000 / latency_ms

    return {
        "FLOPs_G": flops_result,
        "latency_ms": latency_ms,
        "FPS": fps
    }


# ============================
# 11. 主训练流程
# ============================

def main():

    set_seed(RANDOM_SEED)

    print("当前设备：", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU：",
            torch.cuda.get_device_name(0)
        )

    train_loader, val_loader, test_loader = get_dataloaders()

    model = create_model()

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": []
    }

    best_accuracy = 0.0

    best_epoch = 0

    best_state = None

    checkpoint_path = CHECKPOINT_DIR / "best_mobilenetv3.pth"

    log_path = LOG_DIR / "training_log.json"

    print("\n开始训练 mobilenetv3...\n")

    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, val_acc, _, _ = evaluate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_acc:.4f} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_acc:.4f}"
        )

        with open(log_path, "w", encoding="utf-8") as file:

            json.dump(
                history,
                file,
                indent=4
            )

    # 保存训练曲线
    save_training_curves(history)

    if best_state is None:
        raise RuntimeError("训练过程中未获得可保存的最佳模型")

    torch.save(best_state, checkpoint_path)

    # 加载最佳模型
    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE
        )
    )

    # 最终测试
    test_loss, test_acc, labels, predictions = evaluate(
        model,
        test_loader,
        criterion
    )

    precision = precision_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        average="macro",
        zero_division=0
    )

    # 模型复杂度
    parameter_info = calculate_parameters(model)

    complexity_info = calculate_complexity(model)

    # 分类报告
    report = classification_report(
        labels,
        predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0
    )

    save_confusion_matrix(
        labels,
        predictions
    )

    result = {
        "model": "mobilenetv3",
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        **parameter_info,
        **complexity_info
    }

    with open(
        RESULT_DIR / "final_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(
        RESULT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\n========== 实验完成 ==========")

    for key, value in result.items():

        print(f"{key}: {value}")

    print("\n分类报告：")
    print(report)


if __name__ == "__main__":

    main()
