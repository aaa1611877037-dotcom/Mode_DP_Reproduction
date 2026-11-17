
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from utils.train_utils import (
    DEVICE,
    train_one_epoch,
    evaluate
)


def train_candidate(
    model,
    train_loader,
    val_loader,
    epochs=5,
    lr=0.001,
    device=DEVICE,
    candidate_name="candidate",
    checkpoint_dir=None,
    backbone_lr=None,
    new_modules_lr=None
):
    """
    训练单个候选网络。

    参数：
        model: 候选网络
        train_loader: 训练集 DataLoader
        val_loader: 验证集 DataLoader
        epochs: 训练轮数
        lr: 学习率
        device: 训练设备
        candidate_name: 候选网络名称
        checkpoint_dir: 最佳权重保存目录
        backbone_lr: 骨干网络学习率
        new_modules_lr: 新增模块学习率

    返回：
        model: 加载最佳权重后的模型
        result: 训练结果
    """

    if epochs <= 0:
        raise ValueError("epochs 必须大于 0")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    if backbone_lr is not None and new_modules_lr is not None:

        optimizer = torch.optim.SGD(
            [
                {
                    "params": model.backbone.parameters(),
                    "lr": backbone_lr
                },
                {
                    "params": model.channel_adapter.parameters(),
                    "lr": new_modules_lr
                },
                {
                    "params": model.residual_blocks.parameters(),
                    "lr": new_modules_lr
                },
                {
                    "params": model.classifier.parameters(),
                    "lr": new_modules_lr
                }
            ],
            momentum=0.9
        )

    else:

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr
        )

    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = (
            checkpoint_dir / f"{candidate_name}_best.pth"
        )
    else:
        checkpoint_path = None

    print(f"\n开始训练：{candidate_name}")
    print(f"训练轮数：{epochs}")
    if backbone_lr is not None and new_modules_lr is not None:
        print(f"骨干网络学习率：{backbone_lr}")
        print(f"新增模块学习率：{new_modules_lr}")
    else:
        print(f"统一学习率：{lr}")
    print(f"训练设备：{device}")

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.4%} "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.4%}"
        )

        if (
                val_accuracy > best_val_accuracy
                or (
                val_accuracy == best_val_accuracy
                and val_loss < best_val_loss
        )
        ):
            best_val_accuracy = val_accuracy
            best_val_loss = val_loss
            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    # 恢复验证集表现最佳时的模型参数
    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        torch.save(best_state, checkpoint_path)

    result = {
        "candidate_name": candidate_name,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "best_val_loss": best_val_loss,
        "history": history,
        "checkpoint_path": (
            str(checkpoint_path)
            if checkpoint_path is not None
            else None
        )
    }

    print(f"\n{candidate_name} 训练完成")
    print(f"最佳 Epoch：{best_epoch}")
    print(f"最佳验证准确率：{best_val_accuracy:.4%}")
    print(f"最佳验证损失：{best_val_loss:.4f}")

    return model, result
