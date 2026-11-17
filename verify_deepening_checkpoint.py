from pathlib import Path

import torch
import torch.nn as nn

from models.dynamic_resnet50 import DynamicResNet50
from utils.train_utils import DEVICE, get_dataloaders, evaluate


def main():
    checkpoint_path = Path(
        "experiments/deepening/checkpoints/parent_after_round_3.pth"
    )

    print("========== D-DNN 最终父网络检查 ==========")
    print("当前设备：", DEVICE)
    print("权重文件：", checkpoint_path)

    # 1. 检查权重文件
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"找不到 D-DNN 父网络权重：{checkpoint_path}"
        )

    # 2. 创建与预期结构一致的网络
    model = DynamicResNet50(
        num_classes=6,
        channels=64,
        num_residual_blocks=3
    )

    # 3. 加载权重
    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)

    print("\n权重加载成功。")
    print("残差块数量：", len(model.residual_blocks))

    # 4. 统计参数量
    total_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"模型总参数量：{total_params:,}")
    print(f"可训练参数量：{trainable_params:,}")

    # 5. 加载验证集
    _, val_loader = get_dataloaders()

    print("\n验证集数量：", len(val_loader.dataset))

    # 6. 验证模型性能
    criterion = nn.CrossEntropyLoss()

    val_loss, val_accuracy = evaluate(
        model,
        val_loader,
        criterion,
        DEVICE
    )

    print("\n========== 检查结果 ==========")
    print(f"验证集准确率：{val_accuracy:.4%}")
    print(f"验证集损失：{val_loss:.4f}")

    if len(model.residual_blocks) == 3:
        print("残差块数量检查：通过")
    else:
        print("残差块数量检查：失败")

    print("\n父网络检查完成。")


if __name__ == "__main__":
    main()