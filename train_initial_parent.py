
import argparse
import json
from pathlib import Path

from models.dynamic_resnet50 import DynamicResNet50
from models.weight_loader import load_resnet50_backbone
from train.train_candidate import train_candidate
from utils.train_utils import DEVICE, get_dataloaders, set_seed


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a reproducible initial D-DNN parent network."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resnet-checkpoint",
        default="experiments/resnet50/checkpoints/best_resnet50.pth"
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="experiments/deepening/checkpoints"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    return parser.parse_args()


def main():
    args = parse_args()

    print("========== 初始父网络训练 ==========")
    print("随机种子：", args.seed)
    set_seed(args.seed)

    train_loader, val_loader = get_dataloaders(seed=args.seed)
    parent_model = DynamicResNet50(
        num_classes=6,
        channels=64,
        num_residual_blocks=0
    )
    parent_model = load_resnet50_backbone(
        parent_model,
        args.resnet_checkpoint
    )
    parent_model = parent_model.to(DEVICE)

    print("初始父网络残差块数量：", len(parent_model.residual_blocks))

    parent_model, result = train_candidate(
        model=parent_model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=DEVICE,
        candidate_name="initial_parent_c64",
        checkpoint_dir=args.checkpoint_dir
    )

    result_dir = Path(args.checkpoint_dir).parent / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    result["seed"] = args.seed
    result["config"] = {
        "epochs": args.epochs,
        "lr": args.lr,
        "resnet_checkpoint": args.resnet_checkpoint
    }
    result_path = result_dir / f"initial_parent_seed_{args.seed}_results.json"
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\n========== 初始父网络训练完成 ==========")
    print("最佳 Epoch：", result["best_epoch"])
    print("最佳验证准确率：", result["best_val_accuracy"])
    print("最佳权重：", result["checkpoint_path"])
    print("结果日志：", result_path)


if __name__ == "__main__":
    main()
