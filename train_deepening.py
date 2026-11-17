
import argparse

from models.dynamic_resnet50 import DynamicResNet50
from algorithms.deepening import (
    load_parent_model,
    run_deepening_round
)

from utils.train_utils import (
    DEVICE,
    get_dataloaders,
    set_seed
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one reproducible D-DNN deepening round."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base-seed",
        type=int,
        help="Seed identifying the complete experiment run; defaults to --seed."
    )
    parser.add_argument("--round-index", type=int, default=3)
    parser.add_argument("--parent-blocks", type=int, default=3)
    parser.add_argument(
        "--parent-checkpoint",
        default=(
            "experiments/deepening/checkpoints/"
            "parent_after_round_2.pth"
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="experiments/deepening"
    )
    parser.add_argument(
        "--candidate-block-counts",
        type=int,
        nargs="+",
        default=(1, 2, 3)
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--backbone-lr", type=float, default=0.0001)
    parser.add_argument("--new-modules-lr", type=float, default=0.001)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the parent checkpoint and print the run configuration."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_seed = args.base_seed if args.base_seed is not None else args.seed

    print("========== MODE-DP D-DNN 自动加深实验 ==========")
    print("实验基础种子：", base_seed)
    print("本轮训练种子：", args.seed)
    set_seed(args.seed)

    # 1. 加载训练集和验证集
    train_loader, val_loader = get_dataloaders(seed=args.seed)

    # 2. 创建初始父网络
    parent_model = DynamicResNet50(
        num_classes=6,
        channels=64,
        num_residual_blocks=args.parent_blocks
    )

    # 3. 加载已经训练好的初始父网络
    parent_model = load_parent_model(
        parent_model,
        args.parent_checkpoint,
        DEVICE
    )

    print("\n初始父网络信息：")
    print("通道数：", parent_model.channels)
    print("残差块数量：", len(parent_model.residual_blocks))

    if args.dry_run:
        print("\n配置检查完成；未启动候选训练。")
        return

    # 4. 执行一轮自动加深搜索
    best_model, round_result = run_deepening_round(
        parent_model=parent_model,
        train_loader=train_loader,
        val_loader=val_loader,
        candidate_block_counts=args.candidate_block_counts,
        epochs=args.epochs,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        new_modules_lr=args.new_modules_lr,
        device=DEVICE,
        round_index=args.round_index,
        checkpoint_dir=args.checkpoint_dir,
        seed=base_seed,
        round_seed=args.seed
    )

    print("\n========== 实验结果汇总 ==========")
    print("最优候选：", round_result["best_candidate"])
    print("最优验证准确率：", round_result["best_val_accuracy"])
    print("加深前残差块数量：", round_result["parent_blocks_before"])
    print("加深后残差块数量：", round_result["parent_blocks_after"])
    print("结果日志：", round_result["result_path"])

    print("\n========== D-DNN 第三轮实验结束 ==========")


if __name__ == "__main__":
    main()
