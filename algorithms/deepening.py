
import json
import gc
from pathlib import Path

import torch
import torch.nn as nn

from algorithms.candidate_manager import create_candidate
from train.train_candidate import train_candidate
from utils.train_utils import DEVICE, evaluate


def load_parent_model(model, checkpoint_path, device=DEVICE):
    """
    加载已经训练好的父网络权重。
    """

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"父网络权重不存在：{checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)

    print("父网络权重加载成功：", checkpoint_path)

    return model


def count_parameters(model):
    """
    统计模型参数量。
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def save_round_result(round_result, checkpoint_dir):
    """Persist all candidate metrics from one D-DNN search round."""
    result_dir = Path(checkpoint_dir) / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    seed_label = (
        f"seed_{round_result['seed']}"
        if round_result["seed"] is not None
        else "unseeded"
    )
    result_path = result_dir / (
        f"round_{round_result['round_index']}_{seed_label}_results.json"
    )
    round_result["result_path"] = str(result_path)
    result_path.write_text(
        json.dumps(round_result, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return result_path


def run_deepening_round(
    parent_model,
    train_loader,
    val_loader,
    candidate_block_counts=(1, 2, 3),
    epochs=5,
    lr=0.001,
    device=DEVICE,
    round_index=1,
    checkpoint_dir="experiments/deepening",
    backbone_lr=None,
    new_modules_lr=None,
    seed=None,
    round_seed=None
):
    """
    执行一轮 D-DNN 候选网络搜索。

    新增功能：
    1. 评估原父网络的验证集表现。
    2. 只有候选网络优于原父网络时才更新父网络。
    3. 逐个创建和训练候选网络，降低显存占用。
    4. 保存本轮真正选出的最优父网络。
    """

    if len(candidate_block_counts) == 0:
        raise ValueError("候选网络数量不能为 0")

    if any(count <= 0 for count in candidate_block_counts):
        raise ValueError("每个候选必须至少新增一个残差块")

    checkpoint_dir = Path(checkpoint_dir)

    candidate_checkpoint_dir = checkpoint_dir / "candidates"
    parent_checkpoint_dir = checkpoint_dir / "checkpoints"

    candidate_checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    parent_checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    parent_model = parent_model.to(device)

    parent_block_count = len(parent_model.residual_blocks)

    criterion = nn.CrossEntropyLoss()

    # 1. 评估原父网络
    parent_val_loss, parent_val_accuracy = evaluate(
        parent_model,
        val_loader,
        criterion,
        device
    )

    print("\n========== D-DNN 自动加深搜索 ==========")
    print("搜索轮次：", round_index)
    print("父网络残差块数量：", parent_block_count)
    print("候选网络数量：", len(candidate_block_counts))

    print("\n原父网络验证结果：")
    print(f"验证准确率：{parent_val_accuracy:.4%}")
    print(f"验证损失：{parent_val_loss:.4f}")

    # 2. 逐个创建和训练候选网络
    candidate_results = []

    best_candidate_model = None
    best_candidate_result = None

    for index, new_block_count in enumerate(candidate_block_counts):

        candidate_model = create_candidate(
            parent_model,
            num_new_blocks=new_block_count,
            device=device
        )

        candidate_name = (
            f"round_{round_index}_candidate_{index + 1}_"
            f"blocks_{parent_block_count + new_block_count}"
        )

        print("\n----------------------------------------")
        print("候选网络：", candidate_name)
        print("新增残差块：", new_block_count)
        print(
            "总残差块数量：",
            len(candidate_model.residual_blocks)
        )

        candidate_model, train_result = train_candidate(
            model=candidate_model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            lr=lr,
            device=device,
            candidate_name=candidate_name,
            checkpoint_dir=candidate_checkpoint_dir,
            backbone_lr=backbone_lr,
            new_modules_lr=new_modules_lr
        )

        candidate_result = {
            "candidate_name": candidate_name,
            "new_blocks": new_block_count,
            "total_blocks": len(candidate_model.residual_blocks),
            "best_epoch": train_result["best_epoch"],
            "best_val_accuracy": train_result["best_val_accuracy"],
            "best_val_loss": train_result["best_val_loss"],
            "parameters": count_parameters(candidate_model),
            "checkpoint_path": train_result["checkpoint_path"],
            "history": train_result["history"]
        }

        candidate_results.append(candidate_result)

        # 3. 更新当前最优候选
        if (
            best_candidate_result is None
            or candidate_result["best_val_accuracy"]
            > best_candidate_result["best_val_accuracy"]
            or (
                candidate_result["best_val_accuracy"]
                == best_candidate_result["best_val_accuracy"]
                and candidate_result["best_val_loss"]
                < best_candidate_result["best_val_loss"]
            )
        ):

            best_candidate_model = candidate_model.cpu()
            best_candidate_result = candidate_result

        # 释放当前候选网络
        del candidate_model

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. 比较原父网络与最优候选网络
    candidate_is_better = (
        best_candidate_result["best_val_accuracy"]
        > parent_val_accuracy
        or (
            best_candidate_result["best_val_accuracy"]
            == parent_val_accuracy
            and best_candidate_result["best_val_loss"]
            < parent_val_loss
        )
    )

    if candidate_is_better:

        best_model = best_candidate_model.to(device)

        selected_name = best_candidate_result["candidate_name"]
        selected_accuracy = best_candidate_result["best_val_accuracy"]
        selected_loss = best_candidate_result["best_val_loss"]

        improved = True

        print("\n候选网络优于原父网络，接受加深结果。")

    else:

        best_model = parent_model

        selected_name = "original_parent"
        selected_accuracy = parent_val_accuracy
        selected_loss = parent_val_loss

        improved = False

        print("\n候选网络均未优于原父网络，保留原父网络。")

    # 5. 保存最终父网络
    parent_checkpoint_path = (
        parent_checkpoint_dir /
        f"parent_after_round_{round_index}.pth"
    )

    torch.save(
        {
            key: value.detach().cpu()
            for key, value in best_model.state_dict().items()
        },
        parent_checkpoint_path
    )

    round_result = {
        "round_index": round_index,
        "seed": seed,
        "round_seed": round_seed,
        "config": {
            "candidate_block_counts": list(candidate_block_counts),
            "epochs": epochs,
            "lr": lr,
            "backbone_lr": backbone_lr,
            "new_modules_lr": new_modules_lr
        },
        "parent_blocks_before": parent_block_count,
        "parent_blocks_after": len(best_model.residual_blocks),
        "parent_val_accuracy": parent_val_accuracy,
        "parent_val_loss": parent_val_loss,
        "candidate_results": candidate_results,
        "best_candidate": best_candidate_result["candidate_name"],
        "selected_model": selected_name,
        "improved": improved,
        "best_val_accuracy": selected_accuracy,
        "best_val_loss": selected_loss,
        "parent_checkpoint_path": str(parent_checkpoint_path)
    }
    result_path = save_round_result(round_result, checkpoint_dir)

    # 6. 输出本轮结果
    print("\n========== 本轮候选网络比较 ==========")

    for result in candidate_results:

        print(
            f"{result['candidate_name']} | "
            f"残差块：{result['total_blocks']} | "
            f"验证准确率：{result['best_val_accuracy']:.4%} | "
            f"验证损失：{result['best_val_loss']:.4f} | "
            f"参数量：{result['parameters']:,}"
        )

    print("\n========== 本轮搜索完成 ==========")
    print("原父网络验证准确率：", f"{parent_val_accuracy:.4%}")
    print("最优候选：", best_candidate_result["candidate_name"])
    print("最终选择：", selected_name)
    print("是否接受加深：", improved)
    print("最终验证准确率：", f"{selected_accuracy:.4%}")
    print("最终残差块数量：", len(best_model.residual_blocks))
    print("新父网络权重：", parent_checkpoint_path)
    print("本轮结果日志：", result_path)

    return best_model, round_result
