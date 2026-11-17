import copy

import torch


def create_candidate(
    parent_model,
    num_new_blocks=1,
    device=None
):
    """
    基于父网络创建独立候选网络。

    参数：
        parent_model: 当前父网络
        num_new_blocks: 新增残差块数量
        device: 候选网络运行设备

    返回：
        candidate_model: 独立候选网络
    """

    if num_new_blocks < 0:
        raise ValueError("新增残差块数量不能小于 0")

    # 深拷贝父网络，继承已有权重和结构
    candidate_model = copy.deepcopy(parent_model)

    # 为候选网络增加新的残差块
    for _ in range(num_new_blocks):
        candidate_model.add_residual_block()

    # 指定运行设备
    if device is not None:
        candidate_model = candidate_model.to(device)

    return candidate_model


def create_candidates(
    parent_model,
    candidate_block_counts,
    device=None
):
    """
    根据同一个父网络生成多个独立候选网络。

    candidate_block_counts 示例：
        [1, 2, 3]

    表示分别增加 1、2、3 个残差块。
    """

    candidates = []

    for block_count in candidate_block_counts:

        candidate_model = create_candidate(
            parent_model=parent_model,
            num_new_blocks=block_count,
            device=device
        )

        candidates.append({
            "num_new_blocks": block_count,
            "model": candidate_model
        })

    return candidates