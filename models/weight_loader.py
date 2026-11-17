import torch


def load_resnet50_backbone(
    dynamic_model,
    checkpoint_path
):
    """
    将训练好的 ResNet50 权重加载到 DynamicResNet50 主干。

    只加载 conv1、bn1、layer1～layer4。
    不加载原始 fc 分类层。
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint 格式错误，预期为 state_dict")

    # 获取 DynamicResNet50 主干的参数结构
    backbone_state = dynamic_model.backbone.state_dict()

    # 只保留动态网络主干中存在的参数
    filtered_state = {
        key: value
        for key, value in checkpoint.items()
        if key in backbone_state
    }

    # 检查是否存在缺失参数
    missing_keys = set(backbone_state.keys()) - set(filtered_state.keys())

    unexpected_keys = set(checkpoint.keys()) - set(backbone_state.keys())

    if missing_keys:
        raise RuntimeError(
            f"主干网络存在未加载参数：{sorted(missing_keys)}"
        )

    # 检查参数形状
    for key, value in filtered_state.items():

        if value.shape != backbone_state[key].shape:
            raise RuntimeError(
                f"参数形状不匹配：{key}，"
                f"checkpoint={value.shape}，"
                f"model={backbone_state[key].shape}"
            )

    # 严格加载主干参数
    dynamic_model.backbone.load_state_dict(
        filtered_state,
        strict=True
    )

    print("ResNet50 主干权重加载成功")
    print("成功加载参数数量：", len(filtered_state))
    print("未加载的原始参数：", sorted(unexpected_keys))

    return dynamic_model