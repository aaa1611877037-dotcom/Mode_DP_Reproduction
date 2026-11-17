import torch
import torch.nn as nn
from torchvision import models

from models.residual_block import ResidualBlock


class DynamicResNet50(nn.Module):
    """
    ResNet50 + 动态残差块

    当前版本：
    1. 保留完整 ResNet50 特征提取主干；
    2. 将 2048 通道压缩到指定通道数；
    3. 支持动态增加残差块；
    4. 输出六分类结果。
    """

    def __init__(
        self,
        num_classes=6,
        channels=32,
        num_residual_blocks=0
    ):
        super().__init__()

        # ResNet50 主干网络
        self.backbone = models.resnet50(weights=None)

        # 保留 ResNet50 原有特征提取部分
        self.backbone.fc = nn.Identity()

        # 通道适配：2048 -> channels
        self.channel_adapter = nn.Sequential(
            nn.Conv2d(
                in_channels=2048,
                out_channels=channels,
                kernel_size=1,
                stride=1,
                bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

        self.channels = channels

        # 动态残差块集合
        self.residual_blocks = nn.ModuleList()

        # 按指定数量初始化残差块
        for _ in range(num_residual_blocks):
            self.add_residual_block()

        # 分类层
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels, num_classes)

    def add_residual_block(self):
        """
        动态增加残差块，并确保新模块与模型处于相同设备。
        """
        block = ResidualBlock(
            in_channels=self.channels,
            out_channels=self.channels,
            stride=1
        )

        reference_param = next(self.parameters())

        block = block.to(
            device=reference_param.device,
            dtype=reference_param.dtype
        )

        self.residual_blocks.append(block)

    def forward(self, x):
        # ResNet50 特征提取
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        # 通道适配
        x = self.channel_adapter(x)

        # 依次执行残差块
        for block in self.residual_blocks:
            x = block(x)

        # 分类
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x