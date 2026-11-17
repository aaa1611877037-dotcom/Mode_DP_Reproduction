
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """
    两层卷积残差块

    结构：
        Conv2d -> BN -> ReLU
        Conv2d -> BN
        Shortcut
        Element-wise Add -> ReLU

    当输入和输出通道数不一致，或者步长不为 1 时，
    使用 1x1 卷积调整 Shortcut 的维度。
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        kernel_size=3
    ):
        super(ResidualBlock, self).__init__()

        padding = kernel_size // 2

        # 第一层卷积
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # 第二层卷积
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut 分支
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)

        return out
