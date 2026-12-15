# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from typing import List, Optional

from torch import Tensor, nn

from models.common import Conv2dNormActivation

__all__ = ["ResNet"]


def conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution"""
    return nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        # Both self.conv1 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, stem_channels: int, stage_planes: List[int], stage_blocks: List[int]) -> None:
        """
        ResNet with the stage widths and depths found by SCRFD's network search (official ResNetV1e):
        a stem of three 3x3 convolutions followed by 2x2 max pooling, and shortcuts that downsample with
        average pooling before the 1x1 convolution.

        Args:
            stem_channels (int): Output channels of the stem.
            stage_planes (list of int): Output channels of the 4 stages.
            stage_blocks (list of int): Number of BasicBlocks in each of the 4 stages.
        """
        super().__init__()

        self.stem = nn.Sequential(
            Conv2dNormActivation(3, stem_channels // 2, kernel_size=3, stride=2),
            Conv2dNormActivation(stem_channels // 2, stem_channels // 2, kernel_size=3),
            Conv2dNormActivation(stem_channels // 2, stem_channels, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )  # P / 4 -> 640 / 4 = 160
        self.in_channels = stem_channels

        self.layer1 = self._make_layer(stage_planes[0], stage_blocks[0], stride=1)  # P / 4 -> 640 / 4 = 160
        self.layer2 = self._make_layer(stage_planes[1], stage_blocks[1], stride=2)  # P / 8 -> 640 / 8 = 80
        self.layer3 = self._make_layer(stage_planes[2], stage_blocks[2], stride=2)  # P / 16 -> 640 / 16 = 40
        self.layer4 = self._make_layer(stage_planes[3], stage_blocks[3], stride=2)  # P / 32 -> 640 / 32 = 20

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        # Zero-initialize the last BN in each residual branch, so that the residual branch starts with zeros,
        # and each residual block behaves like an identity
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def _make_layer(self, out_channels: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_channels != out_channels * BasicBlock.expansion:
            downsample = nn.Sequential(
                nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True, count_include_pad=False),
                conv1x1(self.in_channels, out_channels * BasicBlock.expansion),
                nn.BatchNorm2d(out_channels * BasicBlock.expansion),
            )

        layers = [BasicBlock(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * BasicBlock.expansion
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x
