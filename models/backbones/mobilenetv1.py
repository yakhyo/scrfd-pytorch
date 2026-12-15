# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from typing import List

from torch import Tensor, nn

from models.common import Conv2dNormActivation, DepthWiseSeparableConv2d

__all__ = ["MobileNetV1"]


class MobileNetV1(nn.Module):
    def __init__(self, stage_planes: List[int], stage_blocks: List[int]) -> None:
        """
        MobileNetV1 with the stage widths and depths found by SCRFD's network search.

        Args:
            stage_planes (list of int): Output channels of the stem convolution, the stem depthwise block
                and the 4 stages (6 values).
            stage_blocks (list of int): Number of depthwise separable blocks in each of the 4 stages.
        """
        super().__init__()

        self.stem = nn.Sequential(
            Conv2dNormActivation(3, stage_planes[0], kernel_size=3, stride=2),
            DepthWiseSeparableConv2d(stage_planes[0], stage_planes[1], stride=1),
        )  # P / 2 -> 640 / 2 = 320
        self.stage1 = self._make_stage(stage_planes[1], stage_planes[2], stage_blocks[0])  # P / 4 -> 640 / 4 = 160
        self.stage2 = self._make_stage(stage_planes[2], stage_planes[3], stage_blocks[1])  # P / 8 -> 640 / 8 = 80
        self.stage3 = self._make_stage(stage_planes[3], stage_planes[4], stage_blocks[2])  # P / 16 -> 640 / 16 = 40
        self.stage4 = self._make_stage(stage_planes[4], stage_planes[5], stage_blocks[3])  # P / 32 -> 640 / 32 = 20

        # weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, num_blocks: int) -> nn.Sequential:
        """The first block halves the resolution, the rest keep it."""
        layers = [DepthWiseSeparableConv2d(in_channels, out_channels, stride=2)]
        for _ in range(num_blocks - 1):
            layers.append(DepthWiseSeparableConv2d(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x
