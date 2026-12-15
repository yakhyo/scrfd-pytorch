# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Conv2dNormActivation(nn.Sequential):
    """Convolutional block, consists of nn.Conv2d, nn.BatchNorm2d, nn.ReLU"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            stride: int = 1,
            padding: Optional[int] = None,
            groups: int = 1,
            norm_layer: Optional[Callable[..., torch.nn.Module]] = torch.nn.BatchNorm2d,
            activation_layer: Optional[Callable[..., torch.nn.Module]] = torch.nn.ReLU,
            inplace: bool = True,
            bias: bool = False,
    ) -> None:

        if padding is None:
            padding = (kernel_size - 1) // 2

        layers: List[nn.Module] = [
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=bias,
            )
        ]
        if norm_layer is not None:
            layers.append(norm_layer(out_channels))

        if activation_layer is not None:
            layers.append(activation_layer(inplace=inplace))
        super().__init__(*layers)


class DepthWiseSeparableConv2d(nn.Sequential):
    """DepthWise Separable Convolutional with Depthwise and Pointwise layers followed by nn.BatchNorm2d and nn.ReLU"""

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            stride: int = 1,
            norm_layer: Optional[Callable[..., torch.nn.Module]] = None
    ) -> None:

        if stride not in [1, 2]:
            raise ValueError(f"stride should be 1 or 2 instead of {stride}")

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        layers: List[nn.Module] = [
            Conv2dNormActivation(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                groups=in_channels,
                norm_layer=norm_layer
            ),  # Depthwise
            Conv2dNormActivation(in_channels, out_channels, kernel_size=1, norm_layer=norm_layer)  # Pointwise
        ]

        super().__init__(*layers)


class PAFPN(nn.Module):
    """
    PAFPN (Path Aggregation Feature Pyramid Network): an FPN top-down path followed by a bottom-up path.
    As in SCRFD, all convolutions have a bias and no normalization or activation.
    """

    def __init__(self, in_channels_list: List[int], out_channels: int) -> None:
        """
        Initializes the PAFPN module.

        Args:
            in_channels_list (list of int): List of input channel sizes for each pyramid level.
            out_channels (int): Number of output channels for the feature pyramid.
        """
        super().__init__()
        # 1x1 lateral convolutions
        self.lateral1 = nn.Conv2d(in_channels_list[0], out_channels, kernel_size=1)
        self.lateral2 = nn.Conv2d(in_channels_list[1], out_channels, kernel_size=1)
        self.lateral3 = nn.Conv2d(in_channels_list[2], out_channels, kernel_size=1)

        # 3x3 convolutions after the top-down path
        self.fpn1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.fpn2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.fpn3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # bottom-up path: 3x3 stride 2 downsampling, then 3x3 convolutions
        self.downsample1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.downsample2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.pafpn2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.pafpn3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, inputs) -> List[Tensor]:
        """
        Forward pass of the PAFPN module.

        Args:
            inputs (dict or list): Input feature maps from different levels of the pyramid.

        Returns:
            list: Output feature maps at strides 8, 16 and 32.
        """
        inputs = list(inputs.values())

        # Apply lateral layers to each feature map
        lateral1 = self.lateral1(inputs[0])
        lateral2 = self.lateral2(inputs[1])
        lateral3 = self.lateral3(inputs[2])

        # Top-down path: upsample and add
        lateral2 = lateral2 + F.interpolate(lateral3, size=lateral2.shape[2:], mode="nearest")
        lateral1 = lateral1 + F.interpolate(lateral2, size=lateral1.shape[2:], mode="nearest")

        output1 = self.fpn1(lateral1)
        output2 = self.fpn2(lateral2)
        output3 = self.fpn3(lateral3)

        # Bottom-up path: downsample and add
        output2 = output2 + self.downsample1(output1)
        output3 = output3 + self.downsample2(output2)

        output2 = self.pafpn2(output2)
        output3 = self.pafpn3(output3)

        return [output1, output2, output3]
