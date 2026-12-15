# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

from typing import List, Tuple

import torch
import torchvision.models._utils as _utils
from torch import Tensor, nn

from models.backbones import MobileNetV1, ResNet
from models.common import PAFPN, Conv2dNormActivation, DepthWiseSeparableConv2d


def build_backbone(cfg: dict) -> nn.Module:
    """
    Builds the backbone of the SCRFD model based on configuration.

    Args:
        cfg (dict): Configuration with the backbone name and its searched stage widths and depths.

    Returns:
        nn.Module: The chosen backbone network.
    """
    backbone_map = {
        'mobilenetv1': lambda: MobileNetV1(cfg['stage_planes'], cfg['stage_blocks']),
        'resnet': lambda: ResNet(cfg['stem_channels'], cfg['stage_planes'], cfg['stage_blocks']),
    }

    if cfg['backbone'] not in backbone_map:
        raise ValueError(f"Unsupported backbone name: {cfg['backbone']}")

    return backbone_map[cfg['backbone']]()


class ClassHead(nn.Module):
    def __init__(self, in_channels: int = 64, num_anchors: int = 2, fpn_num: int = 3) -> None:
        super().__init__()
        self.class_head = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_anchors * 1,
                kernel_size=(3, 3),
                stride=1,
                padding=1
            )
            for _ in range(fpn_num)
        ])

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for feature, layer in zip(x, self.class_head, strict=True):
            outputs.append(layer(feature).permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 1) for out in outputs], dim=1)
        return outputs


class BboxHead(nn.Module):
    def __init__(self, in_channels: int = 64, num_anchors: int = 2, fpn_num: int = 3, use_scale: bool = False) -> None:
        super().__init__()
        self.bbox_head = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_anchors * 4,
                kernel_size=(3, 3),
                stride=1,
                padding=1
            )
            for _ in range(fpn_num)
        ])
        # learnable scale of the box regression per level (official Scale, scale_mode=2)
        self.scales = nn.Parameter(torch.ones(fpn_num)) if use_scale else None

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for level, (feature, layer) in enumerate(zip(x, self.bbox_head, strict=True)):
            out = layer(feature)
            if self.scales is not None:
                out = out * self.scales[level]
            outputs.append(out.permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 4) for out in outputs], dim=1)
        return outputs


class LandmarkHead(nn.Module):
    def __init__(self, in_channels: int = 64, num_anchors: int = 2, fpn_num: int = 3) -> None:
        super().__init__()
        self.landmark_head = nn.ModuleList([
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=num_anchors * 10,
                kernel_size=(3, 3),
                stride=1,
                padding=1
            )
            for _ in range(fpn_num)
        ])

    def forward(self, x: List[Tensor]) -> Tensor:
        outputs = []
        for feature, layer in zip(x, self.landmark_head, strict=True):
            outputs.append(layer(feature).permute(0, 2, 3, 1).contiguous())

        outputs = torch.cat([out.view(out.shape[0], -1, 10) for out in outputs], dim=1)
        return outputs


def conv_tower(in_channels: int, out_channels: int, stacked_convs: int, dw_conv: bool = True) -> nn.Sequential:
    """Stacked convolutions shared by the class, box and landmark outputs of one level: depthwise separable
    (dw_conv) or 3x3 convolutions, each followed by BatchNorm and ReLU."""
    layers = []
    for i in range(stacked_convs):
        channels = in_channels if i == 0 else out_channels
        if dw_conv:
            layers.append(DepthWiseSeparableConv2d(channels, out_channels))
        else:
            layers.append(Conv2dNormActivation(channels, out_channels, kernel_size=3))
    return nn.Sequential(*layers)


class SCRFD(nn.Module):
    def __init__(self, cfg: dict = None) -> None:
        """
        SCRFD model constructor.

        Args:
            cfg (dict): A configuration dictionary containing model parameters.
        """
        super().__init__()
        backbone = build_backbone(cfg)
        self.fx = _utils.IntermediateLayerGetter(backbone, cfg['return_layers'])  # feature extraction

        num_anchors = len(cfg['min_sizes'][0])
        out_channels = cfg['out_channel']
        feat_channels = cfg['feat_channel']
        stacked_convs = cfg['stacked_convs']

        self.fpn = PAFPN(cfg['in_channels'], out_channels)

        # one conv tower per pyramid level
        self.tower1 = conv_tower(out_channels, feat_channels, stacked_convs, cfg['dw_conv'])
        self.tower2 = conv_tower(out_channels, feat_channels, stacked_convs, cfg['dw_conv'])
        self.tower3 = conv_tower(out_channels, feat_channels, stacked_convs, cfg['dw_conv'])

        self.class_head = ClassHead(in_channels=feat_channels, num_anchors=num_anchors, fpn_num=3)
        self.bbox_head = BboxHead(
            in_channels=feat_channels,
            num_anchors=num_anchors,
            fpn_num=3,
            use_scale=cfg['use_scale']
        )
        self.landmark_head = LandmarkHead(in_channels=feat_channels, num_anchors=num_anchors, fpn_num=3)

        self._init_weights()

    def _init_weights(self) -> None:
        """Weight initialization of the official SCRFD neck (xavier) and head (normal, std 0.01)."""
        for m in self.fpn.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

        heads = [self.tower1, self.tower2, self.tower3, self.class_head, self.bbox_head, self.landmark_head]
        for head in heads:
            for m in head.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, std=0.01)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # initial face probability 0.01: sigmoid(-4.595) = 0.01
        for m in self.class_head.class_head:
            nn.init.constant_(m.bias, -4.595)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Returns, for all anchors of all levels:
            bbox_regressions: distances from the anchor center to the left, top, right, bottom box edges,
                in units of the anchor's stride, shape: [batch, num_anchors, 4]
            classifications: face logits (training) or probabilities (eval), shape: [batch, num_anchors, 1]
            landmark_regressions: offsets of the 5 landmarks from the anchor center, in units of the anchor's
                stride, shape: [batch, num_anchors, 10]
        """
        out = self.fx(x)
        fpn = self.fpn(out)

        # conv tower per level
        feature1 = self.tower1(fpn[0])
        feature2 = self.tower2(fpn[1])
        feature3 = self.tower3(fpn[2])

        features = [feature1, feature2, feature3]

        classifications = self.class_head(features)
        bbox_regressions = self.bbox_head(features)
        landmark_regressions = self.landmark_head(features)

        if self.training:
            output = (bbox_regressions, classifications, landmark_regressions)
        else:
            output = (bbox_regressions, classifications.sigmoid(), landmark_regressions)
        return output
