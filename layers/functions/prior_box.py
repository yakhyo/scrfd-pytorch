# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import math
from itertools import product
from typing import Tuple

import torch


class PriorBox:
    def __init__(self, cfg: dict, image_size: Tuple[int, int]) -> None:
        super().__init__()
        self.image_size = image_size
        self.steps = cfg['steps']
        self.min_sizes = cfg['min_sizes']
        self.feature_maps = [[
            math.ceil(self.image_size[0]/step), math.ceil(self.image_size[1]/step)] for step in self.steps
        ]

    def generate_anchors(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate square anchors in the order of the model outputs: level, row, column, anchor.

        Anchor centers sit on the grid points (x * step, y * step), as in the official mmdet AnchorGenerator.

        Returns:
            anchors (tensor): Anchors (cx, cy, w, h) in pixels, shape: [num_anchors, 4]
            strides (tensor): Stride of each anchor, shape: [num_anchors]
        """
        anchors = []
        strides = []
        for k, (map_height, map_width) in enumerate(self.feature_maps):
            step = self.steps[k]
            for i, j in product(range(map_height), range(map_width)):
                for min_size in self.min_sizes[k]:
                    anchors += [j * step, i * step, min_size, min_size]
                    strides.append(step)

        # back to torch land
        anchors = torch.Tensor(anchors).view(-1, 4)
        strides = torch.Tensor(strides)
        return anchors, strides
