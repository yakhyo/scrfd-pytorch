# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.box_utils import atss_assign
from utils.general import reduce_tensor


def distance2bbox(points, distances):
    """Boxes (x1, y1, x2, y2) from points and their distances to the left, top, right and bottom box edges."""
    return torch.cat([points - distances[:, :2], points + distances[:, 2:]], dim=1)


def aligned_iou(boxes1, boxes2, eps=1e-6):
    """IoU of each box in boxes1 with the box at the same index in boxes2, as mmdet's bbox_overlaps(is_aligned)."""
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, 0] * wh[:, 1]

    union = (area1 + area2 - overlap).clamp(min=eps)
    return overlap / union


def diou_loss(pred, target, eps=1e-7):
    """Distance-IoU loss, 1 - (IoU - squared center distance / squared diagonal of the enclosing box), per box."""
    # IoU
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, 0] * wh[:, 1]

    area_pred = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    area_target = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    ious = overlap / (area_pred + area_target - overlap + eps)

    # squared diagonal of the smallest enclosing box
    enclose_wh = (torch.max(pred[:, 2:], target[:, 2:]) - torch.min(pred[:, :2], target[:, :2])).clamp(min=0)
    c2 = enclose_wh[:, 0] ** 2 + enclose_wh[:, 1] ** 2 + eps

    # squared distance between the box centers
    rho2 = (((target[:, :2] + target[:, 2:]) - (pred[:, :2] + pred[:, 2:])) ** 2).sum(dim=1) / 4

    return 1 - (ious - rho2 / c2)


def quality_focal_loss(pred, target, beta=2.0):
    """
    Quality Focal Loss (Generalized Focal Loss, Li et al. 2020): binary cross entropy against a soft target,
    the IoU of the predicted box with its ground truth for positives and 0 for negatives, scaled by
    |target - sigmoid(pred)| ** beta.
    """
    scale_factor = (target - pred.sigmoid()).abs().pow(beta)
    return F.binary_cross_entropy_with_logits(pred, target, reduction='none') * scale_factor


class SCRFDLoss(nn.Module):
    """
    SCRFD loss, as the official SCRFDHead: ATSS assignment, Quality Focal Loss, DIoU and Smooth L1 landmark loss.

    Args:
        priors (tensor): Anchors (cx, cy, w, h) in pixels, shape: [num_priors, 4]
        strides (tensor): Stride of each anchor, shape: [num_priors]
        num_level_anchors (list[int]): Number of anchors of each pyramid level
        topk (int): ATSS candidates per level
        beta (float): QFL modulating factor
        bbox_weight (float): Weight of the DIoU loss
        landmark_weight (float): Weight of the landmark loss
        landmark_beta (float): Smooth L1 beta of the landmark loss
    """

    def __init__(
        self,
        priors,
        strides,
        num_level_anchors,
        topk=9,
        beta=2.0,
        bbox_weight=2.0,
        landmark_weight=0.1,
        landmark_beta=1.0 / 9.0
    ):
        super().__init__()
        self.anchors = torch.cat([priors[:, :2] - priors[:, 2:] / 2, priors[:, :2] + priors[:, 2:] / 2], dim=1)
        self.centers = priors[:, :2] / strides[:, None]  # anchor centers in stride units
        self.strides = strides
        self.num_level_anchors = num_level_anchors
        self.topk = topk
        self.beta = beta
        self.bbox_weight = bbox_weight
        self.landmark_weight = landmark_weight
        self.landmark_beta = landmark_beta

    def forward(self, predictions, ground_truth):
        """
        Args:
            predictions (tuple): Box predictions [batch, num_priors, 4], face logits [batch, num_priors, 1] and
                landmark predictions [batch, num_priors, 10], from the model in training mode.
            ground_truth (list[tensor]): One tensor per image of rows: x1, y1, x2, y2, 5 landmarks (x, y),
                landmark weight, in pixels.

        Returns:
            loss_cls, loss_bbox, loss_landm (tensors)
        """
        loc_preds, conf_preds, landmark_preds = predictions
        batch_size = loc_preds.size(0)
        conf_preds = conf_preds.squeeze(2).float()

        # assign ground truths to anchors, image by image
        pos_batch, pos_priors, matched = [], [], []
        num_total_pos = 0
        for idx in range(batch_size):
            truths = ground_truth[idx]
            assigned = atss_assign(self.anchors, self.num_level_anchors, truths[:, :4], self.topk)
            pos = torch.nonzero(assigned >= 0).squeeze(1)

            pos_batch.append(torch.full_like(pos, idx))
            pos_priors.append(pos)
            matched.append(truths[assigned[pos]])
            num_total_pos += max(pos.numel(), 1)

        pos_batch = torch.cat(pos_batch)
        pos_priors = torch.cat(pos_priors)
        matched = torch.cat(matched)

        # positive predictions and their targets, in units of the anchor's stride
        strides = self.strides[pos_priors, None]
        centers = self.centers[pos_priors]
        pred_boxes = distance2bbox(centers, loc_preds[pos_batch, pos_priors].float())
        target_boxes = matched[:, :4] / strides

        pred_landmarks = landmark_preds[pos_batch, pos_priors].float()
        target_landmarks = (matched[:, 4:14].view(-1, 5, 2) / strides[:, :, None] - centers[:, None, :]).view(-1, 10)

        # classification target: IoU of the predicted box with its ground truth for positives, 0 for the others
        conf_targets = torch.zeros_like(conf_preds)
        conf_targets[pos_batch, pos_priors] = aligned_iou(pred_boxes.detach(), target_boxes)

        # box and landmark losses are weighted by the predicted face score of each positive
        weights = conf_preds[pos_batch, pos_priors].detach().sigmoid()

        # normalizers averaged over GPUs (as official SCRFD), so N GPUs give the loss of one GPU with the whole batch
        num_total_pos = reduce_tensor(torch.tensor(float(num_total_pos), device=conf_preds.device)).clamp(min=1.0)
        avg_factor = reduce_tensor(weights.sum()).clamp(min=1e-6)

        # Classification Loss (Quality Focal Loss)
        loss_cls = quality_focal_loss(conf_preds, conf_targets, self.beta).sum() / num_total_pos

        # Box Loss (DIoU)
        loss_bbox = self.bbox_weight * (diou_loss(pred_boxes, target_boxes) * weights).sum() / avg_factor

        # Landmark Loss (Smooth L1), only for faces with landmarks
        landmark_weights = (matched[:, 14] * weights)[:, None]
        loss_landm = F.smooth_l1_loss(pred_landmarks, target_landmarks, reduction='none', beta=self.landmark_beta)
        loss_landm = self.landmark_weight * (loss_landm * landmark_weights).sum() / avg_factor

        return loss_cls, loss_bbox, loss_landm
