# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import numpy as np
import torch


def decode(loc, priors, strides):
    """
    Decode box predictions: distances from the anchor center to the left, top, right and bottom box edges,
    in units of the anchor's stride.

    Args:
        loc (tensor): Box predictions, shape: [num_priors, 4]
        priors (tensor): Anchors (cx, cy, w, h) in pixels, shape: [num_priors, 4]
        strides (tensor): Stride of each anchor, shape: [num_priors]

    Returns:
        tensor: Decoded boxes (x1, y1, x2, y2) in pixels, shape: [num_priors, 4]
    """
    distances = loc * strides.view(-1, 1)

    boxes = torch.empty_like(loc)
    boxes[:, :2] = priors[:, :2] - distances[:, :2]  # xmin, ymin
    boxes[:, 2:] = priors[:, :2] + distances[:, 2:]  # xmax, ymax

    return boxes


def decode_landmarks(predictions, priors, strides):
    """
    Decode landmark predictions: offsets from the anchor center, in units of the anchor's stride.

    Args:
        predictions (tensor): Landmark predictions, shape: [num_priors, 10]
        priors (tensor): Anchors (cx, cy, w, h) in pixels, shape: [num_priors, 4]
        strides (tensor): Stride of each anchor, shape: [num_priors]

    Returns:
        landmarks (tensor): Decoded landmarks (x1, y1, ..., x5, y5) in pixels, shape: [num_priors, 10]
    """

    # Reshape predictions to [num_priors, 5, 2] to handle each pair (x, y)
    predictions = predictions.view(predictions.size(0), 5, 2)

    landmarks = priors[:, :2].unsqueeze(1) + predictions * strides.view(-1, 1, 1)

    # Flatten back to [num_priors, 10]
    landmarks = landmarks.view(landmarks.size(0), -1)

    return landmarks


def nms(dets, threshold):
    """
    Apply Non-Maximum Suppression (NMS) to reduce overlapping bounding boxes based on a threshold.

    Box areas are (x2 - x1) * (y2 - y1), without the +1 of older implementations, as in the official
    SCRFD (mmcv) and torchvision NMS.

    Args:
        dets (numpy.ndarray): Array of detections with each row as [x1, y1, x2, y2, score].
        threshold (float): IoU threshold for suppression.

    Returns:
        list: Indices of bounding boxes retained after suppression.
    """
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        with np.errstate(divide='ignore', invalid='ignore'):
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

        # suppress boxes that overlap more than the threshold; as in mmcv, two zero-area boxes (IoU 0 / 0 = NaN)
        # do not suppress each other
        inds = np.where(~(ovr > threshold))[0]
        order = order[inds + 1]

    return keep


def box_iou(boxes1, boxes2, eps=1e-6):
    """
    IoU of every box in boxes1 with every box in boxes2, as mmdet's bbox_overlaps (union clamped to eps).

    Args:
        boxes1 (tensor): Boxes (x1, y1, x2, y2), shape: [N, 4]
        boxes2 (tensor): Boxes (x1, y1, x2, y2), shape: [M, 4]

    Returns:
        tensor: IoU, shape: [N, M]
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[..., 0] * wh[..., 1]

    union = (area1[:, None] + area2[None, :] - overlap).clamp(min=eps)
    return overlap / union


def atss_assign(anchors, num_level_anchors, truths, topk=9):
    """
    Adaptive Training Sample Selection (ATSS), as the official SCRFD ATSSAssigner (mode 0).

    Args:
        anchors (tensor): Anchors (x1, y1, x2, y2) of all levels, shape: [num_anchors, 4]
        num_level_anchors (list[int]): Number of anchors of each level, in the order of anchors
        truths (tensor): Ground truth boxes (x1, y1, x2, y2), shape: [num_truths, 4]
        topk (int): Number of candidates per level for each ground truth

    Returns:
        tensor: Index of the ground truth assigned to each anchor, -1 for background, shape: [num_anchors]
    """
    INF = 100000000
    num_truths, num_anchors = truths.size(0), anchors.size(0)
    assigned = torch.full((num_anchors,), -1, dtype=torch.long, device=anchors.device)
    if num_truths == 0:
        return assigned

    overlaps = box_iou(anchors, truths)  # [num_anchors, num_truths]

    # distances between anchor centers and ground truth centers
    truth_centers = (truths[:, :2] + truths[:, 2:]) / 2.0
    anchor_centers = (anchors[:, :2] + anchors[:, 2:]) / 2.0
    distances = (anchor_centers[:, None, :] - truth_centers[None, :, :]).pow(2).sum(-1).sqrt()

    # on each level, the topk anchors closest to each ground truth center are candidates
    candidate_idxs = []
    start_idx = 0
    for level_anchors in num_level_anchors:
        end_idx = start_idx + level_anchors
        _, topk_idxs = distances[start_idx:end_idx].topk(min(topk, level_anchors), dim=0, largest=False)
        candidate_idxs.append(topk_idxs + start_idx)
        start_idx = end_idx
    candidate_idxs = torch.cat(candidate_idxs, dim=0)  # [num_levels * topk, num_truths]

    # IoU threshold of each ground truth: mean + std of its candidates' IoU
    truth_idxs = torch.arange(num_truths, device=anchors.device).expand_as(candidate_idxs)
    candidate_overlaps = overlaps[candidate_idxs, truth_idxs]
    thresholds = candidate_overlaps.mean(0) + candidate_overlaps.std(0)
    is_pos = candidate_overlaps >= thresholds[None, :]

    # the candidate's center must be inside the ground truth: its distance to the nearest side, divided by the
    # square root of the ground truth area, above 0.001
    candidate_cx = anchor_centers[candidate_idxs, 0]
    candidate_cy = anchor_centers[candidate_idxs, 1]
    dist_min = torch.stack([
        candidate_cx - truths[:, 0],
        candidate_cy - truths[:, 1],
        truths[:, 2] - candidate_cx,
        truths[:, 3] - candidate_cy,
    ], dim=1).min(dim=1)[0]
    truth_size = ((truths[:, 2] - truths[:, 0]) * (truths[:, 3] - truths[:, 1])).clamp(min=1e-4).sqrt()
    is_pos = is_pos & (dist_min / truth_size > 0.001)

    # an anchor that is positive for several ground truths goes to the one with the highest IoU
    overlaps_inf = torch.full_like(overlaps, -INF)
    pos_anchors, pos_truths = candidate_idxs[is_pos], truth_idxs[is_pos]
    overlaps_inf[pos_anchors, pos_truths] = overlaps[pos_anchors, pos_truths]
    max_overlaps, argmax_overlaps = overlaps_inf.max(dim=1)

    is_assigned = max_overlaps != -INF
    assigned[is_assigned] = argmax_overlaps[is_assigned]
    return assigned
