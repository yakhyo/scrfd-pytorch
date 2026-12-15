# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import builtins
import os

import cv2
import numpy as np
import torch
import torch.distributed as dist


def preprocess_image(image, image_size=640):
    """
    Resize the long side to image_size, normalize, and pad to image_size x image_size, as the official test pipeline.

    Args:
        image (ndarray): BGR image, shape: [height, width, 3]
        image_size (int): Side of the square model input, a multiple of 32.

    Returns:
        image (ndarray): Model input, shape: [1, 3, image_size, image_size]
        resized_size (tuple): (width, height) of the resized image inside the padded input
    """
    img_height, img_width, _ = image.shape

    # resize so the long side is image_size, keeping the aspect ratio
    resize_factor = image_size / max(img_height, img_width)
    new_width = int(img_width * resize_factor + 0.5)
    new_height = int(img_height * resize_factor + 0.5)
    image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

    # normalize image: BGR -> RGB, (x - 127.5) / 128
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = (np.float32(image) - 127.5) / 128.0

    # pad bottom and right to image_size x image_size
    padded = np.zeros((image_size, image_size, 3), dtype=np.float32)
    padded[:new_height, :new_width] = image

    image = np.ascontiguousarray(padded.transpose(2, 0, 1)[np.newaxis])  # HWC -> 1CHW
    return image, (new_width, new_height)


def draw_detections(original_image, detections, vis_threshold):
    """
    Draws bounding boxes and landmarks on the image based on multiple detections.

    Args:
        original_image (ndarray): The image on which to draw detections.
        detections (ndarray): Array of detected bounding boxes and landmarks.
        vis_threshold (float): The confidence threshold for displaying detections.
    """

    # Colors for visualization
    LANDMARK_COLORS = [
        (0, 0, 255),    # Right eye (Red)
        (0, 255, 255),  # Left eye (Yellow)
        (255, 0, 255),  # Nose (Magenta)
        (0, 255, 0),    # Right mouth (Green)
        (255, 0, 0)     # Left mouth (Blue)
    ]
    BOX_COLOR = (0, 0, 255)
    TEXT_COLOR = (255, 255, 255)

    # Filter by confidence
    detections = detections[detections[:, 4] >= vis_threshold]

    print(f"#faces: {len(detections)}")

    # Slice arrays efficiently
    boxes = detections[:, 0:4].astype(np.int32)
    scores = detections[:, 4]
    landmarks = detections[:, 5:15].reshape(-1, 5, 2).astype(np.int32)

    for box, score, landmark in zip(boxes, scores, landmarks, strict=True):
        # Draw bounding box
        cv2.rectangle(original_image, (box[0], box[1]), (box[2], box[3]), BOX_COLOR, 2)

        # Draw confidence score
        text = f"{score:.2f}"
        cx, cy = box[0], box[1] + 12
        cv2.putText(original_image, text, (cx, cy), cv2.FONT_HERSHEY_DUPLEX, 0.5, TEXT_COLOR)

        # Draw landmarks
        for point, color in zip(landmark, LANDMARK_COLORS, strict=True):
            cv2.circle(original_image, point, 1, color, 4)


def init_distributed_mode(args):
    """
    Start the process group when launched with torchrun (it sets RANK, WORLD_SIZE and LOCAL_RANK), else fall back
    to a single process. Sets args.distributed, args.rank, args.world_size and args.local_rank.
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.local_rank = int(os.environ["LOCAL_RANK"])
        args.distributed = True
        torch.cuda.set_device(args.local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            device_id=torch.device("cuda", args.local_rank)
        )
    else:
        args.rank, args.world_size, args.local_rank, args.distributed = 0, 1, 0, False
    setup_for_distributed(args.rank == 0)


def setup_for_distributed(is_master):
    """Disables printing in every process but the first; print(..., force=True) still prints."""
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    builtins.print = print


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return not is_dist_avail_and_initialized() or dist.get_rank() == 0


def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)


def reduce_tensor(tensor):
    """Mean of a tensor over all GPUs (mmdet's reduce_mean); the tensor itself without distributed training."""
    if not is_dist_avail_and_initialized():
        return tensor
    tensor = tensor.clone()
    dist.all_reduce(tensor.div_(dist.get_world_size()), op=dist.ReduceOp.SUM)
    return tensor
