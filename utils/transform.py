# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

"""Training augmentation of the official SCRFD: RandomSquareCrop, Resize, RandomFlip, PhotoMetricDistortion."""
import cv2
import numpy as np

CROP_CHOICE = [0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

# landmark order after a horizontal flip: left and right eyes, nose, left and right mouth corners swap sides
FLIP_ORDER = [1, 0, 2, 4, 3]


def _crop(image, targets, crop_choice, clip_border):
    """Random square crop of crop_choice times the short side, gray (128) outside the image; keeps faces whose
    center is inside the crop."""
    height, width, _ = image.shape
    boxes = targets[:, :4]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2

    while True:
        scale = np.random.choice(crop_choice)
        for _ in range(250):
            size = int(scale * min(width, height))

            # top-left corner: inside the image for small crops, outside (negative) for crops larger than the image
            if width == size:
                left = 0
            elif width > size:
                left = np.random.randint(0, width - size)
            else:
                left = np.random.randint(width - size, 0)
            if height == size:
                top = 0
            elif height > size:
                top = np.random.randint(0, height - size)
            else:
                top = np.random.randint(height - size, 0)
            roi = np.array((left, top, left + size, top + size))

            # keep faces whose center is inside the crop
            mask = np.logical_and(roi[:2] < centers, centers < roi[2:]).all(axis=1)
            if not mask.any():
                continue

            targets_t = targets[mask].copy()
            boxes_t = targets_t[:, :4]
            landmarks_t = targets_t[:, 4:14].reshape(-1, 5, 2)
            if clip_border:
                boxes_t[:, 2:] = boxes_t[:, 2:].clip(max=roi[2:])
                boxes_t[:, :2] = boxes_t[:, :2].clip(min=roi[:2])
                landmarks_t[:] = landmarks_t.clip(min=roi[:2], max=roi[2:])
            boxes_t -= np.tile(roi[:2], 2)
            landmarks_t -= roi[:2]
            targets_t[:, 4:14] = landmarks_t.reshape(-1, 10)

            # copy the part of the image inside the crop, gray elsewhere
            image_t = np.full((size, size, 3), 128, dtype=image.dtype)
            src_x1, src_y1 = max(0, left), max(0, top)
            src_x2, src_y2 = min(width, left + size), min(height, top + size)
            dst_x1, dst_y1 = max(0, -left), max(0, -top)
            image_t[dst_y1:dst_y1 + src_y2 - src_y1, dst_x1:dst_x1 + src_x2 - src_x1] = image[src_y1:src_y2, src_x1:src_x2]

            return image_t, targets_t


def _resize(image, targets, image_size, clip_border):
    """Resize to image_size x image_size (the crop is square, so the aspect ratio is kept)."""
    height, width, _ = image.shape
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)

    targets = targets.copy()
    targets[:, 0:14:2] *= image_size / width  # x of boxes and landmarks
    targets[:, 1:14:2] *= image_size / height  # y of boxes and landmarks
    if clip_border:
        targets[:, :14] = targets[:, :14].clip(0, image_size)
    return image, targets


def _mirror(image, targets):
    """Random horizontal flip with probability 0.5; landmarks swap left and right."""
    if np.random.rand() >= 0.5:
        return image, targets

    _, width, _ = image.shape
    image = image[:, ::-1]

    targets = targets.copy()
    x1 = targets[:, 0].copy()
    targets[:, 0] = width - targets[:, 2]
    targets[:, 2] = width - x1

    landmarks = targets[:, 4:14].reshape(-1, 5, 2)[:, FLIP_ORDER]
    landmarks[:, :, 0] = width - landmarks[:, :, 0]
    targets[:, 4:14] = landmarks.reshape(-1, 10)
    return image, targets


def _distort(image, brightness_delta=32, contrast_range=(0.5, 1.5), saturation_range=(0.5, 1.5), hue_delta=18):
    """Random brightness, contrast, saturation, hue and channel order of a float32 BGR image."""
    image = image.copy()

    # random brightness
    if np.random.randint(2):
        image += np.random.uniform(-brightness_delta, brightness_delta)

    # random contrast, first (mode 1) or last (mode 0)
    mode = np.random.randint(2)
    if mode == 1 and np.random.randint(2):
        image *= np.random.uniform(*contrast_range)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # random saturation
    if np.random.randint(2):
        image[..., 1] *= np.random.uniform(*saturation_range)

    # random hue
    if np.random.randint(2):
        image[..., 0] += np.random.uniform(-hue_delta, hue_delta)
        image[..., 0][image[..., 0] > 360] -= 360
        image[..., 0][image[..., 0] < 0] += 360

    image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)

    if mode == 0 and np.random.randint(2):
        image *= np.random.uniform(*contrast_range)

    # random channel order
    if np.random.randint(2):
        image = image[..., np.random.permutation(3)]

    return image


class Augmentation:
    def __init__(self, image_size=640, crop_choice=CROP_CHOICE, clip_border=True, rgb_mean=127.5, rgb_std=128.0):
        self.image_size = image_size
        self.crop_choice = crop_choice
        self.clip_border = clip_border
        self.rgb_mean = rgb_mean
        self.rgb_std = rgb_std

    def __call__(self, image, targets):
        assert targets.shape[0] > 0, "this image has no labels"

        image = image.astype(np.float32)
        image, targets = _crop(image, targets, self.crop_choice, self.clip_border)
        image, targets = _resize(image, targets, self.image_size, self.clip_border)
        image, targets = _mirror(image, targets)
        image = _distort(np.ascontiguousarray(image))

        # normalize image: BGR -> RGB, (x - 127.5) / 128
        image = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_BGR2RGB)
        image = (image - self.rgb_mean) / self.rgb_std

        image = image.transpose(2, 0, 1)  # HWC -> CHW
        return np.ascontiguousarray(image, dtype=np.float32), targets
