# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import os

import cv2
import numpy as np
import torch
import torch.utils.data as data


class WiderFaceDetection(data.Dataset):
    """
    WIDER FACE in the RetinaFace format (root/label.txt, root/images/). Faces with a width or height <= 0 are
    dropped, which gives the official SCRFD labelv2.txt. Target rows: x1, y1, x2, y2, 5 landmarks, landmark weight.
    """

    def __init__(self, root: str, transform=None):
        self.root = root
        self.transform = transform
        self.image_paths = []
        self.words = []
        self._parse_labels(self.root)

    def _parse_labels(self, root):
        with open(os.path.join(root, 'label.txt'), 'r') as f:
            lines = f.read().splitlines()

        image_path, labels = None, []
        for line in lines + ['#']:  # the sentinel closes the last image
            if line.startswith('#'):
                if labels:
                    self.image_paths.append(image_path)
                    self.words.append(labels)
                image_path = os.path.join(root, 'images', line[2:])
                labels = []
            elif line:
                label = [float(x) for x in line.split()]
                if label[2] > 0 and label[3] > 0:
                    labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = cv2.imread(self.image_paths[index], cv2.IMREAD_COLOR)

        labels = np.array(self.words[index], dtype=np.float32)
        annotations = np.zeros((len(labels), 15), dtype=np.float32)

        # bbox
        annotations[:, 0:2] = labels[:, 0:2]  # x1, y1
        annotations[:, 2:4] = labels[:, 0:2] + labels[:, 2:4]  # x2, y2

        # landmarks: (x, y) of each of the 5 points, then a weight of 1 for faces with landmarks
        annotations[:, 4:14] = labels[:, 4:19].reshape(-1, 5, 3)[:, :, :2].reshape(-1, 10)
        annotations[:, 14] = (labels[:, 4] >= 0).astype(np.float32)

        if self.transform is not None:
            image, annotations = self.transform(image, annotations)

        return torch.from_numpy(image), annotations

    @staticmethod
    def collate_fn(batch):
        images = []
        targets = []
        # Iterate over each data sample in the batch
        for image, target in batch:
            images.append(image)
            targets.append(torch.from_numpy(target).float())

        return torch.stack(images, 0), targets
