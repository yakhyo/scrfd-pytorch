# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os
import time

import cv2
import numpy as np
import torch

from config import get_config
from layers import PriorBox
from models import SCRFD
from utils.box_utils import decode, nms
from utils.general import preprocess_image


def parse_arguments():
    parser = argparse.ArgumentParser(description='SCRFD Model WiderFace Dataset Evaluation Script')

    # Model settings
    parser.add_argument(
        '-w', '--weights',
        type=str,
        default='./weights/scrfd_500m_kps.pth',
        help='Path to the trained state_dict file'
    )
    parser.add_argument(
        '--network',
        type=str,
        default='scrfd_500m_kps',
        choices=['scrfd_500m_kps', 'scrfd_2.5g_kps', 'scrfd_10g_kps'],
        help='Model configuration'
    )

    # Evaluation settings (official SCRFD test settings)
    parser.add_argument(
        '--image-size',
        type=int,
        default=640,
        help='Resize the long side to this size, then pad to a square'
    )
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.02,
        help='Confidence threshold for detection'
    )
    parser.add_argument(
        '--nms-threshold',
        type=float,
        default=0.45,
        help='Non-Maximum Suppression (NMS) threshold'
    )

    # File paths
    parser.add_argument(
        '--save-folder',
        type=str,
        default='./widerface_evaluation/widerface_txt/',
        help='Directory to save the result text files'
    )
    parser.add_argument(
        '--dataset-folder',
        type=str,
        default='./data/widerface/val/images/',
        help='Path to the dataset folder'
    )

    return parser.parse_args()


@torch.no_grad()
def inference(model, image):
    model.eval()
    loc, conf, landmarks = model(image)

    loc = loc.squeeze(0)
    conf = conf.squeeze(0)
    landmarks = landmarks.squeeze(0)

    return loc, conf, landmarks


def write_widerface_txt(save_name, detections):
    """Write one image's detections (rows of x1, y1, x2, y2, score) in the WIDER FACE txt format.

    Coordinates are written as full-precision floats: truncating them to int moves the boxes and changes AP.
    """
    with open(save_name, "w") as fd:
        fd.write(os.path.basename(save_name)[:-4] + "\n")
        fd.write(f"{len(detections)}\n")
        for x1, y1, x2, y2, score in detections[:, :5].tolist():
            fd.write(f"{x1!r} {y1!r} {x2 - x1!r} {y2 - y1!r} {score!r}\n")


def main(params):
    # load configuration and device setup
    cfg = get_config(params.network)
    if cfg is None:
        raise KeyError(f"Config file for {params.network} not found!")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = params.image_size

    # model initialization
    model = SCRFD(cfg=cfg)
    model.to(device)

    # loading state_dict
    state_dict = torch.load(params.weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print("Model loaded successfully!")

    model.eval()

    # generate anchor boxes, the same for every image since all inputs are padded to image_size x image_size
    priorbox = PriorBox(cfg, image_size=(image_size, image_size))
    priors, strides = priorbox.generate_anchors()
    priors, strides = priors.to(device), strides.to(device)

    # testing dataset: event/image.jpg
    testset_folder = params.dataset_folder
    test_dataset = sorted(
        os.path.join(event, name)
        for event in os.listdir(testset_folder) if os.path.isdir(os.path.join(testset_folder, event))
        for name in os.listdir(os.path.join(testset_folder, event)) if name.endswith('.jpg')
    )
    num_images = len(test_dataset)

    # testing begin
    for idx, img_name in enumerate(test_dataset):
        image_path = os.path.join(testset_folder, img_name)
        img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
        img_height, img_width, _ = img_raw.shape

        # resize, normalize and pad the image
        image, (new_width, new_height) = preprocess_image(img_raw, image_size)
        image = torch.from_numpy(image).to(device)

        # forward pass
        st = time.time()
        loc, conf, _ = inference(model, image)
        forward_pass = time.time() - st

        # decode boxes
        boxes = decode(loc, priors, strides)

        # clip boxes to the resized image, then scale back to the original image
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, new_width) / (new_width / img_width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, new_height) / (new_height / img_height)
        boxes = boxes.cpu().numpy()

        scores = conf.squeeze(1).cpu().numpy()

        # filter by confidence threshold
        inds = scores > params.conf_threshold
        boxes = boxes[inds]
        scores = scores[inds]

        # sort by scores
        order = scores.argsort()[::-1]
        boxes, scores = boxes[order], scores[order]

        # apply NMS
        detections = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = nms(detections, params.nms_threshold)
        detections = detections[keep]

        # Save results
        save_name = os.path.join(params.save_folder, img_name[:-4] + ".txt")
        dirname = os.path.dirname(save_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)
        write_widerface_txt(save_name, detections)

        print('im_detect: {:d}/{:d} forward_pass_time: {:.4f}s'.format(idx + 1, num_images, forward_pass))


if __name__ == '__main__':
    args = parse_arguments()
    main(args)
