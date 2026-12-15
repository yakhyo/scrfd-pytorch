# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os

import cv2
import numpy as np
import onnxruntime as ort
import torch

from config import get_config
from layers import PriorBox
from utils.box_utils import decode, decode_landmarks, nms
from utils.general import draw_detections, preprocess_image


def parse_arguments():
    parser = argparse.ArgumentParser(description="ONNX Inference Arguments for SCRFD")

    # Model and device options
    parser.add_argument(
        '-w', '--weights',
        type=str,
        default='./weights/scrfd_500m_kps.onnx',
        help='Path to the ONNX model (exported by scripts/onnx_export.py, or insightface\'s det_*.onnx)'
    )
    parser.add_argument(
        '-n', '--network',
        type=str,
        default='scrfd_500m_kps',
        choices=['scrfd_500m_kps', 'scrfd_2.5g_kps', 'scrfd_10g_kps'],
        help='Model configuration'
    )

    # Detection settings (official SCRFD test settings)
    parser.add_argument(
        '--image-size',
        type=int,
        default=640,
        help='Resize the long side to this size, then pad to a square (a multiple of 32)'
    )
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.02,
        help='Confidence threshold for filtering detections'
    )
    parser.add_argument(
        '--nms-threshold',
        type=float,
        default=0.45,
        help='Non-Maximum Suppression (NMS) threshold'
    )

    # Output options
    parser.add_argument(
        '-s', '--save',
        action='store_true',
        help='Save the result as <name>_onnx_out.jpg (image) or .mp4 (video, webcam)'
    )
    parser.add_argument(
        '-v', '--vis-threshold',
        type=float,
        default=0.5,
        help='Visualization threshold for displaying detections'
    )

    # Input
    parser.add_argument(
        '--source',
        type=str,
        default='./assets/test.jpg',
        help='Image path, video path, or webcam index (e.g. 0)'
    )

    return parser.parse_args()


def run_image(params, detect):
    image = cv2.imread(params.source, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Could not read image: {params.source}")

    draw_detections(image, detect(image), params.vis_threshold)

    if params.save:
        name = os.path.splitext(os.path.basename(params.source))[0]
        save_name = f"{name}_onnx_out.jpg"
        cv2.imwrite(save_name, image)
        print(f"Image saved at '{save_name}'")


def run_video(params, detect):
    webcam = params.source.isdigit()
    cap = cv2.VideoCapture(int(params.source) if webcam else params.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {params.source}")

    writer = None
    if params.save:
        name = 'webcam' if webcam else os.path.splitext(os.path.basename(params.source))[0]
        save_name = f"{name}_onnx_out.mp4"
        fps = cap.get(cv2.CAP_PROP_FPS) or 25  # webcams may report 0
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(save_name, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        draw_detections(frame, detect(frame), params.vis_threshold)
        if writer is not None:
            writer.write(frame)

        # Press 'q' to quit
        cv2.imshow('SCRFD ONNX', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Video saved at '{save_name}'")
    cv2.destroyAllWindows()


def main(params):
    cfg = get_config(params.network)
    image_size = params.image_size

    # Load ONNX model
    session = ort.InferenceSession(params.weights, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name

    # Anchors are the same for every input, since all inputs are padded to image_size x image_size
    priorbox = PriorBox(cfg, image_size=(image_size, image_size))
    priors, strides = priorbox.generate_anchors()

    def detect(original_image):
        # Preprocess the BGR image
        img_height, img_width, _ = original_image.shape
        image, (new_width, new_height) = preprocess_image(original_image, image_size)

        # Run ONNX model inference: boxes, scores and landmarks for all anchors of the first image
        loc, conf, landmarks = session.run(None, {input_name: image})
        loc, conf, landmarks = loc[0], conf[0], landmarks[0]

        # Decode boxes and landmarks
        boxes = decode(torch.from_numpy(loc), priors, strides)
        landmarks = decode_landmarks(torch.from_numpy(landmarks), priors, strides)

        # Clip boxes to the resized image, then scale boxes and landmarks back to the original image
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, new_width) / (new_width / img_width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, new_height) / (new_height / img_height)
        landmarks[:, 0::2] /= new_width / img_width
        landmarks[:, 1::2] /= new_height / img_height
        boxes, landmarks = boxes.numpy(), landmarks.numpy()

        scores = conf[:, 0]

        # Filter by confidence threshold
        inds = scores > params.conf_threshold
        boxes, landmarks, scores = boxes[inds], landmarks[inds], scores[inds]

        # Sort by scores
        order = scores.argsort()[::-1]
        boxes, landmarks, scores = boxes[order], landmarks[order], scores[order]

        # Apply NMS
        detections = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
        keep = nms(detections, params.nms_threshold)
        detections, landmarks = detections[keep], landmarks[keep]

        # Concatenate detections and landmarks
        return np.concatenate((detections, landmarks), axis=1)

    # image, or video / webcam
    if params.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
        run_image(params, detect)
    else:
        run_video(params, detect)


if __name__ == '__main__':
    args = parse_arguments()
    main(args)
