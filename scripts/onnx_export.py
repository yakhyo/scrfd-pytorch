# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os

import torch

from config import get_config
from models import SCRFD


def parse_arguments():
    parser = argparse.ArgumentParser(description='ONNX Export')

    parser.add_argument(
        '-w', '--weights',
        default='./weights/scrfd_500m_kps.pth',
        type=str,
        help='Trained state_dict file path to open'
    )
    parser.add_argument(
        '-n', '--network',
        type=str,
        default='scrfd_500m_kps',
        choices=['scrfd_500m_kps', 'scrfd_2.5g_kps', 'scrfd_10g_kps'],
        help='Model configuration'
    )
    parser.add_argument(
        '--dynamic',
        action='store_true',
        help='Enable dynamic input height and width for ONNX export'
    )

    return parser.parse_args()


@torch.no_grad()
def onnx_export(params):
    # Get model configuration
    cfg = get_config(params.network)
    if cfg is None:
        raise KeyError(f"Config file for {params.network} not found!")

    # Set device
    device = torch.device("cpu")

    # Initialize model
    model = SCRFD(cfg=cfg)
    model.to(device)

    # Load weights
    state_dict = torch.load(params.weights, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print("Model loaded successfully!")

    # Set model to evaluation mode
    model.eval()

    # Generate output filename next to the weights
    onnx_model = f'{os.path.splitext(params.weights)[0]}.onnx'
    print(f"==> Exporting model to ONNX format at '{onnx_model}'")

    # Create dummy input tensor
    image_size = cfg['image_size']
    x = torch.randn(1, 3, image_size, image_size).to(device)

    # TODO: CoreML support export
    # Prepare dynamic axes if --dynamic flag is enabled
    dynamic_axes = None
    if params.dynamic:
        dynamic_axes = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'loc': {0: 'batch_size', 1: 'num_anchors'},
            'conf': {0: 'batch_size', 1: 'num_anchors'},
            'landmarks': {0: 'batch_size', 1: 'num_anchors'}
        }
        print("Exporting model with dynamic input shapes.")
    else:
        print(f"Exporting model with fixed input size: (1, 3, {image_size}, {image_size})")

    # Export model to ONNX
    torch.onnx.export(
        model,                # PyTorch Model
        x,                    # Model input
        onnx_model,           # Output file path
        export_params=True,    # Store the trained parameter weights inside the model file
        opset_version=16,      # ONNX version to export the model to
        do_constant_folding=True,  # Whether to execute constant folding for optimization
        input_names=['input'],     # Model's input names
        output_names=['loc', 'conf', 'landmarks'],  # Model's output names
        dynamic_axes=dynamic_axes,  # Use dynamic or static depending on flag
        dynamo=False  # TorchScript exporter, which takes dynamic_axes
    )

    print(f"Model exported successfully to {onnx_model}")


if __name__ == '__main__':
    args = parse_arguments()
    onnx_export(args)
