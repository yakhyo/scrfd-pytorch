# SCRFD PyTorch

[![Downloads](https://img.shields.io/github/downloads/yakhyo/scrfd-pytorch/total.svg?label=Downloads)](https://github.com/yakhyo/scrfd-pytorch/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> [!TIP]
> The models and functionality in this repository are integrated into [UniFace](https://github.com/yakhyo/uniface), a unified face analysis library.
> [![PyPI Version](https://img.shields.io/pypi/v/uniface.svg)](https://pypi.org/project/uniface/) [![GitHub Stars](https://img.shields.io/github/stars/yakhyo/uniface)](https://github.com/yakhyo/uniface/stargazers)

A plain PyTorch implementation of [SCRFD](https://arxiv.org/abs/2105.04714) (Sample and Computation Redistribution
for Efficient Face Detection). It reproduces the official results by training from scratch.

<p align="center">
  <img src="assets/outputs/demo.avif" width="100%" alt="SCRFD-10G face boxes, scores and five landmarks on five short clips: four friends outdoors, colleagues at a laptop, students on a campus, coworkers giving high fives and a close group selfie">
</p>

## Results

WIDER FACE val, single scale at 640, Easy / Medium / Hard AP:

| Model              | Params | insightface           | Trained with this repo |
| ------------------ | ------ | --------------------- | ---------------------- |
| `scrfd_500m_kps` | 0.63M  | 90.97 / 88.44 / 69.49 | 90.51 / 88.26 / 69.01  |
| `scrfd_2.5g_kps` | 0.82M  | 93.80 / 92.02 / 77.13 | 93.75 / 92.14 / 78.12  |
| `scrfd_10g_kps`  | 4.23M  | 95.40 / 94.01 / 82.80 | 95.28 / 94.19 / 83.24  |

- **insightface**: the numbers
  [reported by insightface](https://github.com/deepinsight/insightface/tree/master/detection/scrfd#pretrained-models)
  for their pretrained models.
- **Trained with this repo**: from scratch with `train.py` ([commands](#reproducing-the-results)). These are the
  [weights](#weights) below.

## Installation

```bash
pip install -r requirements.txt
```

## Weights

| Model              | PyTorch                                                                                                  | ONNX                                                                                                       |
| ------------------ | -------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `scrfd_500m_kps` | [scrfd_500m_kps.pth](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_500m_kps.pth) | [scrfd_500m_kps.onnx](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_500m_kps.onnx) |
| `scrfd_2.5g_kps` | [scrfd_2.5g_kps.pth](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_2.5g_kps.pth) | [scrfd_2.5g_kps.onnx](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_2.5g_kps.onnx) |
| `scrfd_10g_kps`  | [scrfd_10g_kps.pth](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_10g_kps.pth)   | [scrfd_10g_kps.onnx](https://github.com/yakhyo/scrfd-pytorch/releases/download/weights/scrfd_10g_kps.onnx)   |

Put them in `weights/`, where the scripts look by default. The ONNX models have a dynamic input size.

## Inference

```bash
python detect.py -n scrfd_500m_kps -w weights/scrfd_500m_kps.pth --source assets/test.jpg -s   # image
python detect.py -n scrfd_500m_kps -w weights/scrfd_500m_kps.pth --source video.mp4 -s         # video
python detect.py -n scrfd_500m_kps -w weights/scrfd_500m_kps.pth --source 0                    # webcam
```

For large images, raise the input size:

```bash
python detect.py -n scrfd_10g_kps -w weights/scrfd_10g_kps.pth --source assets/large_selfi.jpg --image-size 2048 -s
```

![SCRFD-10G detections on assets/large_selfi.jpg](assets/outputs/large_selfi_scrfd_10g_kps_out.jpg)

### ONNX

```bash
python -m scripts.onnx_export -n scrfd_500m_kps -w weights/scrfd_500m_kps.pth --dynamic
python onnx_inference.py -n scrfd_500m_kps -w weights/scrfd_500m_kps.onnx --source assets/test.jpg -s
```

## Data

[WIDER FACE](http://shuoyang1213.me/WIDERFACE/) images with the RetinaFace annotations
([Dropbox](https://www.dropbox.com/s/7j70r3eeepe4r2g/retinaface_gt_v1.1.zip?dl=0) or
[Baidu Cloud](https://pan.baidu.com/s/1Laby0EctfuJGgGMgRRgykA), password `fstq`), in `data/widerface/`:

```
data/widerface/
├── train/   label.txt, images/
└── val/     images/
```

Faces with a width or height <= 0 are dropped, which gives exactly insightface's `labelv2.txt`.

## Evaluation

Predict on WIDER FACE val, then score with [widerface_evaluation](https://github.com/yakhyo/widerface_evaluation),
which ships the ground truth:

```bash
python evaluate_widerface.py --network scrfd_500m_kps -w weights/scrfd_500m_kps.pth --save-folder <txt dir>
python evaluation.py -p <txt dir> -g ./ground_truth   # in widerface_evaluation
```

## Training

```bash
python train.py --network scrfd_500m_kps                                     # one GPU
torchrun --standalone --nproc_per_node=2 train.py --network scrfd_500m_kps   # several GPUs
```

`--batch-size` is the total over all GPUs, and `--resume` continues from the last checkpoint. `python train.py --help`
lists the other options.

### Reproducing the results

The [weights](#weights) were trained with:

```bash
torchrun --standalone --nproc_per_node=2 train.py --network scrfd_500m_kps
torchrun --standalone --nproc_per_node=3 train.py --network scrfd_2.5g_kps --batch-size 96 --learning-rate 0.03 --seed 0
torchrun --standalone --nproc_per_node=3 train.py --network scrfd_10g_kps --batch-size 96 --learning-rate 0.03 --seed 0
```

## License

The code is under the [MIT License](LICENSE). The weights are trained on WIDER FACE, which is for non-commercial
research use only.

## Acknowledgements

Based on [insightface/detection/scrfd](https://github.com/deepinsight/insightface/tree/master/detection/scrfd).
