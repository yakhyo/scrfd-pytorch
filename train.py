# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

import argparse
import os
import random
import time
from contextlib import nullcontext

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from config import get_config
from layers import PriorBox, SCRFDLoss
from models import SCRFD
from utils.dataset import WiderFaceDetection
from utils.general import init_distributed_mode, reduce_tensor, save_on_master
from utils.transform import Augmentation

# OpenCV starts a thread per CPU core in every DataLoader worker, which oversubscribes the CPU: 2x slower loading
cv2.setNumThreads(0)


def parse_args():
    parser = argparse.ArgumentParser(description='Training Arguments for SCRFD')
    parser.add_argument(
        '--train-data',
        type=str,
        default='./data/widerface/train',
        help='Path to the training dataset directory, with label.txt and images/.'
    )
    parser.add_argument(
        '--network',
        type=str,
        default='scrfd_500m_kps',
        choices=['scrfd_500m_kps', 'scrfd_2.5g_kps', 'scrfd_10g_kps'],
        help='Model configuration'
    )
    parser.add_argument('--num-workers', default=8, type=int, help='Number of workers to use for data loading.')

    # Traning arguments (official SCRFD settings)
    parser.add_argument(
        '--batch-size',
        default=None,
        type=int,
        help='Total batch size over all GPUs, default: the config\'s (official total batch size of 4 GPUs).'
    )
    parser.add_argument(
        '--accumulate',
        default=1,
        type=int,
        help='Split each step of --batch-size images into this many forward/backward passes, which keeps the '
             'official images per GPU (and BatchNorm batch) on fewer GPUs, e.g. 2 GPUs x 8 images x 2 for 4 x 8.'
    )
    parser.add_argument('--epochs', default=None, type=int, help='Number of epochs to train, default: the config\'s.')
    parser.add_argument(
        '--milestones',
        default=None,
        type=int,
        nargs='+',
        help='Epochs at which the learning rate decays, default: the config\'s.'
    )
    parser.add_argument('--seed', default=42, type=int, help='Random seed (plus the GPU rank).')
    parser.add_argument('--print-freq', type=int, default=10, help='Print frequency during training.')

    # Optimizer and scheduler arguments
    parser.add_argument('--learning-rate', default=0.01, type=float, help='Initial learning rate.')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum factor in SGD optimizer.')
    parser.add_argument('--weight-decay', default=5e-4, type=float, help='Weight decay (L2 penalty) for the optimizer.')
    parser.add_argument('--gamma', default=0.1, type=float, help='Learning rate decay at each milestone epoch.')
    parser.add_argument('--warmup-iters', default=1500, type=int, help='Iterations of linear learning rate warmup.')
    parser.add_argument('--warmup-ratio', default=0.001, type=float, help='Learning rate at the start of warmup.')

    parser.add_argument(
        '--save-dir',
        default='./weights',
        type=str,
        help='Directory where trained model checkpoints will be saved.'
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume training from checkpoint.ckpt from weights folder')

    args = parser.parse_args()

    return args


def random_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def train_one_epoch(
    model,
    criterion,
    optimizer,
    lr_scheduler,
    data_loader,
    epoch,
    epochs,
    device,
    print_freq=10,
    accumulate=1
) -> None:
    model.train()
    batch_loss = []
    steps = len(data_loader) // accumulate  # an incomplete last step is dropped
    optimizer.zero_grad()
    for batch_idx, (images, targets) in enumerate(data_loader):
        if batch_idx == steps * accumulate:
            break
        if batch_idx % accumulate == 0:
            start_time = time.time()
            step_losses = 0
        images = images.to(device)
        targets = [target.to(device) for target in targets]

        # gradients of the passes of one step add up; DDP synchronizes them across GPUs only on the last pass
        last_pass = (batch_idx + 1) % accumulate == 0
        sync = last_pass or not isinstance(model, DistributedDataParallel)
        with nullcontext() if sync else model.no_sync():
            outputs = model(images)
            loss_cls, loss_bbox, loss_landm = criterion(outputs, targets)
            loss = (loss_cls + loss_bbox + loss_landm) / accumulate
            loss.backward()
        step_losses = step_losses + torch.stack([loss_cls, loss_bbox, loss_landm]).detach() / accumulate
        if not last_pass:
            continue

        optimizer.step()
        optimizer.zero_grad()
        lr_scheduler.step()  # the learning rate changes every step (warmup) and at milestone epochs

        # Print training status, with the losses averaged over GPUs
        losses = reduce_tensor(step_losses)
        step = (batch_idx + 1) // accumulate
        if step % print_freq == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch: {epoch + 1}/{epochs} | Batch: {step}/{steps} | "
                f"Classification: {losses[0].item():.4f} | Box: {losses[1].item():.4f} | "
                f"Landmarks: {losses[2].item():.4f} | "
                f"LR: {lr:.8f} | Time: {(time.time() - start_time):.4f} s"
            )
        batch_loss.append(losses.sum().item())
    print(f"Average batch loss: {np.mean(batch_loss):.7f}")


def main(params):
    init_distributed_mode(params)
    random_seed(params.seed + params.rank)  # different augmentation per GPU; DDP copies GPU 0's initial weights to all
    device = torch.device("cuda", params.local_rank) if torch.cuda.is_available() else torch.device("cpu")

    cfg = get_config(params.network)
    if cfg is None:
        raise KeyError(f"Config file for {params.network} not found!")
    batch_size = params.batch_size or cfg['batch_size']
    epochs = params.epochs or cfg['epochs']
    milestones = params.milestones or cfg['milestones']
    if batch_size % (params.world_size * params.accumulate):
        raise ValueError(
            f"Batch size {batch_size} is not divisible by GPUs x accumulation steps "
            f"({params.world_size} x {params.accumulate})."
        )
    images_per_pass = batch_size // (params.world_size * params.accumulate)

    # Create folder to save weights if not exists
    os.makedirs(params.save_dir, exist_ok=True)

    # Prepare dataset and data loaders
    dataset = WiderFaceDetection(params.train_data, Augmentation(cfg['image_size'], clip_border=cfg['clip_border']))
    # --batch-size is the total: each GPU gets its own 1/world_size of the images, in accumulate passes per step
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=True) if params.distributed else None
    data_loader = DataLoader(
        dataset,
        batch_size=images_per_pass,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=params.num_workers,
        collate_fn=dataset.collate_fn,
        pin_memory=True,
        drop_last=True
    )
    print(
        f"Data successfully loaded! {params.world_size} GPU(s) x {images_per_pass} images per batch"
        + (f" x {params.accumulate} passes per step" if params.accumulate > 1 else "")
    )

    # Generate prior boxes
    priorbox = PriorBox(cfg, image_size=(cfg['image_size'], cfg['image_size']))
    priors, strides = priorbox.generate_anchors()
    priors, strides = priors.to(device), strides.to(device)
    num_level_anchors = [h * w * len(min_sizes) for (h, w), min_sizes in zip(priorbox.feature_maps, cfg['min_sizes'])]

    # SCRFD Loss: ATSS assignment, Quality Focal Loss, DIoU and landmark Smooth L1 losses
    criterion = SCRFDLoss(priors=priors, strides=strides, num_level_anchors=num_level_anchors)

    # Initialize model
    model = SCRFD(cfg=cfg)
    model.to(device)

    # Optimizer
    parameters = model.parameters()
    optimizer = torch.optim.SGD(
        parameters,
        lr=params.learning_rate,
        momentum=params.momentum,
        weight_decay=params.weight_decay
    )

    # Learning rate scheduler, stepped every iteration: linear warmup, then decay at each milestone epoch
    iters_per_epoch = len(data_loader) // params.accumulate

    def lr_lambda(iteration):
        epoch = iteration // iters_per_epoch
        factor = params.gamma ** sum(epoch >= milestone for milestone in milestones)
        if iteration < params.warmup_iters:
            factor *= 1 - (1 - iteration / params.warmup_iters) * (1 - params.warmup_ratio)
        return factor

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 0
    if params.resume:
        try:
            checkpoint = torch.load(f"{params.save_dir}/{params.network}_checkpoint.ckpt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            start_epoch = checkpoint["epoch"] + 1
            print(f"Checkpoint successfully loaded from {params.save_dir}/{params.network}_checkpoint.ckpt")
        except Exception as e:
            print(f"Exception occurred while loading checkpoint, exception message: {e}")

    # checkpoints keep the bare model's weights, so they load without DDP and on any number of GPUs
    model_without_ddp = model
    if params.distributed:
        model = DistributedDataParallel(model, device_ids=[params.local_rank])

    print("Training started!")
    for epoch in range(start_epoch, epochs):
        if params.distributed:
            sampler.set_epoch(epoch)  # a different shuffle every epoch, the same on all GPUs
        train_one_epoch(
            model,
            criterion,
            optimizer,
            lr_scheduler,
            data_loader,
            epoch,
            epochs,
            device,
            params.print_freq,
            params.accumulate
        )

        ckpt = {
            "model": model_without_ddp.state_dict(),
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "epoch": epoch,
        }

        save_on_master(ckpt, f'{params.save_dir}/{params.network}_checkpoint.ckpt')
        save_on_master(model_without_ddp.state_dict(), f'{params.save_dir}/{params.network}_last.pth')

    if params.distributed:
        dist.destroy_process_group()


if __name__ == '__main__':
    args = parse_args()
    main(args)
