# Copyright 2026 Yakhyokhuja Valikhujaev
# Author: Yakhyokhuja Valikhujaev
# GitHub: https://github.com/yakhyo

def get_config(network):
    configs = {
        "scrfd_500m_kps": cfg_scrfd_500m_kps,
        "scrfd_2.5g_kps": cfg_scrfd_2_5g_kps,
        "scrfd_10g_kps": cfg_scrfd_10g_kps,
    }
    return configs.get(network, None)


# SCRFD-0.5GF, official: configs/scrfd/scrfd_500m_bnkps.py
cfg_scrfd_500m_kps = {
    'name': 'scrfd_500m_kps',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'image_size': 640,
    'batch_size': 64,  # official: 4 GPUs x 16
    'epochs': 640,
    'milestones': [440, 544],
    'clip_border': True,  # clip boxes to the crop
    'backbone': 'mobilenetv1',
    'return_layers': {'stage2': 1, 'stage3': 2, 'stage4': 3},  # strides 8, 16, 32
    'stage_planes': [16, 16, 40, 72, 152, 288],
    'stage_blocks': [2, 3, 2, 6],
    'in_channels': [72, 152, 288],
    'out_channel': 16,
    'feat_channel': 64,
    'stacked_convs': 2,
    'dw_conv': True,  # depthwise separable head
    'use_scale': False,  # no box scale per level
}

# SCRFD-2.5GF, official: configs/scrfd/scrfd_2.5g_bnkps.py
cfg_scrfd_2_5g_kps = {
    'name': 'scrfd_2.5g_kps',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'image_size': 640,
    'batch_size': 32,  # official: 4 GPUs x 8
    'epochs': 640,
    'milestones': [440, 544],
    'clip_border': False,  # boxes may cross the crop
    'backbone': 'resnet',
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},  # strides 8, 16, 32
    'stem_channels': 24,
    'stage_planes': [24, 48, 48, 80],
    'stage_blocks': [3, 5, 3, 2],
    'in_channels': [48, 48, 80],
    'out_channel': 24,
    'feat_channel': 64,
    'stacked_convs': 2,
    'dw_conv': False,  # 3x3 conv head
    'use_scale': True,  # learnable box scale per level
}

# SCRFD-10GF, official: configs/scrfd/scrfd_10g_bnkps.py
cfg_scrfd_10g_kps = {
    'name': 'scrfd_10g_kps',
    'min_sizes': [[16, 32], [64, 128], [256, 512]],
    'steps': [8, 16, 32],
    'image_size': 640,
    'batch_size': 32,  # official: 4 GPUs x 8
    'epochs': 640,
    'milestones': [440, 544],
    'clip_border': False,  # boxes may cross the crop
    'backbone': 'resnet',
    'return_layers': {'layer2': 1, 'layer3': 2, 'layer4': 3},  # strides 8, 16, 32
    'stem_channels': 56,
    'stage_planes': [56, 88, 88, 224],
    'stage_blocks': [3, 4, 2, 3],
    'in_channels': [88, 88, 224],
    'out_channel': 56,
    'feat_channel': 80,
    'stacked_convs': 3,
    'dw_conv': False,  # 3x3 conv head
    'use_scale': True,  # learnable box scale per level
}
