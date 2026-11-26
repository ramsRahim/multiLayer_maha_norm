#!/usr/bin/env python
import torch
from tqdm import tqdm
import os
# import clip, open_clip
from torch.utils.data.dataset import Dataset
from typing import Any, Callable, cast, Dict, List, Optional, Tuple
from itertools import groupby
import json
import numpy as np
from sklearn.metrics import roc_auc_score  # type: ignore
import random
from scipy.linalg import cholesky


def _loader_num_workers():
    """Number of DataLoader workers for feature extraction.

    Defaults to the SLURM CPU allocation (``$SLURM_CPUS_PER_TASK``) so the GPU is
    not starved by single-threaded JPEG decode. Override with
    ``$FEATURE_LOADER_WORKERS``. Capped at 8.
    """
    env = os.environ.get('FEATURE_LOADER_WORKERS')
    if env is not None:
        try:
            return max(0, int(env))
        except ValueError:
            pass
    slurm_cpus = os.environ.get('SLURM_CPUS_PER_TASK')
    if slurm_cpus is not None:
        try:
            return min(8, max(0, int(slurm_cpus)))
        except ValueError:
            pass
    return min(8, (os.cpu_count() or 1))


def make_feature_dataloader(dataset, batch_size):
    """DataLoader used for feature extraction, with parallel/pinned loading.

    ``$FEATURE_LOADER_PIN=0`` disables pinned memory: torch 1.13's caching host
    allocator keeps every pinned batch (512 MB blocks at 256x3x384x384) for the
    process lifetime, ~100 GB of shmem per process on 384-px models.
    """
    num_workers = _loader_num_workers()
    pin = os.environ.get('FEATURE_LOADER_PIN', '1') != '0'
    kwargs = dict(batch_size=batch_size, shuffle=False,
                  num_workers=num_workers, pin_memory=pin)
    if num_workers > 0:
        kwargs['persistent_workers'] = True
        kwargs['prefetch_factor'] = 4
    return torch.utils.data.DataLoader(dataset, **kwargs)


timm_models = {
    'vit_small_patch16_224.dino':{'config': {'model_name': 'vit_small_patch16_224.dino',
   'pretrained': True,'num_classes':1000}}, 
    'vit_base_patch16_224.dino':{'config': {'model_name': 'vit_base_patch16_224.dino',
   'pretrained': True,'num_classes':1000}}, 
    'vit_base_patch16_clip_224.laion2b_ft_in12k_in1k':{'config': {'model_name': 'vit_base_patch16_clip_224.laion2b_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch16_clip_384.laion2b_ft_in12k_in1k':{'config': {'model_name': 'vit_base_patch16_clip_384.laion2b_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch16_224.orig_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_224.orig_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch16_384.orig_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_384.orig_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_large_patch32_384.orig_in21k_ft_in1k':{'config': {'model_name': 'vit_large_patch32_384.orig_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch16_224.augreg2_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_224.augreg2_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch16_384.augreg2_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_384.augreg2_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch8_224.augreg2_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch8_224.augreg2_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'vit_base_patch8_224.augreg_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch8_224.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k':{'config': {'model_name': 'swinv2_large_window12to24_192to384.ms_in22k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k':{'config': {'model_name': 'swinv2_base_window12to24_192to384.ms_in22k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'swinv2_base_window16_256.ms_in1k':{'config': {'model_name': 'swinv2_base_window16_256.ms_in1k',
   'pretrained': True,'num_classes':1000}},
    'swinv2_small_window16_256.ms_in1k':{'config': {'model_name': 'swinv2_small_window16_256.ms_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet18.tv_in1k':{'config': {'model_name': 'resnet18.tv_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet50.tv_in1k':{'config': {'model_name': 'resnet50.tv_in1k',
   'pretrained': True,'num_classes':1000}},
    # SupCon-trained ResNet-50 (model_weights/resnet50-supcon.pt: encoder + linear classifier fc + projection head),
    # re-keyed for timm by experiments/lsf/iclr-lsf/experiments/convert_supcon_checkpoint.py (head dropped);
    # torchvision preprocessing through the resnet50.tv_in1k pretrained cfg.
    'resnet50_supcon':{'config': {'model_name': 'resnet50.tv_in1k', 'pretrained': False, 'num_classes': 1000,
   'checkpoint_path': 'model_weights/resnet50-supcon_timm.pth'}},
    'resnet101.tv_in1k':{'config': {'model_name': 'resnet101.tv_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet152.tv_in1k':{'config': {'model_name': 'resnet152.tv_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet50.tv2_in1k':{'config': {'model_name': 'resnet50.tv2_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet101.tv2_in1k':{'config': {'model_name': 'resnet101.tv2_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnet152.tv2_in1k':{'config': {'model_name': 'resnet152.tv2_in1k',
   'pretrained': True,'num_classes':1000}},
'deit3_large_patch16_384.fb_in22k_ft_in1k': {'config': {'model_name': 'deit3_large_patch16_384.fb_in22k_ft_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_base_patch16_384.fb_in22k_ft_in1k': {'config': {'model_name': 'deit3_base_patch16_384.fb_in22k_ft_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_large_patch16_384.fb_in1k': {'config': {'model_name': 'deit3_large_patch16_384.fb_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_base_patch16_384.fb_in1k': {'config': {'model_name': 'deit3_base_patch16_384.fb_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_small_patch16_384.fb_in22k_ft_in1k': {'config': {'model_name': 'deit3_small_patch16_384.fb_in22k_ft_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_small_patch16_384.fb_in1k': {'config': {'model_name': 'deit3_small_patch16_384.fb_in1k', 'pretrained': True, 'num_classes': 1000}},
'deit3_base_patch16_224.fb_in22k_ft_in1k': {'config': {'model_name': 'deit3_base_patch16_224.fb_in22k_ft_in1k', 'pretrained': True, 'num_classes': 1000}},
    'tf_efficientnetv2_l.in21k_ft_in1k':{'config': {'model_name': 'tf_efficientnetv2_l.in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'tf_efficientnetv2_l.in1k':{'config': {'model_name': 'tf_efficientnetv2_l.in1k',
   'pretrained': True,'num_classes':1000}},
    'tf_efficientnetv2_s.in21k_ft_in1k':{'config': {'model_name': 'tf_efficientnetv2_s.in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'tf_efficientnetv2_s.in1k':{'config': {'model_name': 'tf_efficientnetv2_s.in1k',
   'pretrained': True,'num_classes':1000}},
    'tf_efficientnetv2_m.in21k_ft_in1k':{'config': {'model_name': 'tf_efficientnetv2_m.in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'tf_efficientnetv2_m.in1k':{'config': {'model_name': 'tf_efficientnetv2_m.in1k',
   'pretrained': True,'num_classes':1000}},
    'resnetv2_152x2_bit.goog_in21k_ft_in1k':{'config': {'model_name': 'resnetv2_152x2_bit.goog_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'resnetv2_50x1_bit.goog_in21k_ft_in1k':{'config': {'model_name': 'resnetv2_50x1_bit.goog_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'mixer_b16_224.goog_in21k_ft_in1k':{'config': {'model_name': 'mixer_b16_224.goog_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'convnextv2_tiny.fcmae_ft_in22k_in1k_384':{'config': {'model_name': 'convnextv2_tiny.fcmae_ft_in22k_in1k_384',
   'pretrained': True,'num_classes':1000}},
    'convnextv2_base.fcmae_ft_in22k_in1k_384':{'config': {'model_name': 'convnextv2_base.fcmae_ft_in22k_in1k_384',
   'pretrained': True,'num_classes':1000}},
    'convnextv2_large.fcmae_ft_in22k_in1k_384':{'config': {'model_name': 'convnextv2_large.fcmae_ft_in22k_in1k_384',
   'pretrained': True,'num_classes':1000}},

       'convnextv2_tiny.fcmae_ft_in1k':{'config': {'model_name': 'convnextv2_tiny.fcmae_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'convnextv2_base.fcmae_ft_in1k':{'config': {'model_name': 'convnextv2_base.fcmae_ft_in1k',
   'pretrained': True,'num_classes':1000}},
    'convnextv2_large.fcmae_ft_in1k':{'config': {'model_name': 'convnextv2_large.fcmae_ft_in1k',
   'pretrained': True,'num_classes':1000}},

    'convnext_base.fb_in1k':{'config': {'model_name': 'convnext_base.fb_in1k',
   'pretrained': True,'num_classes':1000}},
    'convnext_base.fb_in22k_ft_in1k':{'config': {'model_name': 'convnext_base.fb_in22k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
        'vit_base_patch16_224.augreg_in1k':{'config': {'model_name': 'vit_base_patch16_224.augreg_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_small_patch16_384.augreg_in21k_ft_in1k':{'config': {'model_name': 'vit_small_patch16_384.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}},  
    'vit_small_patch16_384.augreg_in1k':{'config': {'model_name': 'vit_small_patch16_384.augreg_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_small_patch16_224.augreg_in1k':{'config': {'model_name': 'vit_small_patch16_224.augreg_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k':{'config': {'model_name': 'mambaout_base_plus_rw.sw_e150_r384_in12k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_small_patch14_dinov2':{'config': {'model_name': 'vit_small_patch14_dinov2',
   'pretrained': True,'num_classes':1000}}, 
    'vit_base_patch14_dinov2':{'config': {'model_name': 'vit_base_patch14_dinov2',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch14_dinov2':{'config': {'model_name': 'vit_large_patch14_dinov2',
   'pretrained': True,'num_classes':1000}}, 
    'vit_giant_patch14_dinov2':{'config': {'model_name': 'vit_giant_patch14_dinov2',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch16_384.augreg_in21k':{'config': {'model_name': 'vit_large_patch16_384.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000, 'checkpoint_path':'/mnt/qb/hein/mmueller67/vkd/NINCO/weights/L_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.1-sd_0.1.npz'}}, 
        'vit_so400m_patch14_siglip_378.webli_ft_in1k':{'config': {'model_name': 'vit_so400m_patch14_siglip_378.webli_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
   'eva02_base_patch14_448.mim_in22k_ft_in22k_in1k':{'config': {'model_name': 'eva02_base_patch14_448.mim_in22k_ft_in22k_in1k',
   'pretrained': True,'num_classes':1000}}, 
   'eva02_base_patch14_448.mim_in22k_ft_in1k':{'config': {'model_name': 'eva02_base_patch14_448.mim_in22k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
   'eva02_large_patch14_448.mim_m38m_ft_in1k':{'config': {'model_name': 'eva02_large_patch14_448.mim_m38m_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k':{'config': {'model_name': 'eva02_large_patch14_448.mim_m38m_ft_in22k_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_huge_patch14_clip_336.laion2b_ft_in12k_in1k':{'config': {'model_name': 'vit_huge_patch14_clip_336.laion2b_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch14_clip_336.laion2b_ft_in12k_in1k':{'config': {'model_name': 'vit_large_patch14_clip_336.laion2b_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_base_patch14_clip_336.laion2b_ft_in12k_in1k':{'config': {'model_name': 'vit_base_patch16_clip_384.laion2b_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch14_clip_336.openai_ft_in12k_in1k':{'config': {'model_name': 'vit_large_patch14_clip_336.openai_ft_in12k_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch16_224.augreg_in21k_ft_in1k': {'config': {'model_name': 'vit_large_patch16_224.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_large_patch16_384.augreg_in21k_ft_in1k': {'config': {'model_name': 'vit_large_patch16_384.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_small_patch16_224.augreg_in21k_ft_in1k': {'config': {'model_name': 'vit_small_patch16_224.augreg_in21k_ft_in1k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_small_patch16_224.augreg_in21k': {'config': {'model_name': 'vit_small_patch16_224.augreg_in21k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_tiny_patch16_224.in21k': {'config': {'model_name': 'vit_tiny_patch16_224.augreg_in21k',
   'pretrained': True,'num_classes':1000}}, 
    'vit_base_patch16_224.in21k': {'config': {'model_name': 'vit_base_patch16_224.augreg_in21k',
   'pretrained': True,'num_classes':1000}},    
   'vit_vkd_test50eps_adamw_wrongaug':{'config':{'model_name':'vit_base_patch16_224.in21k_ft_in1k','checkpoint_path': '/mnt/qb/hein/mmueller67/vkd/vkd/output/augreg50_ft_AdamWalpha0.0_zeta0.0_xeta1.0_gamma0.0_stu-vit_b_tea-vit_t/latest.pth.tar'}},
    'vit_base_patch16_224_miil.in21k_ft_in1k': {'config': {'model_name': 'vit_base_patch16_224_miil.in21k_ft_in1k',
   'pretrained': True}},
    'vit_base_patch16_224_miil': {'config': {'model_name': 'vit_base_patch16_224_miil',
   'pretrained': True}},
    'tresnet_v2_l.miil_in21k_ft_in1k': {'config': {'model_name': 'tresnet_v2_l.miil_in21k_ft_in1k',
   'pretrained': True}},
   'eva02_small_patch14_336.mim_in22k_ft_in1k':{'config': {'model_name': 'eva02_small_patch14_336.mim_in22k_ft_in1k',
   'pretrained': True}},
    'eva02_tiny_patch14_336.mim_in22k_ft_in1k': {'config': {'model_name': 'eva02_tiny_patch14_336.mim_in22k_ft_in1k',
   'pretrained': True}},
    'edgenext_small.usi_in1k': {'config': {'model_name': 'edgenext_small.usi_in1k',
   'pretrained': True}},
    'convnextv2_femto.fcmae_ft_in1k': {'config': {'model_name': 'convnextv2_femto.fcmae_ft_in1k',
   'pretrained': True}}, 
 'regnety_160': {'config': {'model_name': 'regnety_160',
   'pretrained': True}}, 
 'regnety_160.deit_in1k': {'config': {'model_name': 'regnety_160.deit_in1k',
   'pretrained': True}}, 
     'vit_tiny_patch16_384.augreg_in21k_ft_in1k': {'config': {'model_name': 'vit_tiny_patch16_384.augreg_in21k_ft_in1k',
   'pretrained': True}}, 
     'vit_tiny_patch16_384.augreg_in21k': {'config': {'model_name': 'vit_tiny_patch16_384.augreg_in21k_ft_in1k',
   'pretrained': True}}, 
 'vit_tiny_patch16_224.augreg_in21k_ft_in1k': {'config': {'model_name': 'vit_tiny_patch16_224.augreg_in21k_ft_in1k',
   'pretrained': True}}, 
 'deit_tiny_distilled_patch16_224.fb_in1k': {'config': {'model_name': 'deit_tiny_distilled_patch16_224.fb_in1k',
   'pretrained': True}}, 
 'deit_tiny_patch16_224.fb_in1k': {'config': {'model_name': 'deit_tiny_patch16_224.fb_in1k',
   'pretrained': True}}, 
 'tiny_vit_5m_224.dist_in22k_ft_in1k': {'config': {'model_name': 'tiny_vit_5m_224.dist_in22k_ft_in1k',
   'pretrained': True}}, 
 'tiny_vit_5m_224.in1k': {'config': {'model_name': 'tiny_vit_5m_224.in1k',
   'pretrained': True}}, 
    'BiT_m': {'config': {'model_name': 'resnetv2_101x1_bit.goog_in21k_ft_in1k', 'pretrained': True}},
    'BiT_s': {'config': {'model_name': 'resnetv2_101x1_bit.goog_in21k_ft_in1k',
                         'checkpoint_path': './model_weights/checkpoints/BiT-S-R101x1.npz'}},
    'vit_base_patch16_384.augreg_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_384.augreg_in21k_ft_in1k', 'pretrained': True}},
    'vit_base_patch16_224.augreg_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_224.augreg_in21k_ft_in1k', 'pretrained': True}},
    'vit_base_patch16_224.augreg2_in21k_ft_in1k':{'config': {'model_name': 'vit_base_patch16_224.augreg2_in21k_ft_in1k', 'pretrained': True}},
    'vit_base_patch16_224_21kpre': {'config': {'model_name': 'vit_base_patch16_224', 'pretrained': True}},
    'vit_base_patch16_384_21kpre': {'config': {'model_name': 'vit_base_patch16_384', 'pretrained': True}},
    'convnext_base_in22ft1k': {'config': {'model_name': 'convnext_base.fb_in22k_ft_in1k', 'pretrained': True}},
    'convnext_base': {'config': {'model_name': 'convnext_base', 'pretrained': True}},
    'convnext_tiny-22k': {'config': {'model_name': 'convnext_tiny.fb_in22k_ft_in1k_384', 'pretrained': True}},
    'convnext_tiny.fb_in1k': {'config': {'model_name': 'convnext_tiny.fb_in1k', 'pretrained': True, 'num_classes': 1000}},
    'swin_tiny_patch4_window7_224.ms_in1k': {'config': {'model_name': 'swin_tiny_patch4_window7_224.ms_in1k', 'pretrained': True, 'num_classes': 1000}},
    'deit3_base_patch16_224': {'config': {'model_name': 'deit3_base_patch16_224', 'pretrained': True}},
    'deit3_base_patch16_224_in21ft1k': {
        'config': {'model_name': 'deit3_base_patch16_224.fb_in22k_ft_in1k', 'pretrained': True}},
    'tf_efficientnetv2_m': {'config': {'model_name': 'tf_efficientnetv2_m', 'pretrained': True}},
    'tf_efficientnetv2_m_in21ft1k': {'config': {'model_name': 'tf_efficientnetv2_m.in21k_ft_in1k', 'pretrained': True}},
    'swinv2-22k': {'config': {'model_name': 'swinv2_base_window12to16_192to256.ms_in22k_ft_in1k', 'pretrained': True}},
    'swinv2-1k': {'config': {'model_name': 'swinv2_base_window16_256', 'pretrained': True}},
    'deit3-384-22k': {'config': {'model_name': 'deit3_base_patch16_384.fb_in22k_ft_in1k', 'pretrained': True}},
    'deit3-384-1k': {'config': {'model_name': 'deit3_base_patch16_384', 'pretrained': True}},
    'tf_efficientnet_b7_ns': {'config': {'model_name': 'tf_efficientnet_b7.ns_jft_in1k', 'pretrained': True}},
    'tf_efficientnet_b7': {'config': {'model_name': 'tf_efficientnet_b7', 'pretrained': True}},
    'resnet50.tv2_in1k': {'config': {'model_name': 'resnet50.tv2_in1k', 'pretrained': True}},
    'efficientnet_b0': {'config': {'model_name': 'efficientnet_b0', 'pretrained': True}},
    'vit_base_patch16_384_laion2b_in12k_in1k': {
        'config': {'model_name': 'vit_base_patch16_clip_384.laion2b_ft_in12k_in1k', 'pretrained': True}},
    'vit_base_patch16_384_laion2b_in1k': {
        'config': {'model_name': 'vit_base_patch16_clip_384.laion2b_ft_in1k', 'pretrained': True}},
    'vit_base_patch16_384_openai_in12k_in1k': {
        'config': {'model_name': 'vit_base_patch16_clip_384.openai_ft_in12k_in1k', 'pretrained': True}},
    'vit_base_patch16_384_openai_in1k': {
        'config': {'model_name': 'vit_base_patch16_clip_384.openai_ft_in1k', 'pretrained': True}},
    'vit_base_patch16_384': {'config': {'model_name': 'vit_base_patch16_384.augreg_in1k', 'pretrained': True},
                             'batch_size': 128, 'server': 'curie'},
    'xcit_medium_24_p16_224_dist': {'config': {'model_name': 'xcit_medium_24_p16_224.fb_dist_in1k', 'pretrained': True}},
    'xcit_medium_24_p16_224': {'config': {'model_name': 'xcit_medium_24_p16_224', 'pretrained': True}},
    'clip-ViT-B16': {'config': {'model_name': 'vit_base_patch16_clip_224.openai_ft_in1k',
                                'pretrained': True, 'num_classes': 1000}},
    'clip-ViT-L14-336': {'config': {'model_name': 'vit_large_patch14_clip_336.openai_ft_in12k_in1k',
                                    'pretrained': True, 'num_classes': 1000}},
    # ── Added: CLIP / MAE / BEiTv2 / DINOv2 ImageNet-1K models ────────────────
    # ViT CLIP In1k (LAION-2B pretrain, fine-tuned directly on IN-1K) — timm/hf
    'vit_base_patch16_clip_224.laion2b_ft_in1k': {'config': {'model_name': 'vit_base_patch16_clip_224.laion2b_ft_in1k',
   'pretrained': True, 'num_classes': 1000}},
    # BEiTv2 In1k (self-sup on IN-1K, fine-tuned on IN-1K) — timm/hf
    'beitv2_base_patch16_224.in1k_ft_in1k': {'config': {'model_name': 'beitv2_base_patch16_224.in1k_ft_in1k',
   'pretrained': True, 'num_classes': 1000}},
    # BEiTv2 In21k (self-sup on IN-1K, fine-tuned on IN-22K) — timm/hf. As with the
    # other *_in21k/_in22k backbones above, num_classes=1000 drops the 21841-class
    # head for a randomly initialised IN-1K head (no head is trained), so its
    # logits are random: only feature-based OOD scores are meaningful.
    'beitv2_base_patch16_224.in1k_ft_in22k': {'config': {'model_name': 'beitv2_base_patch16_224.in1k_ft_in22k',
   'pretrained': True, 'num_classes': 1000}},
    # DINOv2 ViT-B/14 backbone (LVD-142M) — timm/hf. num_classes=1000 attaches a
    # randomly initialised head (logits random); use feature-based OOD scores only.
    'vit_base_patch14_dinov2.lvd142m': {'config': {'model_name': 'vit_base_patch14_dinov2.lvd142m',
   'pretrained': True, 'num_classes': 1000}},
    # MAE In1k (facebookresearch/mae ViT-B fine-tuned on IN-1K). The official
    # checkpoint uses global average pooling + fc_norm, and its state_dict loads
    # directly into timm's vit_base_patch16_224 (global_pool='avg'). Download once:
    #   wget -P model_weights https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_base.pth
    # ViT In21K (augreg, 21843-class head). num_classes=1000 drops that head for a
    # random one: logit-based OOD scores are meaningless, use feature-based ones.
    'vit_base_patch16_224.augreg_in21k': {'config': {'model_name': 'vit_base_patch16_224.augreg_in21k',
   'pretrained': True, 'num_classes': 1000}},
    # EVA02 (MIM pretrain on IN-22K, no classifier at all) — same caveat: random
    # head, feature-based OOD scores only.
    'eva02_base_patch14_224.mim_in22k': {'config': {'model_name': 'eva02_base_patch14_224.mim_in22k',
   'pretrained': True, 'num_classes': 1000}},
    # DeiT3 base (IN-1K only) — native 1000-class head, no head fitting needed.
    'deit3_base_patch16_224.fb_in1k': {'config': {'model_name': 'deit3_base_patch16_224.fb_in1k',
   'pretrained': True, 'num_classes': 1000}},
    'mae_finetuned_vit_base': {'config': {'model_name': 'vit_base_patch16_224',
   'pretrained': False, 'num_classes': 1000, 'global_pool': 'avg',
   'checkpoint_path': 'model_weights/mae_finetuned_vit_base.pth'}},
}



imagenet_classes = ["tench", "goldfish", "great white shark", "tiger shark", "hammerhead shark", "electric ray", "stingray", "rooster", "hen", "ostrich", "brambling", "goldfinch", "house finch", "junco", "indigo bunting", "American robin", "bulbul", "jay", "magpie", "chickadee", "American dipper", "kite (bird of prey)", "bald eagle", "vulture", "great grey owl", "fire salamander", "smooth newt", "newt", "spotted salamander", "axolotl", "American bullfrog", "tree frog", "tailed frog", "loggerhead sea turtle", "leatherback sea turtle", "mud turtle", "terrapin", "box turtle", "banded gecko", "green iguana", "Carolina anole", "desert grassland whiptail lizard", "agama", "frilled-necked lizard", "alligator lizard", "Gila monster", "European green lizard", "chameleon", "Komodo dragon", "Nile crocodile", "American alligator", "triceratops", "worm snake", "ring-necked snake", "eastern hog-nosed snake", "smooth green snake", "kingsnake", "garter snake", "water snake", "vine snake", "night snake", "boa constrictor", "African rock python", "Indian cobra", "green mamba", "sea snake", "Saharan horned viper", "eastern diamondback rattlesnake", "sidewinder rattlesnake", "trilobite", "harvestman", "scorpion", "yellow garden spider", "barn spider", "European garden spider", "southern black widow", "tarantula", "wolf spider", "tick", "centipede", "black grouse", "ptarmigan", "ruffed grouse", "prairie grouse", "peafowl", "quail", "partridge", "african grey parrot", "macaw", "sulphur-crested cockatoo", "lorikeet", "coucal", "bee eater", "hornbill", "hummingbird", "jacamar", "toucan", "duck", "red-breasted merganser", "goose", "black swan", "tusker", "echidna", "platypus", "wallaby", "koala", "wombat", "jellyfish", "sea anemone", "brain coral", "flatworm", "nematode", "conch", "snail", "slug", "sea slug", "chiton", "chambered nautilus", "Dungeness crab", "rock crab", "fiddler crab", "red king crab", "American lobster", "spiny lobster", "crayfish", "hermit crab", "isopod", "white stork", "black stork", "spoonbill", "flamingo", "little blue heron", "great egret", "bittern bird", "crane bird", "limpkin", "common gallinule", "American coot", "bustard", "ruddy turnstone", "dunlin", "common redshank", "dowitcher", "oystercatcher", "pelican", "king penguin", "albatross", "grey whale", "killer whale", "dugong", "sea lion", "Chihuahua", "Japanese Chin", "Maltese", "Pekingese", "Shih Tzu", "King Charles Spaniel", "Papillon", "toy terrier", "Rhodesian Ridgeback", "Afghan Hound", "Basset Hound", "Beagle", "Bloodhound", "Bluetick Coonhound", "Black and Tan Coonhound", "Treeing Walker Coonhound", "English foxhound", "Redbone Coonhound", "borzoi", "Irish Wolfhound", "Italian Greyhound", "Whippet", "Ibizan Hound", "Norwegian Elkhound", "Otterhound", "Saluki", "Scottish Deerhound", "Weimaraner", "Staffordshire Bull Terrier", "American Staffordshire Terrier", "Bedlington Terrier", "Border Terrier", "Kerry Blue Terrier", "Irish Terrier", "Norfolk Terrier", "Norwich Terrier", "Yorkshire Terrier", "Wire Fox Terrier", "Lakeland Terrier", "Sealyham Terrier", "Airedale Terrier", "Cairn Terrier", "Australian Terrier", "Dandie Dinmont Terrier", "Boston Terrier", "Miniature Schnauzer", "Giant Schnauzer", "Standard Schnauzer", "Scottish Terrier", "Tibetan Terrier", "Australian Silky Terrier", "Soft-coated Wheaten Terrier", "West Highland White Terrier", "Lhasa Apso", "Flat-Coated Retriever", "Curly-coated Retriever", "Golden Retriever", "Labrador Retriever", "Chesapeake Bay Retriever", "German Shorthaired Pointer", "Vizsla", "English Setter", "Irish Setter", "Gordon Setter", "Brittany dog", "Clumber Spaniel", "English Springer Spaniel", "Welsh Springer Spaniel", "Cocker Spaniel", "Sussex Spaniel", "Irish Water Spaniel", "Kuvasz", "Schipperke", "Groenendael dog", "Malinois", "Briard", "Australian Kelpie", "Komondor", "Old English Sheepdog", "Shetland Sheepdog", "collie", "Border Collie", "Bouvier des Flandres dog", "Rottweiler", "German Shepherd Dog", "Dobermann", "Miniature Pinscher", "Greater Swiss Mountain Dog", "Bernese Mountain Dog", "Appenzeller Sennenhund", "Entlebucher Sennenhund", "Boxer", "Bullmastiff", "Tibetan Mastiff", "French Bulldog", "Great Dane", "St. Bernard", "husky", "Alaskan Malamute", "Siberian Husky", "Dalmatian", "Affenpinscher", "Basenji", "pug", "Leonberger", "Newfoundland dog", "Great Pyrenees dog", "Samoyed", "Pomeranian", "Chow Chow", "Keeshond", "brussels griffon", "Pembroke Welsh Corgi", "Cardigan Welsh Corgi", "Toy Poodle", "Miniature Poodle", "Standard Poodle", "Mexican hairless dog (xoloitzcuintli)", "grey wolf", "Alaskan tundra wolf", "red wolf or maned wolf", "coyote", "dingo", "dhole", "African wild dog", "hyena", "red fox", "kit fox", "Arctic fox", "grey fox", "tabby cat", "tiger cat", "Persian cat", "Siamese cat", "Egyptian Mau", "cougar", "lynx", "leopard", "snow leopard", "jaguar", "lion", "tiger", "cheetah", "brown bear", "American black bear", "polar bear", "sloth bear", "mongoose", "meerkat", "tiger beetle", "ladybug", "ground beetle", "longhorn beetle", "leaf beetle", "dung beetle", "rhinoceros beetle", "weevil", "fly", "bee", "ant", "grasshopper", "cricket insect", "stick insect", "cockroach", "praying mantis", "cicada", "leafhopper", "lacewing", "dragonfly", "damselfly", "red admiral butterfly", "ringlet butterfly", "monarch butterfly", "small white butterfly", "sulphur butterfly", "gossamer-winged butterfly", "starfish", "sea urchin", "sea cucumber", "cottontail rabbit", "hare", "Angora rabbit", "hamster", "porcupine", "fox squirrel", "marmot", "beaver", "guinea pig", "common sorrel horse", "zebra", "pig", "wild boar", "warthog", "hippopotamus", "ox", "water buffalo", "bison", "ram (adult male sheep)", "bighorn sheep", "Alpine ibex", "hartebeest", "impala (antelope)", "gazelle", "arabian camel", "llama", "weasel", "mink", "European polecat", "black-footed ferret", "otter", "skunk", "badger", "armadillo", "three-toed sloth", "orangutan", "gorilla", "chimpanzee", "gibbon", "siamang", "guenon", "patas monkey", "baboon", "macaque", "langur", "black-and-white colobus", "proboscis monkey", "marmoset", "white-headed capuchin", "howler monkey", "titi monkey", "Geoffroy's spider monkey", "common squirrel monkey", "ring-tailed lemur", "indri", "Asian elephant", "African bush elephant", "red panda", "giant panda", "snoek fish", "eel", "silver salmon", "rock beauty fish", "clownfish", "sturgeon", "gar fish", "lionfish", "pufferfish", "abacus", "abaya", "academic gown", "accordion", "acoustic guitar", "aircraft carrier", "airliner", "airship", "altar", "ambulance", "amphibious vehicle", "analog clock", "apiary", "apron", "trash can", "assault rifle", "backpack", "bakery", "balance beam", "balloon", "ballpoint pen", "Band-Aid", "banjo", "baluster / handrail", "barbell", "barber chair", "barbershop", "barn", "barometer", "barrel", "wheelbarrow", "baseball", "basketball", "bassinet", "bassoon", "swimming cap", "bath towel", "bathtub", "station wagon", "lighthouse", "beaker", "military hat (bearskin or shako)", "beer bottle", "beer glass", "bell tower", "baby bib", "tandem bicycle", "bikini", "ring binder", "binoculars", "birdhouse", "boathouse", "bobsleigh", "bolo tie", "poke bonnet", "bookcase", "bookstore", "bottle cap", "hunting bow", "bow tie", "brass memorial plaque", "bra", "breakwater", "breastplate", "broom", "bucket", "buckle", "bulletproof vest", "high-speed train", "butcher shop", "taxicab", "cauldron", "candle", "cannon", "canoe", "can opener", "cardigan", "car mirror", "carousel", "tool kit", "cardboard box / carton", "car wheel", "automated teller machine", "cassette", "cassette player", "castle", "catamaran", "CD player", "cello", "mobile phone", "chain", "chain-link fence", "chain mail", "chainsaw", "storage chest", "chiffonier", "bell or wind chime", "china cabinet", "Christmas stocking", "church", "movie theater", "cleaver", "cliff dwelling", "cloak", "clogs", "cocktail shaker", "coffee mug", "coffeemaker", "spiral or coil", "combination lock", "computer keyboard", "candy store", "container ship", "convertible", "corkscrew", "cornet", "cowboy boot", "cowboy hat", "cradle", "construction crane", "crash helmet", "crate", "infant bed", "Crock Pot", "croquet ball", "crutch", "cuirass", "dam", "desk", "desktop computer", "rotary dial telephone", "diaper", "digital clock", "digital watch", "dining table", "dishcloth", "dishwasher", "disc brake", "dock", "dog sled", "dome", "doormat", "drilling rig", "drum", "drumstick", "dumbbell", "Dutch oven", "electric fan", "electric guitar", "electric locomotive", "entertainment center", "envelope", "espresso machine", "face powder", "feather boa", "filing cabinet", "fireboat", "fire truck", "fire screen", "flagpole", "flute", "folding chair", "football helmet", "forklift", "fountain", "fountain pen", "four-poster bed", "freight car", "French horn", "frying pan", "fur coat", "garbage truck", "gas mask or respirator", "gas pump", "goblet", "go-kart", "golf ball", "golf cart", "gondola", "gong", "gown", "grand piano", "greenhouse", "radiator grille", "grocery store", "guillotine", "hair clip", "hair spray", "half-track", "hammer", "hamper", "hair dryer", "hand-held computer", "handkerchief", "hard disk drive", "harmonica", "harp", "combine harvester", "hatchet", "holster", "home theater", "honeycomb", "hook", "hoop skirt", "gymnastic horizontal bar", "horse-drawn vehicle", "hourglass", "iPod", "clothes iron", "carved pumpkin", "jeans", "jeep", "T-shirt", "jigsaw puzzle", "rickshaw", "joystick", "kimono", "knee pad", "knot", "lab coat", "ladle", "lampshade", "laptop computer", "lawn mower", "lens cap", "letter opener", "library", "lifeboat", "lighter", "limousine", "ocean liner", "lipstick", "slip-on shoe", "lotion", "music speaker", "loupe magnifying glass", "sawmill", "magnetic compass", "messenger bag", "mailbox", "tights", "one-piece bathing suit", "manhole cover", "maraca", "marimba", "mask", "matchstick", "maypole", "maze", "measuring cup", "medicine cabinet", "megalith", "microphone", "microwave oven", "military uniform", "milk can", "minibus", "miniskirt", "minivan", "missile", "mitten", "mixing bowl", "mobile home", "ford model t", "modem", "monastery", "monitor", "moped", "mortar and pestle", "graduation cap", "mosque", "mosquito net", "vespa", "mountain bike", "tent", "computer mouse", "mousetrap", "moving van", "muzzle", "metal nail", "neck brace", "necklace", "baby pacifier", "notebook computer", "obelisk", "oboe", "ocarina", "odometer", "oil filter", "pipe organ", "oscilloscope", "overskirt", "bullock cart", "oxygen mask", "product packet / packaging", "paddle", "paddle wheel", "padlock", "paintbrush", "pajamas", "palace", "pan flute", "paper towel", "parachute", "parallel bars", "park bench", "parking meter", "railroad car", "patio", "payphone", "pedestal", "pencil case", "pencil sharpener", "perfume", "Petri dish", "photocopier", "plectrum", "Pickelhaube", "picket fence", "pickup truck", "pier", "piggy bank", "pill bottle", "pillow", "ping-pong ball", "pinwheel", "pirate ship", "drink pitcher", "block plane", "planetarium", "plastic bag", "plate rack", "farm plow", "plunger", "Polaroid camera", "pole", "police van", "poncho", "pool table", "soda bottle", "plant pot", "potter's wheel", "power drill", "prayer rug", "printer", "prison", "missile", "projector", "hockey puck", "punching bag", "purse", "quill", "quilt", "race car", "racket", "radiator", "radio", "radio telescope", "rain barrel", "recreational vehicle", "fishing casting reel", "reflex camera", "refrigerator", "remote control", "restaurant", "revolver", "rifle", "rocking chair", "rotisserie", "eraser", "rugby ball", "ruler measuring stick", "sneaker", "safe", "safety pin", "salt shaker", "sandal", "sarong", "saxophone", "scabbard", "weighing scale", "school bus", "schooner", "scoreboard", "CRT monitor", "screw", "screwdriver", "seat belt", "sewing machine", "shield", "shoe store", "shoji screen / room divider", "shopping basket", "shopping cart", "shovel", "shower cap", "shower curtain", "ski", "balaclava ski mask", "sleeping bag", "slide rule", "sliding door", "slot machine", "snorkel", "snowmobile", "snowplow", "soap dispenser", "soccer ball", "sock", "solar thermal collector", "sombrero", "soup bowl", "keyboard space bar", "space heater", "space shuttle", "spatula", "motorboat", "spider web", "spindle", "sports car", "spotlight", "stage", "steam locomotive", "through arch bridge", "steel drum", "stethoscope", "scarf", "stone wall", "stopwatch", "stove", "strainer", "tram", "stretcher", "couch", "stupa", "submarine", "suit", "sundial", "sunglasses", "sunglasses", "sunscreen", "suspension bridge", "mop", "sweatshirt", "swim trunks / shorts", "swing", "electrical switch", "syringe", "table lamp", "tank", "tape player", "teapot", "teddy bear", "television", "tennis ball", "thatched roof", "front curtain", "thimble", "threshing machine", "throne", "tile roof", "toaster", "tobacco shop", "toilet seat", "torch", "totem pole", "tow truck", "toy store", "tractor", "semi-trailer truck", "tray", "trench coat", "tricycle", "trimaran", "tripod", "triumphal arch", "trolleybus", "trombone", "hot tub", "turnstile", "typewriter keyboard", "umbrella", "unicycle", "upright piano", "vacuum cleaner", "vase", "vaulted or arched ceiling", "velvet fabric", "vending machine", "vestment", "viaduct", "violin", "volleyball", "waffle iron", "wall clock", "wallet", "wardrobe", "military aircraft", "sink", "washing machine", "water bottle", "water jug", "water tower", "whiskey jug", "whistle", "hair wig", "window screen", "window shade", "Windsor tie", "wine bottle", "airplane wing", "wok", "wooden spoon", "wool", "split-rail fence", "shipwreck", "sailboat", "yurt", "website", "comic book", "crossword", "traffic or street sign", "traffic light", "dust jacket", "menu", "plate", "guacamole", "consomme", "hot pot", "trifle", "ice cream", "popsicle", "baguette", "bagel", "pretzel", "cheeseburger", "hot dog", "mashed potatoes", "cabbage", "broccoli", "cauliflower", "zucchini", "spaghetti squash", "acorn squash", "butternut squash", "cucumber", "artichoke", "bell pepper", "cardoon", "mushroom", "Granny Smith apple", "strawberry", "orange", "lemon", "fig", "pineapple", "banana", "jackfruit", "cherimoya (custard apple)", "pomegranate", "hay", "carbonara", "chocolate syrup", "dough", "meatloaf", "pizza", "pot pie", "burrito", "red wine", "espresso", "tea cup", "eggnog", "mountain", "bubble", "cliff", "coral reef", "geyser", "lakeshore", "promontory", "sandbar", "beach", "valley", "volcano", "baseball player", "bridegroom", "scuba diver", "rapeseed", "daisy", "yellow lady's slipper", "corn", "acorn", "rose hip", "horse chestnut seed", "coral fungus", "agaric", "gyromitra", "stinkhorn mushroom", "earth star fungus", "hen of the woods mushroom", "bolete", "corn cob", "toilet paper"]

NINCO_popular_datasets_subsamples_class_names = [
    'Places',
    'iNaturalist_OOD_Plants',
    'Species',
    'Imagenet_O',
    'OpenImage_O',
    'Textures'
]

models_clip = {'clip-ViT-B16': 'ViT-B/16', 'clip-ViT-L14-336': 'ViT-L/14@336px'}


def kl(p, q):
    return np.sum(np.where(p != 0, p * np.log(p / q), 0))


def all_equal(iterable):
    g = groupby(iterable)
    return next(g, True) and not next(g, False)


def classifier_head(model):
    """The checkpoint's final linear classifier (nn.Linear).

    timm's own accessor resolves it for every architecture it ships (EfficientNet's
    .classifier, ConvNeXt's .head.fc, ViT/Mixer's .head, ...); the explicit chain is
    the fallback for non-timm wrappers. Distilled DeiT returns (head, head_dist)
    from get_classifier(), so the chain picks its CLS head (.head)."""
    head = None
    if hasattr(model, 'get_classifier'):
        try:
            candidate = model.get_classifier()
            if isinstance(candidate, torch.nn.Linear):
                head = candidate
        except Exception:
            head = None
    if head is None:
        if hasattr(model, 'fc'):                 # ResNet
            head = model.fc
        elif hasattr(model, 'classifier'):       # EfficientNet(V2)
            head = model.classifier
        elif hasattr(model, 'head') and hasattr(model.head, 'fc'):
            head = model.head.fc                 # ConvNeXt, Swin, SwinV2
        elif hasattr(model, 'head'):             # ViT, DeiT, Mixer
            head = model.head
    if head is None or getattr(head, 'weight', None) is None:
        raise AttributeError(f'no linear classifier found on {type(model).__name__}')
    return head


def classifier_weights(model):
    """(W [C, D], b [C]) numpy arrays of classifier_head(model); b = 0 when bias-free."""
    head = classifier_head(model)
    w = head.weight.cpu().detach().numpy()
    b = (head.bias.cpu().detach().numpy()
         if getattr(head, 'bias', None) is not None
         else np.zeros(w.shape[0], dtype=w.dtype))
    return w, b


def logit_head_weights(model):
    """(W, b) with logits == features @ W.T + b for the cached pre-logit feature, or
    None when the logits are not one linear map of it -- distilled two-head DeiT
    (logits average head(CLS) and head_dist(dist token)) and the VKD models. For
    these, extract_features keeps writing train logits (needed: no GPU-free rebuild).
    OODScore re-checks the map against the cached ID-test logits before using it."""
    name = getattr(model, 'model_name', '')
    if 'vkd' in name or getattr(model, 'head_dist', None) is not None:
        return None
    if hasattr(model, 'get_classifier'):
        try:
            if isinstance(model.get_classifier(), (tuple, list)):
                return None
        except Exception:
            pass
    try:
        w, b = classifier_weights(model)
    except AttributeError:
        return None
    return w.astype(np.float64), b.astype(np.float64)


def logits_from_features(feats, w, b, chunk=100000):
    """features @ w.T + b in float64, chunked (replaces the cached train logits)."""
    out = np.empty((len(feats), w.shape[0]), dtype=np.float64)
    for s in range(0, len(feats), chunk):
        out[s:s + chunk] = np.asarray(feats[s:s + chunk], dtype=np.float64) @ w.T + b
    return out


def head_argmax(feats, w, b, chunk=100000):
    """argmax of features @ w.T + b, chunked (no full logit matrix in RAM)."""
    out = np.empty(len(feats), dtype=np.int64)
    for s in range(0, len(feats), chunk):
        out[s:s + chunk] = np.argmax(np.asarray(feats[s:s + chunk], dtype=np.float64) @ w.T + b, axis=-1)
    return out


def extract_features(model, dataset, savepath, wo_head=False, save_logits=True):
    """Cache features / labels_true (and logits unless save_logits=False) in 50k shards.
    The ImageNet train split is extracted with save_logits=False whenever
    logit_head_weights(model) can rebuild the logits from the features."""
    torch.backends.cudnn.benchmark = True
    # save
    if not os.path.exists(savepath):
        os.makedirs(savepath)
    model.eval()

    # slice dataloaders in train
    slice_length = 50000
    n_slices = -((-len(dataset)) // slice_length)
    index_slices = {}
    slice_datasets = {}

    for i in range(n_slices):
        # check if current iterate is already saved in directoy (for train
        files = os.listdir(savepath)
        complete = n_slices>1 # True for train, else False
        needed = ['features_{}.npy'.format(i), 'labels_true_{}.npy'.format(i)]
        if save_logits:
            needed.append('logits_{}.npy'.format(i))
        for feat in needed:
            if feat not in files:
                complete = False

        # if not, save create dataloader and save features
        # if True: #not complete:
        # complete = False
        if not complete:
            print('Extracting features set ', i)
            index_slices[i] = range(i * slice_length, min((i + 1) * slice_length, len(dataset)))
            slice_datasets[i] = torch.utils.data.Subset(dataset, index_slices[i])
            slice_datasets[i].__name__ = f'slice{index_slices[i].start}_to_{index_slices[i].stop}'
            slice_datasets[i].classes = dataset.classes
            dataloader = make_feature_dataloader(slice_datasets[i], model.batch_size)

            features = []
            logits_ = []
            labels_true = []
            with torch.no_grad():
                for (x, label) in tqdm(dataloader):
                    labels_true.append(label)
                    x = x.cuda()
                    feat_batch_preact = model.forward_features(x)
                    if 'vkd' in model.model_name:
                        x, x_dist, x_patch = feat_batch_preact
                        if 'clstkn' in model.model_name: # use class token embedding as feature
                            feat_batch=x#.copy().detach()
                        elif 'disttkn' in model.model_name: # use distillation token embeddng as feature
                            feat_batch=x_dist#.copy().detach()
                        else: # use pooled patch, which is used for feature distillation
                            feat_batch=x_patch.mean(1)
                        x = model.head(x)
                        x_dist = model.head_dist(x_dist)
                        # during inference, return the average of both classifier predictions
                        logits = (x + x_dist) / 2
                    else:
                        feat_batch = feat_batch_preact[:, 0] if wo_head else model.forward_head(feat_batch_preact,
                                                                                            pre_logits=True)
                        logits = model.forward_head(feat_batch_preact)

                    # project features if required
                    feat_batch = model.projector(feat_batch) if model.project_features else feat_batch

                    feat_batch = feat_batch.cpu().numpy()
                    logits = logits.cpu().numpy()
                    features.append(feat_batch)
                    logits_.append(logits)

            # save
            labels_true = torch.cat(labels_true).numpy()
            features = np.concatenate(features, axis=0)
            logits_ = np.concatenate(logits_, axis=0)
            predictions_dict = {'features_{}'.format(i): features,
                                'labels_true_{}'.format(i): labels_true}
            if save_logits:
                predictions_dict['logits_{}'.format(i)] = logits_

            for name, data in predictions_dict.items():
                np.save(savepath + '/' + name,
                        data)



def patch_token_norm(model):
    """Final token-wise norm still to apply to forward_features() output, or None.

    Token-pooled ViTs apply ``model.norm`` inside forward_features; avg-pooled ones
    (EVA-02, BEiT-v2, MAE) keep it Identity and normalise in ``model.fc_norm``.
    """
    norm = getattr(model, 'norm', None)
    if norm is not None and not isinstance(norm, torch.nn.Identity):
        return None
    fc_norm = getattr(model, 'fc_norm', None)
    if fc_norm is None or isinstance(fc_norm, torch.nn.Identity):
        raise NotImplementedError(f'{model.model_name}: no final token norm for patch features.')
    return fc_norm


def extract_patchmax_features(model, dataset, savepath):
    """Cache the per-dim MAX over the final-normed patch tokens (Method B's F2,
    extra-analysis/patch-maha/scripts/method_b_all.py::extract) as
    ``patchmax_{i}.npy`` shards next to ``features_{i}.npy``, with the same
    50k-sample slicing and dataloader so shard i is row-aligned with it.
    Token-sequence ViTs, plus Swin (its [B, H, W, D] map is flattened to tokens).
    """
    torch.backends.cudnn.benchmark = True
    os.makedirs(savepath, exist_ok=True)
    model.eval()
    token_norm = patch_token_norm(model)
    n_prefix = int(getattr(model, 'num_prefix_tokens', 0))
    slice_length = 50000
    n_slices = -((-len(dataset)) // slice_length)
    for i in range(n_slices):
        out = os.path.join(savepath, f'patchmax_{i}.npy')
        if n_slices > 1 and os.path.exists(out):
            continue
        print('Extracting patch-max features set ', i)
        subset = torch.utils.data.Subset(
            dataset, range(i * slice_length, min((i + 1) * slice_length, len(dataset))))
        feats = []
        with torch.no_grad():
            for x, _ in tqdm(make_feature_dataloader(subset, model.batch_size)):
                tokens = model.forward_features(x.cuda())
                if tokens.ndim == 4 and 'swin' in model.model_name:
                    # Swin: already-normed NHWC map; pre-logit = its spatial mean
                    tokens = tokens.flatten(1, 2)
                if tokens.ndim != 3:
                    raise NotImplementedError(
                        f'{model.model_name}: forward_features gives {tuple(tokens.shape)}, '
                        f'not a token sequence.')
                if token_norm is not None:
                    tokens = token_norm(tokens)
                feats.append(tokens[:, n_prefix:].max(1).values.float().cpu().numpy())
        np.save(out, np.concatenate(feats, axis=0))


def extract_openclip_embeddings(model, dataset, savepath, text=None):
    print(savepath)
    print('Len dataset: ',len(dataset))
    torch.backends.cudnn.benchmark = True
    # save
    if not os.path.exists(savepath):
        os.makedirs(savepath)
    model.eval()

    # slice dataloaders
    slice_length = 50000
    n_slices = -((-len(dataset)) // slice_length)
    index_slices = {}
    slice_datasets = {}

    for i in range(n_slices):
        print(i)
        # check if current iterate is already saved in directoy (for train
        files = os.listdir(savepath)
        complete = n_slices>1 # True for train, else False
        for feat in ['features_{}.npy'.format(i), 'labels_true_{}.npy'.format(i)]:
            if feat not in files:
                complete = False

        # if not, save create dataloader and save features
        # if True: #not complete:
        complete = False
        if not complete:
            print('Extracting features set ', i)
            index_slices[i] = range(i * slice_length, min((i + 1) * slice_length, len(dataset)))
            slice_datasets[i] = torch.utils.data.Subset(dataset, index_slices[i])
            slice_datasets[i].__name__ = f'slice{index_slices[i].start}_to_{index_slices[i].stop}'
            slice_datasets[i].classes = dataset.classes
            dataloader = make_feature_dataloader(slice_datasets[i], model.batch_size)

            features = []
            labels_true = []
            with torch.no_grad():
                for (x, label) in tqdm(dataloader):
                    labels_true.append(label)
                    x = x.cuda()

                    feat_batch = model.encode_image(x)

                    feat_batch = feat_batch.cpu().numpy()
                    features.append(feat_batch)
                    x=x.cpu()

            # save
            labels_true = torch.cat(labels_true).numpy()
            features = np.concatenate(features, axis=0)
            predictions_dict = {'features_{}'.format(i): features,
                                'labels_true_{}'.format(i): labels_true}

            for name, data in predictions_dict.items():
                np.save(savepath + '/' + name,
                        data)

    if text is not None:
        print('Extracting normal text...')
        # normal 'a photo of ...'
        tokenizer = open_clip.get_tokenizer(models_openclip[model.model_name]['basemodel'])
        text_inputs = torch.cat([tokenizer(f"a photo of a {c}") for c in text]).cuda()
        with torch.no_grad():
            text_encoded = model.encode_text(text_inputs).cpu().numpy()
        np.save(savepath + '/' + 'text_encoded_0',
                text_encoded)
        
        # cupl prompts
        print('Extracting Cupl prompts...')
        file_path='./model_outputs/cupl_prompts.json'
        # prompts = json.loads('./model_outputs/cupl_prompts.json')
        with open(file_path, 'r') as file:
            prompts = json.load(file)
        encoded_texts = []
        with torch.no_grad():
            for classname in imagenet_classes:
                encoded_class_text = model.encode_text(torch.cat([tokenizer(prompt) for prompt in prompts[classname]]).cuda())
                encoded_class_text/=encoded_class_text.norm(dim=-1,keepdim=True)
                encoded_class_text=encoded_class_text.mean(0) # encode prompts per class and compute average encoding
                encoded_class_text/=encoded_class_text.norm() # normalize
                encoded_texts.append(encoded_class_text.unsqueeze(0))
        zeroshot_weights = torch.cat(encoded_texts,dim=0).cpu().numpy()
        np.save(savepath + '/' + 'cupl_text_encoded_0',
                zeroshot_weights)
        # without mean reduction
        print('Extracting Cupl prompts without mean...')
        encoded_texts = []
        with torch.no_grad():
            for classname in imagenet_classes:
                encoded_class_text = model.encode_text(torch.cat([tokenizer(prompt) for prompt in prompts[classname]]).cuda())
                encoded_class_text/=encoded_class_text.norm(dim=-1,keepdim=True)
                encoded_texts.append(encoded_class_text.unsqueeze(0))
        zeroshot_weights = torch.cat(encoded_texts,dim=0).cpu().numpy()
        np.save(savepath + '/' + 'cuplnoreduction_text_encoded_0',
                zeroshot_weights)
        
        # template from openclip
        print('Extracting openclip templates...')
        with torch.no_grad():
            zeroshot_weights = []
            for classname in imagenet_classes:
                texts = [template.format(classname) for template in imagenet_templates] #format with class
                texts = tokenizer(texts).cuda() #tokenize
                class_embeddings = model.encode_text(texts) #embed with text encoder
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
                class_embedding = class_embeddings.mean(dim=0)
                class_embedding /= class_embedding.norm()
                zeroshot_weights.append(class_embedding)
            zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda().T.cpu().numpy()
        np.save(savepath + '/' + 'template_text_encoded_0',
                zeroshot_weights)
        # without mean reduction
        print('Extracting openclip templates without mean...')
        with torch.no_grad():
            zeroshot_weights = []
            for classname in imagenet_classes:
                texts = [template.format(classname) for template in imagenet_templates] #format with class
                texts = tokenizer(texts).cuda() #tokenize
                class_embeddings = model.encode_text(texts) #embed with text encoder
                class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
                zeroshot_weights.append(class_embeddings)
            zeroshot_weights=torch.stack(zeroshot_weights, dim=1).cuda().T.cpu().numpy()
        np.save(savepath + '/' + 'templatenoreduction_text_encoded_0',
                zeroshot_weights)


def extract_clip_embeddings(model, dataset, savepath, text=None, k=250):
    torch.backends.cudnn.benchmark = True
    # save
    if not os.path.exists(savepath):
        os.makedirs(savepath)

    dataloader = make_feature_dataloader(dataset, model.batch_size)
    features = []
    labels_true = []
    model.eval()
    with torch.no_grad():
        for i, (x, label) in tqdm(enumerate(dataloader)):
            labels_true.append(label)
            x = x.cuda()
            feat_batch = model.encode_image(x)

            feat_batch = feat_batch.cpu().numpy()
            features.append(feat_batch)
            if (i + 1) % k == 0:  # save every k batches
                labels_true = torch.cat(labels_true).numpy()
                features = np.concatenate(features, axis=0)
                predictions_dict = {'features_{}'.format(i): features,
                                    'labels_true_{}'.format(i): labels_true}

                for name, data in predictions_dict.items():
                    np.save(savepath + '/' + name,
                            data)  # with open(savepath + '/' + name, 'wb') as f:  #     pickle.dump(features, f)
                features = []
                labels_true = []

    # save remaining
    labels_true = torch.cat(labels_true).numpy()
    features = np.concatenate(features, axis=0)
    predictions_dict = {'features_{}'.format(0): features, 'labels_true_{}'.format(0): labels_true}
    # text embeddings of labels
    if text is not None:
        text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in text]).cuda()
        with torch.no_grad():
            text_encoded = model.encode_text(text_inputs)
        predictions_dict['text_encoded_0'] = text_encoded.cpu().numpy()

    #

    for name, data in predictions_dict.items():
        np.save(savepath + '/' + name,
                data)


def auroc_ood(values_in: np.ndarray, values_out: np.ndarray) -> float:
    """
    Implementation of Area-under-Curve metric for out-of-distribution detection.
    The higher the value the better.

    Args:
        values_in: Maximal confidences (i.e. maximum probability per each sample)
            for in-domain data.
        values_out: Maximal confidences (i.e. maximum probability per each sample)
            for out-of-domain data.

    Returns:
        Area-under-curve score.
    """
    if len(values_in) * len(values_out) == 0:
        return np.NAN
    y_true = len(values_in) * [1] + len(values_out) * [0]
    y_score = np.nan_to_num(np.concatenate([values_in, values_out]).flatten())
    return roc_auc_score(y_true, y_score)


def fpr_at_tpr(values_in: np.ndarray, values_out: np.ndarray, tpr: float) -> float:
    """
    Calculates the FPR at a particular TRP for out-of-distribution detection.
    The lower the value the better.

    Args:
        values_in: Maximal confidences (i.e. maximum probability per each sample)
            for in-domain data.
        values_out: Maximal confidences (i.e. maximum probability per each sample)
            for out-of-domain data.
        tpr: (1 - true positive rate), for which probability threshold is calculated for
            in-domain data.

    Returns:
        False positive rate on out-of-domain data at (1 - tpr) threshold.
    """
    if len(values_in) * len(values_out) == 0:
        return np.NAN
    t = np.quantile(values_in, (1 - tpr))
    fpr = (values_out >= t).mean()
    return fpr


def set_seed(seed=42):
    # Set the seed for the random module
    random.seed(seed)

    # Set the seed for numpy
    np.random.seed(seed)

    # Set the seed for torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU setups

    # Ensure deterministic behavior in some operations, which can slightly impact performance
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────────────────────────────────────────────────────────────
# DINOv3 (facebookresearch/dinov3 via torch.hub)
# ──────────────────────────────────────────────────────────────────────────────
# DINOv3 is not packaged in timm 1.0.11 (nor in transformers 4.45.2, which only
# ships dinov2), so it is loaded through torch.hub and wrapped to expose the
# timm-style interface the feature-extraction pipeline expects:
#   forward_features(x) -> [B, 1+Np, D] (CLS at index 0), forward_head(feat,
#   pre_logits=), .blocks, .norm, and a .pretrained_cfg for resolve_data_config().
# The backbone is self-supervised (no classifier), so a randomly initialised
# head is attached exactly like the DINOv2 timm entries above; only feature-based
# OOD scores (pre-logit CLS embedding) are meaningful.

# Registry key -> torch.hub entrypoint name (in facebookresearch/dinov3 hubconf).
DINOV3_HUB_ENTRYPOINTS = {
    'dinov3-vitb16-pretrain-lvd1689m': 'dinov3_vitb16',
}


class DinoV3Wrapper(torch.nn.Module):
    """Adapt a facebookresearch/dinov3 backbone to the timm-style API used by
    ``extract_features`` / ``extract_intermediate_features``."""

    def __init__(self, backbone, num_classes=1000, input_size=224, crop_pct=0.875):
        super().__init__()
        self.backbone = backbone
        # Expose blocks/norm directly so get_layer_config() can hook them.
        self.blocks = backbone.blocks
        self.norm = backbone.norm
        embed_dim = getattr(backbone, 'embed_dim', None)
        if embed_dim is None:
            embed_dim = self.norm.normalized_shape[0]
        # Fresh IN-1K head (backbone is self-supervised; logits are not the focus).
        self.head = torch.nn.Linear(embed_dim, num_classes)
        # Consumed by timm.data.resolve_data_config() to build the eval transform.
        self.pretrained_cfg = {
            'input_size': (3, input_size, input_size),
            'interpolation': 'bicubic',
            'mean': (0.485, 0.456, 0.406),
            'std': (0.229, 0.224, 0.225),
            'crop_pct': crop_pct,
            'crop_mode': 'center',
            'num_classes': num_classes,
        }

    def forward_features(self, x):
        out = self.backbone.forward_features(x)
        if isinstance(out, dict):
            # dinov2/v3 return normalized tokens; rebuild a [B, 1+Np, D] sequence
            # with the CLS token at index 0 (register tokens dropped).
            cls = out['x_norm_clstoken']          # [B, D]
            patch = out['x_norm_patchtokens']     # [B, Np, D]
            return torch.cat([cls.unsqueeze(1), patch], dim=1)
        return out  # fallback: assume [B, N, D] with CLS at index 0

    def forward_head(self, feat, pre_logits=False):
        cls = feat[:, 0]
        return cls if pre_logits else self.head(cls)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


def create_dinov3_model(model_name, num_classes=1000):
    """Build a DINOv3 backbone via torch.hub and wrap it for the pipeline.

    Configurable via environment variables:
        DINOV3_HUB_REPO    torch.hub repo/dir   (default 'facebookresearch/dinov3')
        DINOV3_HUB_SOURCE  'github' [default] or 'local' (path in DINOV3_HUB_REPO)
        DINOV3_WEIGHTS     path to the gated checkpoint
                           (default 'model_weights/<model_name>.pth')

    The LVD-1689M weights are gated on HuggingFace (facebook/<model_name>); download
    them once and either place the file at model_weights/<model_name>.pth or point
    $DINOV3_WEIGHTS at it.
    """
    entry = DINOV3_HUB_ENTRYPOINTS.get(model_name)
    if entry is None:
        raise NotImplementedError(f'No DINOv3 hub entrypoint mapped for {model_name!r}.')
    repo = os.environ.get('DINOV3_HUB_REPO', 'facebookresearch/dinov3')
    source = os.environ.get('DINOV3_HUB_SOURCE', 'github')
    weights = os.environ.get(
        'DINOV3_WEIGHTS', os.path.join('model_weights', f'{model_name}.pth'))
    if not os.path.isfile(weights):
        raise FileNotFoundError(
            f'DINOv3 weights not found at {weights!r}. Download the gated checkpoint '
            f'facebook/{model_name} (HuggingFace) and set $DINOV3_WEIGHTS, or place it '
            f'at model_weights/{model_name}.pth.')
    backbone = torch.hub.load(repo, entry, source=source, weights=weights)
    return DinoV3Wrapper(backbone, num_classes=num_classes)


# ──────────────────────────────────────────────────────────────────────────────
# MM++: Intermediate feature extraction utilities
# ──────────────────────────────────────────────────────────────────────────────

def get_layer_config(model, model_name):
    """
    Returns a list of (layer_name, module, pool_type) for intermediate layer hooking.

    pool_type:
      'cls'          – take dim-1 index 0 from [B, N, D] (ViT CLS token)
      'mean_seq'     – mean over dim-1 from [B, N, D] or [B, H*W, C]
      'mean_spatial' – mean over dims (2, 3) from [B, C, H, W]
    """
    name = model_name.lower()
    layers = []

    if any(x in name for x in ['vit_', 'vit-', 'deit3_', 'deit_', 'eva02_', 'xcit_', 'beit', 'dinov3']):
        # Match the model's OWN pooling. Token-pooled ViTs classify from the CLS
        # token after model.norm; average-pooled ones (e.g. BEiT-v2, where
        # model.norm is an Identity and the LayerNorm lives in model.fc_norm)
        # classify from the mean of the patch tokens after fc_norm. Using CLS on
        # an avg-pooled model yields a feature the classifier never sees -- for
        # beitv2_base_patch16_224 it differs from the true pre-logit feature by
        # ~293 in max-abs, so every downstream statistic would be fitted on the
        # wrong representation.
        avg_pooled = getattr(model, 'global_pool', 'token') == 'avg'
        n_prefix = int(getattr(model, 'num_prefix_tokens', 1))
        block_pool = f'mean_patch{n_prefix}' if avg_pooled else 'cls'
        for i, block in enumerate(model.blocks):
            layers.append((f'block_{i:02d}', block, block_pool))
        # Final pre-logit feature: post-norm CLS (token pooling) or fc_norm output
        # (avg pooling; fc_norm is applied AFTER pooling so it is already [B, D]).
        if avg_pooled and hasattr(model, 'fc_norm'):
            layers.append(('norm', model.fc_norm, 'identity'))
        elif hasattr(model, 'norm'):
            layers.append(('norm', model.norm, 'cls'))
    elif 'mixer_' in name:
        for i, block in enumerate(model.blocks):
            layers.append((f'block_{i:02d}', block, 'mean_seq'))
    elif 'swin' in name:
        stage_list = model.layers if hasattr(model, 'layers') else model.stages
        for i, stage in enumerate(stage_list):
            for j, block in enumerate(stage.blocks):
                layers.append((f'stage_{i}_block_{j:02d}', block, 'mean_seq'))
        if hasattr(model, 'norm'):
            layers.append(('norm', model.norm, 'mean_seq'))
    elif 'convnext' in name:
        for i, stage in enumerate(model.stages):
            for j, block in enumerate(stage.blocks):
                layers.append((f'stage_{i}_block_{j:02d}', block, 'mean_spatial'))
        if hasattr(model, 'head') and hasattr(model.head, 'norm'):
            layers.append(('norm', model.head.norm, 'mean_spatial'))
    elif any(x in name for x in ['resnet', 'resnext', 'resnetv2']):
        for attr in ['layer1', 'layer2', 'layer3', 'layer4']:
            if hasattr(model, attr):
                layers.append((attr, getattr(model, attr), 'mean_spatial'))
    elif 'efficient' in name:
        for i, block_group in enumerate(model.blocks):
            layers.append((f'blocks_{i:02d}', block_group, 'mean_spatial'))

    return layers


def _pool_hook_output(feat, pool_type):
    """Pool a hooked feature tensor to shape [B, D]."""
    if isinstance(feat, (tuple, list)):
        feat = feat[0]
    feat = feat.detach().float()
    if pool_type == 'identity':
        return feat                            # already [B, D] (post-pool fc_norm)
    elif pool_type.startswith('mean_patch'):
        n_prefix = int(pool_type[len('mean_patch'):] or 1)
        return feat[:, n_prefix:].mean(dim=1)  # [B, N, D] → [B, D] (avg pooling)
    elif pool_type == 'cls':
        return feat[:, 0]                      # [B, N, D] → [B, D]
    elif pool_type == 'mean_seq':
        if feat.dim() == 3:
            return feat.mean(dim=1)            # [B, N, D] → [B, D]
        elif feat.dim() == 4:
            return feat.mean(dim=(1, 2))       # [B, H, W, C] → [B, C]
    elif pool_type == 'mean_spatial':
        if feat.dim() == 4:
            return feat.mean(dim=(2, 3))       # [B, C, H, W] → [B, C]
        elif feat.dim() == 3:
            return feat.mean(dim=1)
    return feat


def extract_intermediate_features(model, dataset, savepath):
    """
    Extract intermediate layer features via forward hooks and save to disk.

    For each layer returned by get_layer_config(), registers a hook that
    captures the output and reduces it to [B, D] via _pool_hook_output().

    Saved files:
        {savepath}/layer_names.json                    – ordered layer name list
        {savepath}/layer_{name}_features_{i}.npy       – per-layer per-slice arrays

    Args:
        model:    timm model with .model_name and .batch_size attributes
        dataset:  torch Dataset
        savepath: output directory

    Returns:
        list of layer names (in order)
    """
    import json

    layer_config = get_layer_config(model, model.model_name)
    if not layer_config:
        raise ValueError(
            f'No intermediate layer configuration found for model: {model.model_name}. '
            f'Add an entry in get_layer_config().'
        )
    layer_names = [name for name, _, _ in layer_config]

    os.makedirs(savepath, exist_ok=True)
    with open(os.path.join(savepath, 'layer_names.json'), 'w') as f:
        json.dump(layer_names, f)

    torch.backends.cudnn.benchmark = True
    model.eval()

    slice_length = 50000
    n_slices = -((-len(dataset)) // slice_length)

    for slice_i in range(n_slices):
        all_done = all(
            os.path.exists(os.path.join(savepath, f'layer_{n}_features_{slice_i}.npy'))
            for n in layer_names
        )
        if all_done:
            print(f'[MM++] Intermediate features slice {slice_i} already cached.')
            continue

        print(f'[MM++] Extracting intermediate features, slice {slice_i}/{n_slices}...')
        indices = list(range(slice_i * slice_length,
                             min((slice_i + 1) * slice_length, len(dataset))))
        subset = torch.utils.data.Subset(dataset, indices)
        dataloader = make_feature_dataloader(subset, model.batch_size)

        captured = {n: [] for n in layer_names}

        hooks = []
        for lname, module, pool_type in layer_config:
            def make_hook(n, pt):
                def hook(mod, inp, out):
                    captured[n].append(_pool_hook_output(out, pt).cpu().numpy())
                return hook
            hooks.append(module.register_forward_hook(make_hook(lname, pool_type)))

        with torch.no_grad():
            for (x, _) in tqdm(dataloader, desc=f'Slice {slice_i}'):
                model(x.cuda())

        for h in hooks:
            h.remove()

        for lname in layer_names:
            feats = np.concatenate(captured[lname], axis=0)
            np.save(os.path.join(savepath, f'layer_{lname}_features_{slice_i}.npy'), feats)
            captured[lname] = []  # free memory

    return layer_names


def load_intermediate_features(savepath, n_expected):
    """
    Load all per-layer features saved by extract_intermediate_features().

    Args:
        savepath:   directory containing layer_names.json and *.npy files
        n_expected: expected total number of samples (sanity check)

    Returns:
        list of np.ndarray [N, D_l] (one per layer), or None if incomplete
    """
    import json

    names_path = os.path.join(savepath, 'layer_names.json')
    if not os.path.exists(names_path):
        return None
    with open(names_path) as f:
        layer_names = json.load(f)

    layer_feats = []
    for lname in layer_names:
        parts = sorted(
            [fn for fn in os.listdir(savepath)
             if fn.startswith(f'layer_{lname}_features_') and fn.endswith('.npy')],
            key=lambda x: int(x.split('_')[-1].replace('.npy', ''))
        )
        if not parts:
            return None
        feats = np.concatenate(
            [np.load(os.path.join(savepath, p)) for p in parts], axis=0
        )
        if len(feats) != n_expected:
            print(f'[MM++] Warning: expected {n_expected} samples for layer {lname}, '
                  f'got {len(feats)}. Re-run extract_intermediate_features.')
            return None
        layer_feats.append(feats.astype(np.float64))

    return layer_feats


def intermediate_features_complete(savepath, n_expected, n_layers=None):
    """Cheap completeness check for cached intermediate features.

    Verifies ``layer_names.json`` exists, has ``n_layers`` entries (if given),
    and that every layer's shards together contain exactly ``n_expected``
    samples -- reading only the .npy headers via ``mmap_mode='r'`` so nothing
    is loaded into RAM. Use this instead of ``load_intermediate_features`` when
    the features are streamed from disk downstream (e.g. the MM++ train fits),
    to avoid materialising the full train set (~100+ GB) in memory.

    Returns True if complete, False otherwise.
    """
    names_path = os.path.join(savepath, 'layer_names.json')
    if not os.path.exists(names_path):
        return False
    with open(names_path) as f:
        layer_names = json.load(f)
    if n_layers is not None and len(layer_names) != n_layers:
        return False

    for lname in layer_names:
        parts = [fn for fn in os.listdir(savepath)
                 if fn.startswith(f'layer_{lname}_features_') and fn.endswith('.npy')]
        if not parts:
            return False
        total = 0
        for p in parts:
            try:
                arr = np.load(os.path.join(savepath, p), mmap_mode='r')
            except Exception:
                return False
            total += arr.shape[0]
            del arr
        if total != n_expected:
            print(f'[MM++] Warning: expected {n_expected} samples for layer {lname}, '
                  f'got {total}. Re-run extract_intermediate_features.')
            return False
    return True

