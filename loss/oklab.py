'''oklab.py  Oklab implementation in PyTorch. 

Paul Yang 2025

Reference: https://bottosson.github.io/posts/oklab/
'''

import math

import numpy as np
import torch

def rgb_to_linear(rgb_img: torch.Tensor):
    '''Convert an sRGB image to linear RGB.

    @param rgb_img: the input sRGB image tensor with shape (..., 3, H, W) and values in [0, 1]

    Credit: https://bottosson.github.io/posts/colorwrong/#what-can-we-do%3F
    '''
    THRESHOLD = 0.04045
    return torch.where(
            rgb_img < THRESHOLD,
            rgb_img / 12.92,
            ((rgb_img + 0.055) / 1.055) ** 2.4
            )

def linear_to_rgb(linear_img: torch.Tensor):
    '''Convert a linear RGB image to sRGB.

    @param linear_img: the input linear RGB image tensor with shape (..., 3, H, W) and values in [0, 1]

    Credit: https://bottosson.github.io/posts/colorwrong/#what-can-we-do%3F
    '''
    THRESHOLD = 0.0031308
    return torch.where(
            linear_img < THRESHOLD,
            linear_img * 12.92,
            1.055 * (linear_img ** (1 / 2.4)) - 0.055
            )

# Use this by RGB_TO_OKLAB_MAT @ [r, g, b]
RGB_TO_LMS_MAT = torch.tensor([
    [0.4122214708, 0.5363325363, 0.0514459929],
	[0.2119034982, 0.6806995451, 0.1073969566],
	[0.0883024619, 0.2817188376, 0.6299787005],
    ])
LMSNL_TO_OKLAB_MAT = torch.tensor([
    [ 0.2104542553,  0.7936177850, -0.0040720468],
    [ 1.9779984951, -2.4285922050,  0.4505937099],
    [ 0.0259040371,  0.7827717662, -0.8086757660],
    ])

def linear_rgb_to_oklab(linear_img: torch.Tensor):
    '''Convert a linear RGB image to Oklab color space.

    @param linear_img: the input linear RGB image tensor with shape (..., 3, H, W) and values in [0, 1]
    @return: the output Oklab image tensor with shape (..., 3, H, W)
    '''
    assert linear_img.shape[-3] == 3, "Input image must have 3 channels in RGB"
    # Move channels to last dimension for matrix multiplication
    orig_shape = linear_img.shape
    img = linear_img.permute(*range(len(orig_shape)-3), -2, -1, -3)  # (..., H, W, 3)
    # RGB to LMS
    lms = torch.matmul(img, RGB_TO_LMS_MAT.T.to(linear_img.device))  # (..., H, W, 3)
    # Non-linear transform
    lms_nl = lms.clamp(min=0.).pow(1/3)  # (..., H, W, 3)
    # LMSNL to Oklab
    oklab = torch.matmul(lms_nl, LMSNL_TO_OKLAB_MAT.T.to(linear_img.device))  # (..., H, W, 3)
    # Move channels back to original position
    oklab = oklab.permute(*range(len(orig_shape)-3), -1, -3, -2)  # (..., 3, H, W)
    return oklab



