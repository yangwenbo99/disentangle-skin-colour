from importlib import import_module
from typing import List, Optional, Dict, Union

import torch
import torch.nn.functional as F
from torch import nn

import model.common as common
from moco.builder import MoCo
from model.mirnet_v2 import MIRNet_v2

class LPEL(nn.Module):
    '''
    LPE, local version

    Input patch size is assumed to be a multiple of 128, 
    k is assumed to be an odd number that is less than 32
    '''
    def __init__(self, dim=256, out_dim=256, k=13):
        # distortion encoder
        super(LPEL, self).__init__()

        assert k % 2 == 1, 'k should be odd'

        ############################################
        # Long-range branch
        ############################################

        # We first need to calculate the paddings
        s = (k - 1) // 2
        # Ideally, we want h = output_size, but it is impossible, because
        # output_size = floor((h + 2 * p - 1 - 2 * s) / s) * s - 2 * p' + 2 * s + 1
        # After some careful calculation, we know that
        # output_size = floor((h + 2 * (p  - p')) / s) * s
        # We set p' = 0, p = s // 2.  Then we can guarentee that the 
        # output_size >= h, and the max difference is s
        # This allows us to discard the last rows and columns of the output
        p = s // 2
        self._s = s  # Keep this for debugging

        LPE_p = [
            # [b, 3, h, w], e.g. [b, 3, 256, 256]
            common.Conv2dBlock(3, dim // 4, k, s, padding=p, norm='batch', activation='lrelu', pad_type='zero'),
            # [b, dim // 4, h // r, w // r], where r == (k-1) // 2, e.g. [b, 64, 42, 42]
            common.Conv2dBlock(dim // 4, dim // 4, 3, 1, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            # [b, dim // 4, h // r, w // r], e.g. [b, 64, 42, 42]
            common.Conv2dBlock(dim // 4, dim // 2, 3, 1, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim // 2, dim // 2, 3, 1, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            # [b, dim // 4, h // r, w // r], e.g. [b, 64, 42, 42]
            nn.ConvTranspose2d(dim // 2, dim, k, stride=s, padding=0),
            # [b, dim, h, w], e.g. [b, 256, 256, 256]
            nn.AvgPool2d(kernel_size=2)
        ]

        ############################################
        # Short-range branch
        ############################################
        LPE_l = [
            common.Conv2dBlock(3, dim // 4, 3, 1, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim // 4, dim // 4, 1, 1, padding=0, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim // 4, dim // 2, 3, 2, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim // 2, dim // 2, 1, 1, padding=0, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim // 2, dim, 3, 1, padding=1, norm='batch', activation='lrelu', pad_type='zero'),
            common.Conv2dBlock(dim, dim, 1, 1, padding=0, norm='batch', activation='lrelu', pad_type='zero'),
        ]

        self.LPE_p = nn.Sequential(*LPE_p)
        self.LPE_l = nn.Sequential(*LPE_l)
        self.avg = nn.AdaptiveAvgPool2d(1)

        self.last_mlp = nn.Sequential(
                nn.Conv2d(dim*2, dim, 1),
                nn.LeakyReLU(0.1, True), 
                nn.Conv2d(dim, out_dim, 1), 
                nn.Sigmoid()
                )
        self.out_dim = out_dim
        # Shape of output: [b, out_dim, h // 2, w // 2]

    def forward(self, x):
        '''
        @param x[b, c, h, w]
        @returns [b, out_dim, h // 2, w // 2], in this case, it will be a dummy
            all elements will be 0.5
        '''
        out = torch.ones(x.size(0), self.out_dim, x.size(2) // 2, x.size(3) // 2, device=x.device)
        out *= 0.5
        return out, out

