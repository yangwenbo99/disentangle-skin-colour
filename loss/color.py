import json
from typing import Callable, List, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F
from IQA_pytorch import DISTS
from kornia.filters import gaussian_blur2d as gblur
from piq import information_weighted_ssim, psnr, ssim, vif_p
from piq.functional import gaussian_filter
from piq.ssim import _reduce
from torch import nn
from kornia.color import rgb_to_lab

from model import common
from .ciede2000 import rgb2xyz, rgb2lab_diff, ciede2000_diff, weighted_ciede2000_diff
from .oklab import rgb_to_linear, linear_rgb_to_oklab

def get_color_losses(color_loss_args: str, n_GPUs=-1):
    '''Get color loss function

    The check for whether color loss is enabled is shofted to the trainer. 
    '''
    color_loss = []
    color_loss_w = []
    color_loss_name = []
    for closs_raw in color_loss_args.strip(",").split(","):
        clossw, closs = closs_raw.split("*")
        clossw = float(clossw)
        closs = closs.lower()
        color_loss_w.append(clossw)
        color_loss_name.append(closs)
        if closs == "lab":
            loss_fn = ColorLoss(to_lab=True, normalize_minmax=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "rgb":
            loss_fn = ColorLoss(to_lab=False, normalize_minmax=False).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "rgbn":
            loss_fn = ColorLoss(to_lab=False, normalize_minmax=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == 'rgb_weighted':
            loss_fn = ColorLoss(to_lab=False, normalize_minmax=False, weighted=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == 'rgbn_weighted_lessblur':
            loss_fn = ColorLoss(to_lab=False, normalize_minmax=True, weighted=True, sigma=5).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "resnet_softmax":
            from .resnet_latent import ResNetDist
            assert n_GPUs > 0
            resnet_dist = ResNetDist(apply_softmax=True).cuda()
            if n_GPUs > 1:
                resnet_dist = nn.DataParallel(resnet_dist, range(n_GPUs))
                color_loss.append(lambda x, y: resnet_dist(x, y).mean())
            else:
                color_loss.append(resnet_dist)
        elif closs == "ciede2000" or closs == "ciede":
            loss_fn = CIEDE2000Loss(weighted=False).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "ciede2000_weighted" or closs == "ciede_weighted":
            loss_fn = CIEDE2000Loss(weighted=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "ciede2000_blur" or closs == "ciede_blur":
            loss_fn = CIEDE2000Loss(weighted=False, with_blur=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "ciede2000_weighted_blur" or closs == "ciede_weighted_blur":
            loss_fn = CIEDE2000Loss(weighted=True, with_blur=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "oklab":
            loss_fn = OklabLoss(weighted=False).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "oklab_weighted":
            loss_fn = OklabLoss(weighted=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "oklab_weighted_blur":
            loss_fn = OklabLoss(weighted=True, with_blur=True).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        elif closs == "oorpenalty":
            loss_fn = OutOfRangePenalty(min_val=-1.0, max_val=1.0).cuda()
            loss_fn.eval()
            color_loss.append(loss_fn.cuda())
        else:
            assert False, f'No color loss with the name {closs} available'
        print(f"[*] Using color loss: {closs}, weight: {clossw}")
    return color_loss, color_loss_w, color_loss_name


class ColorLoss(nn.Module):
    ''' Note that the normalization method is different from the previous version
    '''
    def __init__(self, to_lab=False, 
                 normalize_minmax=False, weighted=False,
                 sigma=50):
        super(ColorLoss, self).__init__()
        self.to_lab = to_lab
        self.normalize_minmax = normalize_minmax
        channel = 2 if to_lab else 3
        self._gaussian = common.GaussionSmoothLayer(channel=channel, kernel_size=45, sigma=sigma)
        self.weighted = weighted
        for param in self._gaussian.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        '''
        @param x: the reference image (B, 3, H, W), range [-1, 1]
        @param y: the target image (B, 3, H, W), range [-1, 1]
        '''
        x = (x + 1) / 2                 # [-1, 1] -> [0, 1]
        y = (y + 1) / 2
        if self.normalize_minmax:
            xmin = x.amin(dim=[1, 2, 3], keepdim=True)
            xmax = x.amax(dim=[1, 2, 3], keepdim=True)
            ymin = y.amin(dim=[1, 2, 3], keepdim=True)
            ymax = y.amax(dim=[1, 2, 3], keepdim=True)
            x = (x - xmin) / (xmax - xmin)
            y = (y - ymin) / (ymax - ymin)
        if self.to_lab:
            x = rgb_to_lab(x)[:, 1:3, :, :] / 128       # [-128, 127] -> [-1, 1]
            y = rgb_to_lab(y)[:, 1:3, :, :] / 128
        x = self._gaussian(x)
        y = self._gaussian(y)

        if self.weighted:
            # B, C, H, W
            mean_color = x.mean(dim=[-1, -2], keepdim=True)
            # B, 1, H, W
            dist_to_mean = ((x - mean_color) ** 2).sum(dim=1, keepdim=True).sqrt()
            # B, 1, H, W
            weights = dist_to_mean / (dist_to_mean.sum(dim=[-1, -2], keepdim=True) + 1e-8)
            loss = ((x - y).abs() * weights).sum(dim=[-1, -2]).mean()
        else:
            loss = (x - y).abs().mean()
        return loss


class CIEDE2000Loss(nn.Module):
    def __init__(self, weighted: bool = False, with_blur: bool = False):
        super(CIEDE2000Loss, self).__init__()
        self.weighted = weighted
        self.with_blur = with_blur
        if with_blur:
            self._gaussian = common.GaussionSmoothLayer(channel=3, kernel_size=45, sigma=18)
            for param in self._gaussian.parameters():
                param.requires_grad_(False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        '''
        @param x: the reference image (B, 3, H, W), range [-1, 1]
        @param y: the target image (B, 3, H, W), range [-1, 1]

        The order of x and y matters for our weighted version
        '''
        x = (x + 1) / 2                 # [-1, 1] -> [0, 1]
        y = (y + 1) / 2
        if self.with_blur:
            x = self._gaussian(x)
            y = self._gaussian(y)
        x.clamp_(0, 1)
        y.clamp_(0, 1)
        if self.weighted:
            loss = weighted_ciede2000_diff(x, y).sum()
        else:
            loss = ciede2000_diff(x, y).mean()
        return loss


class OklabLoss(nn.Module):
    def __init__(self, weighted: bool = False, with_blur: bool = False):
        super(OklabLoss, self).__init__()
        self.weighted = weighted
        self.with_blur = with_blur
        if with_blur:
            self._gaussian = common.GaussionSmoothLayer(channel=3, kernel_size=45, sigma=18)
            for param in self._gaussian.parameters():
                param.requires_grad_(False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        '''
        @param x: the reference image (B, 3, H, W), range [-1, 1]
        @param y: the target image (B, 3, H, W), range [-1, 1]

        The order of x and y matters for our weighted version
        '''
        x = (x + 1) / 2                 # [-1, 1] -> [0, 1]
        y = (y + 1) / 2
        if self.with_blur:
            x = self._gaussian(x)
            y = self._gaussian(y)
        x.clamp_(0, 1)
        y.clamp_(0, 1)
        x_linear, y_linear = rgb_to_linear(x), rgb_to_linear(y)
        x_oklab = linear_rgb_to_oklab(x_linear)
        y_oklab = linear_rgb_to_oklab(y_linear)
        x_L = x_oklab[..., 0:1, :, :]
        y_L = y_oklab[..., 0:1, :, :]
        L = (x_L + y_L) / 2
        x_ab = x_oklab[..., 1:3, :, :]
        y_ab = y_oklab[..., 1:3, :, :]
        se = (x_ab - y_ab).abs().sum(dim=1, keepdim=True)
        mse = se * L
        if not self.weighted:
            loss = mse.mean()
        else:
            mean_color = x.mean(dim=[-1, -2], keepdim=True) # B, 3, 1, 1
            dist_to_mean = ((x - mean_color) ** 2).sum(dim=1, keepdim=True).sqrt() # B, 1, H, W
            weights = dist_to_mean / (dist_to_mean.sum(dim=[-1, -2], keepdim=True) + 1e-8)
            loss = (mse * weights).sum(dim=[-1, -2]).mean()
        return loss


class OutOfRangePenalty(nn.Module):
    def __init__(self, min_val=-1.0, max_val=1.0):
        super(OutOfRangePenalty, self).__init__()
        self.min_val = min_val
        self.max_val = max_val

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        '''Penalty for out-of-range values

        @param x: the reference image (B, 3, H, W).  Its values are not used.
        @param y: the target image (B, 3, H, W).
        '''
        penalty_y = F.relu(y - self.max_val) + F.relu(self.min_val - y)
        return penalty_y.mean()



def test_color_losses():
    # Test get_color_losses function
    color_loss_args = "1*lab,2*rgb,3*rgbn"
    color_loss, color_loss_w, color_loss_name = get_color_losses(color_loss_args, n_GPUs=1)
    assert len(color_loss) == 3
    assert len(color_loss_w) == 3
    assert len(color_loss_name) == 3

    # Test ColorLoss class
    color_loss_fn = color_loss[0]
    x = torch.randn(1, 3, 224, 224).cuda()
    y = torch.randn(1, 3, 224, 224).cuda()
    loss = color_loss_fn(x, y)
    assert loss is not None

if __name__ == "__main__":
    test_color_losses()
