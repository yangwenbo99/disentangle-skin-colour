import io
import os
from typing import Dict, Union, Tuple, Any
import random

import lmdb
import pandas as pd
import torch
import PIL
from PIL import Image, ImageFile
from torch import nn
from torchvision.transforms import v2  # LOL, this line is needed to use v2...
                                       # even though the identifier v2 is not used directly
from torchvision import transforms as transforms
from torchvision.transforms.v2 import Transform
import torchvision.transforms.functional as F
import torchvision.transforms.v2.functional as Fv2

def random_spline_transform(
        input_: torch.Tensor,
        n_sections: int = 8
        ) -> torch.Tensor:
    '''Construct a random spline transform and apply it to the input tensor.
    The input is assumed to be in the range [0, 1] and the output is likely
    also in [0, 1].
    '''
    from torchcubicspline import(natural_cubic_spline_coeffs, 
                                 NaturalCubicSpline)
    t = torch.linspace(0, 1, steps=n_sections + 1).to(input_.device)
    y = torch.rand(n_sections + 1).sort().values.to(input_.device)
    y = (y - y[0] + 0.5e-6) / (y[-1] - y[0] + 1e-6)  # Normalize to [0, 1]
    y = y.unsqueeze(-1)
    coeffs = natural_cubic_spline_coeffs(t, y)
    spline = NaturalCubicSpline(coeffs)
    output = spline.evaluate(input_)
    output = output.squeeze(-1)
    return output


class RandomSplineMap(Transform):
    '''Perform a nonlinear mapping on the input image's values.  
    The mapping is generated each time the transform is called.
    The nonlinear mapping is overall increasing.
    '''
    def __init__(self, n_sections: int = 8):
        super().__init__()
        self.n_sections = n_sections

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        return random_spline_transform(inpt, self.n_sections)


class RandomGrayscale(Transform):
    '''Convert an image to grayscale using random parameters.
    The parameters are generated each time the transform is called.
    '''
    def __init__(self, num_output_channels=3):
        super().__init__()
        self.num_output_channels = num_output_channels

    def transform(self, inpt: Any, params: dict[str, Any]=None) -> Any:
        '''
        Convert a batch of images to grayscale using random parameters.
        @param inpt: A batch of images with shape (..., C, H, W).
        @param params: A tensor of shape (12,) containing the coefficients.
                       Usually it is set to None, in which case random parameters
                       are generated.
        '''
        assert isinstance(inpt, torch.Tensor), "Input must be a torch.Tensor"
        assert inpt.dim() >= 3 and inpt.size(-3) == 3, "Input images must have shape (..., 3, H, W)"
        # params has different meanings in our sketch code and 
        # in the torchvision.transforms v2 framework.
        # We ignore the params parameter passed in. 
        params = self._generate_random_params()
        r, g, b = inpt.unbind(dim=-3)
        rc, gc, bc = 1 - r, 1 - g, 1 - b

        gray = (
            params[0] * r * r +
            params[1] * g * g +
            params[2] * b * b +
            params[3] * r * g +
            params[4] * r * b +
            params[5] * g * b +
            params[6] * (1 - rc * rc) +
            params[7] * (1 - gc * gc) +
            params[8] * (1 - bc * bc) +
            params[9] * (1 - rc * gc) +
            params[10] * (1 - rc * bc) +
            params[11] * (1 - gc * bc)
        )

        gray = gray.unsqueeze(-3)
        if self.num_output_channels > 1:
            gray = gray.repeat_interleave(self.num_output_channels, dim=-3)
        return gray

    EPS = 1e-6

    @classmethod
    def _generate_random_params(cls) -> torch.Tensor:
        """Generate random parameters for grayscale conversion.

        The returned list contains floats corresponding to the coefficients for
        the following terms:
        - 6: x_i * x_j's, including x_i^2 terms
        - 6: 1 - (1 - x_i)(1 - x_j)'s, including 1 - (1 - x_i)^2 terms

        These functions should cover enough variety of concavity.

        Constrains: Each term must be non-negative and the sum of all terms must equal 1.
        """
        while True:
            # This would make the likelihood of seeing concave and convex functions 
            # greater than seeing mostly linear functions
            params = torch.rand(6)

            # Allow params to overshoot and undershoot a bit
            params = params * 1.6 - 0.3

            params = torch.cat([params, (1 - params)])

            # Randomly shrink some parameters (in pairs) to make convex and concave more apparent
            i = random.randint(0, 6)
            perm = torch.randperm(6)[:i]
            select = torch.randint(size=(i,), low=0, high=2) * 6
            shrink_factors = torch.rand(i) * 0.1

            # Then randomly disable some pairs
            i = random.randint(0, 3)
            perm2 = torch.randperm(6)[:i]
            params[perm2] = 0.0
            params[perm2 + 6] = 0.0

            params[perm + select] *= shrink_factors
            sum_ = params.sum()
            if sum_ > 10 * cls.EPS:
                params /= sum_
                return params

class ScaleAtTest(Transform):
    '''During the training, we might use a patch size smaller than crop size
    to speed up training.  When this happends, we need to scale the input image
    to match the scale used in training at test time.
    '''
    def __init__(self, patch_size: int, crop_size: int, minimal_divider: int):
        '''
        @param patch_size: The patch size used in training.
        @param crop_size: the crop size used in training.
        @param minimal_divider: The output image is guaranteed to be divisible by this number.
        '''
        super().__init__()
        self.patch_size = patch_size
        self.crop_size = crop_size
        self.scale_factor = patch_size / crop_size
        self.minimal_divider = minimal_divider

    def transform(self, inpt: Any, params: dict[str, Any]=None) -> Any:
        # It should work on both PIL images and torch tensors
        # assert inpt.dim() >= 3, "Input images must have shape (..., C, H, W)"
        if self.patch_size == self.crop_size:
            return inpt
        if isinstance(inpt, PIL.Image.Image):
            size = (inpt.height, inpt.width)
        else:
            assert isinstance(inpt, torch.Tensor), "Input must be a torch.Tensor"
            assert inpt.dim() >= 3, "Input images must have shape (..., C, H, W)"
            size = inpt.shape[-2:]
        new_size = (int(size[0] * self.scale_factor), int(size[1] * self.scale_factor))
        resized = Fv2.resize(inpt, new_size, interpolation=transforms.InterpolationMode.BICUBIC)
        if self.minimal_divider > 1:
            cropping_h = new_size[0] % self.minimal_divider
            cropping_w = new_size[1] % self.minimal_divider
            if cropping_h != 0 or cropping_w != 0:
                resized = Fv2.crop(
                        resized,
                        top=cropping_h // 2,
                        left=cropping_w // 2,
                        height=new_size[0] - cropping_h,
                        width=new_size[1] - cropping_w)
            return resized


def parse_label(value: str, dtype: str = 'str'):
    '''Parse a string value into a specified data type.
    '''
    if dtype:
        if dtype == 'int':
            value = int(value)
        elif dtype == 'float':
            value = float(value)
        elif dtype == 'bool':
            value = value.lower() in ['true', '1']
        elif dtype == 'str':
            value = str(value)
        else:
            raise ValueError(f'Unknown dtype: {dtype}')
    return value


