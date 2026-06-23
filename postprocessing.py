'''postprocessing.py: Post-processing output images
'''

DISTANCE_TAU = 0.1

import torch

def apply_post_processing(
        input_img: torch.Tensor,
        reproduced_img: torch.Tensor,
        manipulated_img: torch.Tensor,
        weight='linear',
        output_weights=False
        ) -> torch.Tensor:
    '''Apply postprocessing to the manipulated image.  See the technical report for details.

    All input are assumed to be in the range [-1, 1] and have dimensions [B, C, H, W].

    @param weight: 'linear' or 'quadratic'
    @param output_weights: If True, the weight map will be concatenated to 
                           the output image.  The weight map's range
                           is always [0, 1].
    '''

    assert weight in ['linear', 'quadratic'], f'Unknown weight type: {weight}'

    input_img_01 = (input_img + 1) / 2.0
    reproduced_img_01 = (reproduced_img + 1) / 2.0

    distance = torch.norm(
            input_img_01 - reproduced_img_01,
            p=2,
            dim=1,
            keepdim=True)  # [B, 1, H, W]
    distance_rescaled = (distance - DISTANCE_TAU) / (1 - DISTANCE_TAU)
    distance_rescaled = torch.clamp(distance_rescaled, min=0.0, max=1.0)
    if weight == 'linear':
        weights = distance_rescaled  # [B, 1, H, W]
    else:
        weights = distance_rescaled ** 2  # [B, 1, H, W]
    output_img = input_img + (1 - weights) * (manipulated_img - reproduced_img)
    if output_weights:
        output_img = torch.cat([output_img, weights], dim=1)  # [B, C+1, H, W]
    return output_img
