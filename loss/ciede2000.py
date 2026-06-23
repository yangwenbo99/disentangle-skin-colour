"""ciede2000.py  CIEDE2000 color difference formula implementation adapted
https://github.com/ZhengyuZhao/PerC-Adversarial/blob/master/differential_color_functions.py.

After inspecting their code, it can be confieded the expected input image range is [0, 1].

Example usage:
    x_lab = rgb2lab_diff(x_rgb, device)
    y_lab = rgb2lab_diff(y_rgb, device)
    color_diff_map = ciede2000_diff(x_lab, y_lab, device)
"""

import math

import numpy as np
import torch

def rgb2xyz(rgb_image):
    mt = torch.tensor([[0.4124, 0.3576, 0.1805], 
                   [0.2126, 0.7152, 0.0722],
                   [0.0193, 0.1192, 0.9504]]).to(rgb_image.device)
    mask1=(rgb_image > 0.0405).float()
    mask1_no=1-mask1
    temp_img = mask1* (((rgb_image + 0.055 ) / 1.055 ) ** 2.4)
    temp_img = temp_img+mask1_no * (rgb_image / 12.92)    
    temp_img = 100 * temp_img

    res = torch.matmul(
            mt, 
            temp_img.permute(1, 0, 2,3).contiguous().view(3, -1)
            ).view(
                    3, rgb_image.size(0), rgb_image.size(2), rgb_image.size(3)
                    ).permute(1, 0, 2,3)
    return res

def xyz_lab(xyz_image):
    mask_value_0=(xyz_image==0).float().to(xyz_image.device)
    mask_value_0_no=1-mask_value_0
    xyz_image=xyz_image+0.0001*mask_value_0
    mask1= (xyz_image > 0.008856).float()     
    mask1_no= 1-mask1
    res = mask1 * (xyz_image) ** (1 /3)
    res = res+mask1_no * ((7.787 * xyz_image) + (16/ 116))
    res=res*mask_value_0_no
    return res    

def rgb2lab_diff(rgb_image, xyz_image=None):
    '''
    Function to convert a batch of image tensors from RGB space to CIELAB space.    
    parameters: xn, yn, zn are the CIE XYZ tristimulus values of the reference white point. 
    Here use the standard Illuminant D65 with normalization Y = 100.
    '''
    if xyz_image is None:
        xyz_image = rgb2xyz(rgb_image)
    
    xn = 95.0489
    yn = 100
    zn = 108.8840
    
    x = xyz_image[:,0, :, :]
    y = xyz_image[:,1, :, :]
    z = xyz_image[:,2, :, :]

    L = 116*xyz_lab(y/yn) - 16
    a = 500*(xyz_lab(x/xn) - xyz_lab(y/yn))
    b = 200*(xyz_lab(y/yn) - xyz_lab(z/zn))
    # res[:, 0, :, :] = L
    # res[:, 1, :, :] = a
    # res[:, 2, :, :] = b
    res = torch.stack([L, a, b], dim=1)
  
    return res


def degrees(n): return n * (180. / math.pi)
def radians(n): return n * (math.pi / 180.)

def hpf_diff(x, y):
    mask1=((x == 0) * (y == 0)).float()
    mask1_no = 1-mask1

    tmphp = degrees(torch.atan2(x*mask1_no, y*mask1_no))
    tmphp1 = tmphp * (tmphp >= 0).float()
    tmphp2 = (360+tmphp)* (tmphp < 0).float()

    return tmphp1+tmphp2

def dhpf_diff(c1, c2, h1p, h2p):

    mask1  = ((c1 * c2) == 0).float()
    mask1_no  = 1-mask1
    res1=(h2p - h1p)*mask1_no*(torch.abs(h2p - h1p) <= 180).float()
    res2 = ((h2p - h1p)- 360) * ((h2p - h1p) > 180).float()*mask1_no
    res3 = ((h2p - h1p)+360) * ((h2p - h1p) < -180).float()*mask1_no

    return res1+res2+res3

def ahpf_diff(c1, c2, h1p, h2p):

    mask1=((c1 * c2) == 0).float()
    mask1_no=1-mask1
    mask2=(torch.abs(h2p - h1p) <= 180).float()
    mask2_no=1-mask2
    mask3=(torch.abs(h2p + h1p) < 360).float()
    mask3_no=1-mask3

    res1 = (h1p + h2p) *mask1_no * mask2
    res2 = (h1p + h2p + 360.) * mask1_no * mask2_no * mask3 
    res3 = (h1p + h2p - 360.) * mask1_no * mask2_no * mask3_no
    res = (res1+res2+res3)+(res1+res2+res3)*mask1
    return res*0.5

def ciede2000_diff(lab1, lab2):
    '''
    CIEDE2000 metric to claculate the color distance map for a batch of image tensors defined in CIELAB space
    
    '''
    
    L1 = lab1[:,0,:,:]
    A1 = lab1[:,1,:,:]
    B1 = lab1[:,2,:,:]
    L2 = lab2[:,0,:,:]
    A2 = lab2[:,1,:,:]
    B2 = lab2[:,2,:,:]   
    kL = 1
    kC = 1
    kH = 1
    
    mask_value_0_input1=((A1==0)*(B1==0)).float()
    mask_value_0_input2=((A2==0)*(B2==0)).float()
    mask_value_0_input1_no=1-mask_value_0_input1
    mask_value_0_input2_no=1-mask_value_0_input2
    B1=B1+0.0001*mask_value_0_input1
    B2=B2+0.0001*mask_value_0_input2 
    
    C1 = torch.sqrt((A1 ** 2.) + (B1 ** 2.))
    C2 = torch.sqrt((A2 ** 2.) + (B2 ** 2.))   
   
    aC1C2 = (C1 + C2) / 2.
    G = 0.5 * (1. - torch.sqrt((aC1C2 ** 7.) / ((aC1C2 ** 7.) + (25 ** 7.))))
    a1P = (1. + G) * A1
    a2P = (1. + G) * A2
    c1P = torch.sqrt((a1P ** 2.) + (B1 ** 2.))
    c2P = torch.sqrt((a2P ** 2.) + (B2 ** 2.))


    h1P = hpf_diff(B1, a1P)
    h2P = hpf_diff(B2, a2P)
    h1P=h1P*mask_value_0_input1_no
    h2P=h2P*mask_value_0_input2_no 
    
    dLP = L2 - L1
    dCP = c2P - c1P
    dhP = dhpf_diff(C1, C2, h1P, h2P)
    dHP = 2. * torch.sqrt(c1P * c2P) * torch.sin(radians(dhP) / 2.)
    mask_0_no=1-torch.max(mask_value_0_input1,mask_value_0_input2)
    dHP=dHP*mask_0_no

    aL = (L1 + L2) / 2.
    aCP = (c1P + c2P) / 2.
    aHP = ahpf_diff(C1, C2, h1P, h2P)
    T = 1. - 0.17 * torch.cos(radians(aHP - 39)) + 0.24 * torch.cos(radians(2. * aHP)) + 0.32 * torch.cos(radians(3. * aHP + 6.)) - 0.2 * torch.cos(radians(4. * aHP - 63.))
    dRO = 30. * torch.exp(-1. * (((aHP - 275.) / 25.) ** 2.))
    rC = torch.sqrt((aCP ** 7.) / ((aCP ** 7.) + (25. ** 7.)))    
    sL = 1. + ((0.015 * ((aL - 50.) ** 2.)) / torch.sqrt(20. + ((aL - 50.) ** 2.)))
    
    sC = 1. + 0.045 * aCP
    sH = 1. + 0.015 * aCP * T
    rT = -2. * rC * torch.sin(radians(2. * dRO))

#     res_square=((dLP / (sL * kL)) ** 2.) + ((dCP / (sC * kC)) ** 2.) + ((dHP / (sH * kH)) ** 2.) + rT * (dCP / (sC * kC)) * (dHP / (sH * kH))

    res_square=((dLP / (sL * kL)) ** 2.) + ((dCP / (sC * kC)) ** 2.)*mask_0_no + ((dHP / (sH * kH)) ** 2.)*mask_0_no + rT * (dCP / (sC * kC)) * (dHP / (sH * kH))*mask_0_no
    mask_0=(res_square<=0).float()
    mask_0_no=1-mask_0
    res_square=res_square+0.0001*mask_0    
    res=torch.sqrt(res_square)
    res=res*mask_0_no

    return res

def weighted_ciede2000_diff(rgb1, rgb2):
    '''
    CIEDE2000 metric to claculate the color distance map for a batch of image tensors defined in RGB space.

    @param rgb1: The input reference image.  Tensor of shape (B, 3, H, W)
    @param rgb2: The input test image.  Tensor of shape (B, 3, H, W)

    @return: weighted CIEDE2000 color difference map. Tensor of shape (B, H, W)
             The SUM of this map is supposed to be used as the loss function value.
    '''
    xyz1 = rgb2xyz(rgb1)
    xyz2 = rgb2xyz(rgb2)
    lab1 = rgb2lab_diff(None, xyz1)
    lab2 = rgb2lab_diff(None, xyz2)
    ciede_map = ciede2000_diff(lab1, lab2)

    mean_color = rgb1.mean(dim=[2,3], keepdim=True)
    dist_to_mean = torch.sqrt(((rgb1 - mean_color) ** 2).sum(dim=1))
    weight_map = dist_to_mean / (dist_to_mean.sum(dim=[-1,-2], keepdim=True) + 1e-8)
    weighted_ciede = ciede_map * weight_map
    return weighted_ciede


if __name__ == '__main__':
    # Test code:
    # Run the metric on sample images
    from pathlib import Path
    import matplotlib.pyplot as plt
    from PIL import Image
    from torchvision.io import decode_image
    from torchvision.transforms.v2 import ToTensor

    COL_COUNT = 4
    transform = ToTensor()

    input_dir = Path('test_in/examples_colour/')

    paths = list(sorted(input_dir.iterdir()))
    img_pair_count = len(paths) // 2

    ref_ims = []
    test_ims = []
    for i in range(img_pair_count):
        print('Loading image pair:', paths[2*i], paths[2*i+1])
        # ref_im = decode_image(paths[2*i]) / 255.0
        # test_im = decode_image(paths[2*i+1]) / 255.0
        ref_im = transform(Image.open(paths[2*i]).convert('RGB')).to(torch.float32)
        test_im = transform(Image.open(paths[2*i+1]).convert('RGB')).to(torch.float32)
        print(ref_im.max(), ref_im.min(), test_im.max(), test_im.min())
        ref_ims.append(ref_im)
        test_ims.append(test_im)

    ref_ims_lab = [rgb2lab_diff(im.unsqueeze(0)) for im in ref_ims]
    test_ims_lab = [rgb2lab_diff(im.unsqueeze(0)) for im in test_ims]
    row_count = math.ceil(img_pair_count / COL_COUNT) * 4

    # color_diff_maps = [ciede2000_diff(ref_ims_lab[i], test_ims_lab[i]).squeeze(0).cpu() for i in range(img_pair_count)]
    # print(f'Shape of color diff map: {color_diff_maps[0].shape}')
    # color_diff_map_np = [cdm.numpy() for cdm in color_diff_maps]
    #
    # # max_color_diff = max([cdm.max() for cdm in color_diff_map_np])
    #
    #
    # # Visualize the results
    # plt.figure(figsize=(4 * COL_COUNT, 4 * row_count))
    # for i in range(img_pair_count):
    #     plt.subplot(row_count, COL_COUNT, i * 4 + 1)
    #     plt.imshow(ref_ims[i].permute(1, 2, 0).cpu().numpy())
    #     plt.title('Reference Image')
    #     plt.axis('off')
    #
    #     plt.subplot(row_count, COL_COUNT, i * 4 + 2)
    #     plt.imshow(test_ims[i].permute(1, 2, 0).cpu().numpy())
    #     plt.title(f'Test Image, Delta E: {color_diff_map_np[i].mean():.2f}')
    #     plt.axis('off')
    #
    #     plt.subplot(row_count, COL_COUNT, i * 4 + 3)
    #     plt.imshow(color_diff_map_np[i], cmap='jet')
    #     # Show the scale bar
    #     plt.colorbar(fraction=0.046, pad=0.04)
    #
    #     # plt.clim(0, max_color_diff)
    #     plt.title('Color Difference Map')
    #     plt.axis('off')
    #
    #     plt.subplot(row_count, COL_COUNT, i * 4 + 4)
    #     plt.hist(color_diff_map_np[i].flatten(), bins=50, color='blue', alpha=0.7)
    #     plt.title('Color Difference Histogram')
    #     plt.xlabel('Color Difference')
    #     plt.ylabel('Frequency')
    # plt.tight_layout()
    # plt.savefig('test_out/ciede2000_test_results.png')


    # Test weighted CIEDE2000
    weighted_color_diff_maps = [weighted_ciede2000_diff(ref_ims[i].unsqueeze(0), test_ims[i].unsqueeze(0)).squeeze(0).cpu() for i in range(img_pair_count)]
    weighted_color_diff_map_np = [cdm.numpy() for cdm in weighted_color_diff_maps]
    plt.figure(figsize=(4 * COL_COUNT, 4 * row_count))
    for i in range(img_pair_count):
        plt.subplot(row_count, COL_COUNT, i * 4 + 1)
        plt.imshow(ref_ims[i].permute(1, 2, 0).cpu().numpy())
        plt.title('Reference Image')
        plt.axis('off')

        plt.subplot(row_count, COL_COUNT, i * 4 + 2)
        plt.imshow(test_ims[i].permute(1, 2, 0).cpu().numpy())
        plt.title(f'Test Image, Weighted Delta E: {weighted_color_diff_map_np[i].sum():.2f}')
        plt.axis('off')

        plt.subplot(row_count, COL_COUNT, i * 4 + 3)
        plt.imshow(weighted_color_diff_map_np[i], cmap='jet')
        # Show the scale bar
        plt.colorbar(fraction=0.046, pad=0.04)

        # plt.clim(0, max_color_diff)
        plt.title('Weighted Color Difference Map')
        plt.axis('off')

        plt.subplot(row_count, COL_COUNT, i * 4 + 4)
        plt.hist(weighted_color_diff_map_np[i].flatten(), bins=50, color='blue', alpha=0.7)
        plt.title('Weighted Color Difference Histogram')
        plt.xlabel('Color Difference')
        plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig('test_out/weighted_ciede2000_test_results.png')




