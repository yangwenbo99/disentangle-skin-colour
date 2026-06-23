from importlib import import_module
from typing import List
import math

import torch
import torch.nn.functional as F
from torch import nn
from typing import Dict, Optional, Union

import model.common as common
from moco.builder import MoCo
from model.mirnet_v2 import MIRNet_v2
from model.vunet_conv import VUNet
import model.utility as utility


class Conv2dBlock(nn.Module):
    def __init__(
            self, 
            input_dim, 
            middle_dim,
            output_dim, kernel_size, stride=1,
            norm='none', activation='relu', pad_type='zero',
            residual='none'
            ):
        '''
        @param input_dim: input channel dimension
        @param output_dim: output channel dimension
        @param kernel_size: convolution kernel size
        @param stride: convolution stride
        @param norm: normalization type ['batch', 'inst', 'ln', 'none']
        @param activation: activation type ['relu', 'lrelu', 'prelu', 'selu', 'tanh', 'none']
        @param pad_type: padding type ['zero', 'reflect']
        @param residual: residual connection type ['none', 'identity', 'conv']

        Padding is calculated such that the output size is (h, w) // stride
        '''
        super(Conv2dBlock, self).__init__()
        self.use_bias = True
        # initialize padding
        padding_left = (kernel_size - stride) // 2
        padding_right = (kernel_size - stride) - padding_left
        self.pad = utility.get_padding_layer(pad_type, (padding_left, padding_right, padding_left, padding_right))

        self.norm1 = utility.get_normalization_layer(norm, middle_dim)
        self.norm2 = utility.get_normalization_layer(norm, output_dim)
        self.norm3 = utility.get_normalization_layer(norm, output_dim)

        # initialize activation
        self.activation = utility.get_activation_layer(activation)

        # initialize convolution
        self.pixel_wise1 = nn.Conv2d(
                input_dim, middle_dim, 1, 1, bias=False)
        self.conv = nn.Conv2d(
                middle_dim, output_dim, kernel_size, stride, bias=self.use_bias)
        self.pixel_wise2 = nn.Conv2d(
                middle_dim, output_dim, 1, 1, bias=False)

        self.residual = residual
        if self.residual == 'identity':
            if input_dim != output_dim or stride != 1:
                raise ValueError('Residual connection with identity mapping is not supported when stride != 1 or input_dim != output_dim.')
        elif self.residual == 'conv':
            self.res_conv = nn.Conv2d(
                    input_dim, output_dim, 1, stride, bias=False)

    def forward(self, x):
        xp = self.pad(x)
        xm = self.activation(self.norm1(self.pixel_wise1(xp)))
        xm = self.activation(self.norm2(self.conv(xm)))
        xm = self.norm3(self.pixel_wise2(xm))
        if self.residual == 'identity':
            res = xp + xm
        elif self.residual == 'conv':
            res = self.res_conv(xp) + xm
        else:
            res = xm
        return res


class LinearBlock(nn.Module):
    def __init__(
            self, input_dim: int, middle_dim: int, output_dim: int,
            norm='none', activation='lrelu', residual='none'):
        '''
        See the documentation of Conv2dBlock.
        @param residual: may be 'none', 'identity', or 'linear'
        '''
        super(LinearBlock, self).__init__()
        self.use_bias = True

        layers = [ nn.Linear(input_dim, middle_dim, bias=self.use_bias) ]
        if norm != 'none':
            layers.append(utility.get_normalization_layer(norm, middle_dim))
        if activation is not None:
            layers.append(utility.get_activation_layer(activation))
        layers.append( nn.Linear(middle_dim, output_dim, bias=self.use_bias) )
        if norm != 'none':
            layers.append(utility.get_normalization_layer(norm, output_dim))
        self.main = nn.Sequential(*layers)
        self.residual = residual
        if self.residual == 'identity':
            if input_dim != output_dim:
                raise ValueError('Residual connection with identity mapping is not supported when input_dim != output_dim.')
        elif self.residual == 'conv':
            self.res_linear = nn.Linear(input_dim, output_dim, bias=False)

    def forward(self, x):
        xm = self.main(x)
        if self.residual == 'identity':
            res = x + xm
        elif self.residual == 'linear':
            res = self.res_linear(x) + xm
        else:
            res = xm
        return res



def get_positional_encoding(img_size: int):
    '''Inspired by the positional encoding in NeRF.
    '''
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hidx = torch.arange(0, img_size, dtype=torch.float32, device=device).reshape(1, img_size, 1)
    widx = torch.arange(0, img_size, dtype=torch.float32, device=device).reshape(1, 1, img_size)
    maps = []
    for i in range(round(math.log2(img_size))):
        maps.append(torch.sin(torch.pi * hidx / (2 ** (i + 1))).expand(1, img_size, img_size))
        maps.append(torch.cos(torch.pi * hidx / (2 ** (i + 1))).expand(1, img_size, img_size))
        maps.append(torch.sin(torch.pi * widx / (2 ** (i + 1))).expand(1, img_size, img_size))
        maps.append(torch.cos(torch.pi * widx / (2 ** (i + 1))).expand(1, img_size, img_size))
    pe = torch.cat(maps, dim=0)   # [C, H, W], where C = 4 * log2(img_size)
    return pe


class GHELRIEncoder(nn.Module):
    def __init__(
            self, 
            image_size=32,
            in_dim=1,
            dim=256, 
            dim_c=256, 
            dim_g=8,
            dim_k=32,
            s=2,
            out_scale_down=2,
            **kwargs):
        '''
        @param image_size: the input image's height/width.  The input image must be square.
        @param dim: feature dimension in the intermediate layers
        @param dim_c: see the definition of c in the technical documentation
        @param dim_k: see the definition of k_C in the technical documentation
        @param dim_g: see the definition of g in the technical documentation
        @param s: long-range branch's stride.  The input image's dimensions must be divisible by s.
        @param out_scale_down: the downsampling factor for the output feature map.  out_scale_down should be a multiple of s or divisible by s.
        '''
        super(GHELRIEncoder, self).__init__()

        # distortion encoder
        LPE_p = [
            Conv2dBlock(
                input_dim=in_dim, middle_dim=dim // 4, output_dim=dim // 4, kernel_size=2*s + 1, stride=s,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            Conv2dBlock(
                input_dim=dim // 4, middle_dim=dim // 4, output_dim=dim // 4, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='identity'),
            Conv2dBlock(
                input_dim=dim // 4, middle_dim=dim // 2, output_dim=dim // 2, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            Conv2dBlock(
                input_dim=dim // 2, middle_dim=dim, output_dim=dim, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
        ]
        if out_scale_down > s:
            # Further downsampling needed
            LPE_p += [
                    Conv2dBlock(
                        input_dim=dim, middle_dim=dim, output_dim=dim, kernel_size=2 * (out_scale_down // s) - 1, stride=(out_scale_down // s),
                        norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            ]
        elif out_scale_down < s:
            # Upsampling needed
            LPE_p += [
                    nn.Upsample(scale_factor=s // out_scale_down, mode='bilinear', align_corners=False),
            ]

        LPE_l = [
            Conv2dBlock(
                input_dim=3, middle_dim=dim // 4, output_dim=dim // 4, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            Conv2dBlock(
                input_dim=dim // 4, middle_dim=dim // 4, output_dim=dim // 4, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='identity'),
            Conv2dBlock(
                input_dim=dim // 4, middle_dim=dim // 2, output_dim=dim // 2, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            Conv2dBlock(
                input_dim=dim // 2, middle_dim=dim // 2, output_dim=dim // 2, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='identity'),
            Conv2dBlock(
                input_dim=dim // 2, middle_dim=dim, output_dim=dim, kernel_size=3, stride=1,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            Conv2dBlock(
                input_dim=dim, middle_dim=dim, output_dim=dim, kernel_size=2 * out_scale_down - 1, stride=out_scale_down,
                norm='batch', activation='lrelu', pad_type='zero', residual='conv'),
            # Might benefit from one more conv + normalization
        ]

        self.LPE_p = nn.Sequential(*LPE_p)
        self.LPE_l = nn.Sequential(*LPE_l)

        self.positional_encoding = nn.Parameter(get_positional_encoding(image_size // out_scale_down), requires_grad=False)
        pos_emb_dim = self.positional_encoding.size(0)

        # See the technical documentation for the definitions of c, k_C, and g
        # and the definition of the following layers
        self.dim_c = dim_c
        self.dim_g = dim_g
        self.dim_k = dim_k
        if dim_c % dim_g != 0:
            raise ValueError('c must be divisible by g.')
        self.layer_q = Conv2dBlock(
                input_dim=2 * dim + pos_emb_dim,
                middle_dim=dim,
                output_dim=dim_c,
                kernel_size=3,
                stride=1,
                norm='batch',
                activation='lrelu',
                pad_type='zero',
                residual='none')
        self.layer_k = Conv2dBlock(
                input_dim=2 * dim + pos_emb_dim,
                middle_dim=dim,
                output_dim=dim_k * dim_g,
                kernel_size=3,
                stride=1,
                norm='batch',
                activation='lrelu',
                pad_type='zero',
                residual='none')


        self.last_mlp = nn.Sequential(
                LinearBlock(
                    input_dim=self.dim_c // self.dim_g * self.dim_k,
                    middle_dim=2 * (self.dim_c // self.dim_g * self.dim_k),
                    output_dim=self.dim_c // self.dim_g * self.dim_k,
                    norm='batch',
                    activation='lrelu',
                    residual='none'),
                nn.LeakyReLU(),
                nn.Linear(self.dim_c // self.dim_g * self.dim_k, 
                          self.dim_c // self.dim_g * self.dim_k)
                )

    def forward(self, x):
        x_p = self.LPE_p(x)
        x_l = self.LPE_l(x)
        # Both have shape [B, dim, H', W'], where H' = H / out_scale_down
        x = torch.cat((x_p, x_l, self.positional_encoding.expand(x_p.size(0), -1, -1, -1)), dim=1)
        b, _, h, w = x.shape
        q = self.layer_q(x)    # [B, dim_c, H', W']
        k = self.layer_k(x)    # [B, dim_k * dim_g, H', W']
        q = q.reshape(b, self.dim_c // self.dim_g, self.dim_g, h * w)
        k = k.reshape(b, self.dim_k, self.dim_g, h * w)
        e = torch.einsum('bsgh,bkgh->bks', q, k)  # [B, dim_c // dim_g, dim_k]
        e = e.reshape(b, self.dim_c // self.dim_g * self.dim_k)
        e = self.last_mlp(e)  # [B, dim_c // dim_g * dim_k]

        return e


class CodebookExpander(nn.Module):
    def __init__(
            self,
            image_size=32,
            dim_c=256,
            dim_g=8,
            dim_k=32,
            use_pos_init=True,
            out_scale_down=2,
            **kwargs
            ):
        '''
        @param image_size: the output image's height/width.  The output image must be square.
        @param out_scale_down: the downsampling factor for the GHELRIEncoder that generated the input to this decoder.
        '''
        super(CodebookExpander, self).__init__()

        dim_a = dim_c // dim_g
        input_h = image_size // out_scale_down

        self.dim_c = dim_c
        self.dim_g = dim_g
        self.dim_k = dim_k
        self.dim_a = dim_a

        map_init = torch.zeros((dim_k, dim_a, dim_g, input_h, input_h), device='cuda')
        nn.init.kaiming_uniform_(map_init.view(dim_k, -1).T, mode='fan_in')
        assert not torch.all(map_init == 0)
        if use_pos_init:
            if dim_k < 4:
                raise ValueError('dim_k must be at least 4 to use positional encoding initialization.')
            pos_emb = get_positional_encoding(input_h)  # [N * 4, H, W]
            pos_emb = pos_emb.reshape(-1, 4, input_h, input_h)
            # We need to make sure different group operates on different dim
            if dim_a < pos_emb.size(0):
                # In this case, low-frequency pos_embs are more important
                pos_emb = pos_emb[1:dim_a + 1, :, :, :] 
            N = pos_emb.size(0)
            pos_emb = pos_emb.transpose(0, 1)  # [4, N, H, W]
            map_init[:4, :N, 0, :, :] = pos_emb
        self.map = nn.Parameter(map_init, requires_grad=True)

    def forward(self, e):
        '''
        @param e: [B, dim_c // dim_g * dim_k]
        @return: [B, dim_c, H', W'], where H' = W' = image_size // out_scale_down
        '''
        b = e.size(0)
        e = e.reshape(b, self.dim_c // self.dim_g, self.dim_k)  # [B, dim_c // dim_g, dim_k]
        res = torch.einsum('bak,kaghw->baghw', e, self.map)  # [B, dim_c // dim_g, dim_g, H', W']
        res = res.reshape(b, self.dim_c, self.map.size(3), self.map.size(4))
        return res


class CNNExpander(nn.Module):
    def __init__(
            self,
            image_size=32,
            dim_c=256,
            dim_g=8,
            dim_k=32,
            use_pos_init=True,
            out_scale_down=2,
            **kwargs
            ):
        '''
        @param image_size: the output image's height/width.  The output image must be square.
        @param out_scale_down: the downsampling factor for the GHELRIEncoder that generated the input to this decoder.
        '''
        super(CNNExpander, self).__init__()
        dim_a = dim_c // dim_g
        input_h = image_size // out_scale_down

        self.dim_c = dim_c
        self.dim_g = dim_g
        self.dim_k = dim_k
        self.dim_a = dim_a

        pos_emb = get_positional_encoding(input_h)  # [N * 4, H, W]
        self.pos_emb = nn.Parameter(pos_emb, requires_grad=False)
        self.input_dim = (dim_c * dim_k) // dim_g + pos_emb.size(0)
        self.output_dim = dim_c
        self.cnn = nn.Sequential(
            Conv2dBlock(
                input_dim=self.input_dim,
                middle_dim=dim_c,
                output_dim=dim_c,
                kernel_size=3,
                stride=1,
                norm='batch',
                activation='lrelu',
                pad_type='zero',
                residual='none'),
            Conv2dBlock(
                input_dim=dim_c,
                middle_dim=dim_c,
                output_dim=self.output_dim,
                kernel_size=3,
                stride=1,
                norm='batch',
                activation='lrelu',
                pad_type='zero',
                residual='none'),
        )

    def forward(self, e):
        '''
        @param e: [B, dim_c // dim_g * dim_k]
        @return: [B, dim_c, H', W'], where H' = W' = image_size // out_scale_down
        '''
        b = e.size(0)
        e = e.reshape(b, self.dim_c // self.dim_g * self.dim_k, 1, 1)
        e = e.expand(-1, -1, self.pos_emb.size(1), self.pos_emb.size(2))
        x = torch.cat((e, self.pos_emb.expand(b, -1, -1, -1)), dim=1)
        res = self.cnn(x)
        return res


class GHELRIDecoder(nn.Module):
    '''

    The network first "expand" e_i^"cprs" to e'_i (with the procedure 
    stated in Sec. 6.2 Disentangling a 2D (or 3D) image by compressing 
    it to a 1D vector in the technical documentation).  It also generates
    `noise_z` using the same procedure (with positional encoding).  Then, 
    it feed both e'_i and noise_z to VUNet (or VUNetLite) to generate the 
    output GHELRI.
    '''
    def __init__(
            self, 
            image_size=32,
            dim_c=256, 
            dim_g=8,
            dim_k=32,
            dim_gen=64, 
            dim_cond=64, 
            dim_gen_head=-1,
            dim_cond_head=-1,
            s=2,
            out_dim=1,
            out_scale_down=2,
            expander_type='codebook',
            generator_type='vunet',
            **kwargs):
        '''
        @param image_size: the output image's height/width.  The output image must be square.
        @param dim_gen: feature dimension in the generator (VUNet or VUNetLite)
        @param dim_cond: feature dimension of the condition input to the generator (VUNet or VUNetLite)
        @param dim_gen_head: the number of filters in the CNN head before the generator.  If -1, use dim_gen.
        @param dim_cond_head: the number of filters in the CNN head before the generator.  If -1, use dim_cond.
        @param out_scale_down: the downsampling factor for the GHELRIEncoder that generated the input to this decoder.
        '''
        super(GHELRIDecoder, self).__init__()
        self.head_mlp = nn.Sequential(
                LinearBlock(
                    input_dim=dim_c // dim_g * dim_k,
                    middle_dim=2 * (dim_c // dim_g * dim_k),
                    output_dim=dim_c // dim_g * dim_k,
                    norm='batch',
                    activation='lrelu',
                    residual='none'),
                nn.LeakyReLU(),
                nn.Linear(dim_c // dim_g * dim_k, 
                          dim_c // dim_g * dim_k)
                )

        if expander_type == 'codebook':
            self.expander = CodebookExpander(
                    image_size=image_size,
                    dim_c=dim_c,
                    dim_g=dim_g,
                    dim_k=dim_k,
                    use_pos_init=True,
                    out_scale_down=out_scale_down)
        elif expander_type == 'cnn':
            self.expander = CNNExpander(
                    image_size=image_size,
                    dim_c=dim_c,
                    dim_g=dim_g,
                    dim_k=dim_k,
                    use_pos_init=True,
                    out_scale_down=out_scale_down)
        else:
            raise ValueError(f'Unsupported expander_type: {expander_type}')

        # Calculate the padding needed for the transposed conv layer
        # The result will be output_scale_down times of the input size
        upscale_padding = (out_scale_down - 1) // 2
        upscale_out_padding = 2 * upscale_padding - (out_scale_down - 1)

        self.conv_head = nn.Sequential(
                Conv2dBlock(
                        input_dim=dim_c,
                        middle_dim=dim_c,
                        output_dim=dim_c,
                        kernel_size=3,
                        stride=1,
                        norm='batch',
                        activation='lrelu',
                        pad_type='zero',
                        residual='none'),
                )

        if dim_gen_head <= 0:
            dim_gen_head = dim_gen
        if dim_cond_head <= 0:
            dim_cond_head = dim_cond
        
        self.up_convs_x = nn.Sequential(
                nn.ConvTranspose2d(
                    dim_c, dim_gen_head, 
                    kernel_size=(2 * out_scale_down - 1),
                    stride=out_scale_down,
                    padding=upscale_padding,
                    output_padding=upscale_out_padding,
                    ),
                nn.BatchNorm2d(dim_gen),
                nn.LeakyReLU(),
                Conv2dBlock(
                    input_dim=dim_gen_head,
                    middle_dim=dim_gen_head,
                    output_dim=dim_gen,
                    kernel_size=3,
                    stride=1,
                    norm='batch',
                    activation='lrelu',
                    pad_type='zero',
                    residual='none'),
                )
        self.up_convs_z = nn.Sequential(
                nn.ConvTranspose2d(
                    dim_c, dim_cond_head, 
                    kernel_size=(2 * out_scale_down - 1),
                    stride=out_scale_down,
                    padding=upscale_padding,
                    output_padding=upscale_out_padding,
                    ),
                nn.BatchNorm2d(dim_gen),
                nn.LeakyReLU(),
                Conv2dBlock(
                    input_dim=dim_cond_head,
                    middle_dim=dim_cond_head,
                    output_dim=dim_gen,
                    kernel_size=3,
                    stride=1,
                    norm='batch',
                    activation='lrelu',
                    pad_type='zero',
                    residual='none'),
                )


        if generator_type == 'vunet':
            self.generator = VUNet(
                    filters=dim_gen,
                    proj_dim=dim_cond,
                    in_dim=dim_c,
                    out_dim=out_dim,
                    **kwargs
                    )
        elif generator_type == 'vunetlite':
            assert 0, 'VUNetLite is not implemented yet.'


    def forward(self, e):
        # Steps:
        #     1. head MLP
        #     2. expanders
        #     3. Up convs
        #     4. generator (VUNet or VUNetLite)
        e = self.head_mlp(e)
        e_exp = self.expander(e)
        e_exp = self.conv_head(e_exp)
        x_in = self.up_convs_x(e_exp)
        z_in = self.up_convs_z(e_exp)
        out = self.generator(x_in, z_in)
        return out
