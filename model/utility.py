import os
from typing import Union
from importlib import import_module

import torch
import torch.nn as nn

def get_model(args, set_parallel=True) -> nn.Module:
    '''Get a model from the directory.

    @param args: the command arguments
    @param set_parallel: if set, the model will automatically be set to 
                         DataParrallel if more than 1 GPU used. 
    '''

    device = device('cpu' if args.cpu else 'cuda')
    module = import_module('model.' + args.model)
    model: nn.Module = module.make_model(args).to(device)
    if set_parallel and not args.cpu and args.n_GPUs > 1:
        model = nn.DataParallel(model, range(args.n_GPUs))

def get_barebone(model: Union[nn.Module, nn.DataParallel]
                 ) -> nn.Module:
    '''Get the underlying model for modification, saving and loading
    '''
    if type(model) == nn.DataParallel:
        return model.module
    else:
        return model


def get_padding_layer(pad_type: str, padding: int) -> nn.Module:
    '''Get the padding layer.

    @param pad_type: 'zero' or 'reflect'
    @param padding: the padding size
    @return: the padding layer
    '''
    if pad_type == 'zero':
        return nn.ZeroPad2d(padding)
    elif pad_type == 'reflect':
        return nn.ReflectionPad2d(padding)
    else:
        raise ValueError(f'Unsupported padding type {pad_type}.')

def get_normalization_layer(norm_type: str, num_features: int) -> nn.Module:
    '''Get the normalization layer.

    @param norm_type: 'batch', 'inst', 'ln', or 'none'
    @param num_features: the number of feature channels
    @return: the normalization layer
    '''
    if norm_type == 'batch':
        return nn.BatchNorm2d(num_features)
    elif norm_type == 'inst':
        return nn.InstanceNorm2d(num_features, track_running_stats=False)
    elif norm_type == 'ln':
        return nn.LayerNorm(num_features)
    elif norm_type == 'none':
        return None
    else:
        raise ValueError(f'Unsupported normalization type {norm_type}.')

def get_activation_layer(activation: str) -> nn.Module:
    '''Get the activation layer.

    @param activation: 'relu', 'lrelu', 'prelu', 'selu', 'tanh', or 'none'
    @return: the activation layer
    '''
    if activation == 'relu':
        return nn.ReLU(inplace=True)
    elif activation == 'lrelu':
        return nn.LeakyReLU(0.2, inplace=True)
    elif activation == 'gelu':
        return nn.GELU()
    elif activation == 'prelu':
        return nn.PReLU()
    elif activation == 'selu':
        return nn.SELU(inplace=True)
    elif activation == 'tanh':
        return nn.Tanh()
    elif activation == 'none':
        return None
    else:
        raise ValueError(f'Unsupported activation type {activation}.')
