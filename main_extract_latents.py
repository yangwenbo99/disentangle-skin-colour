#!/bin/env python3

import argparse
from pathlib import Path
from typing import Dict, Any, Union, List
import warnings
import traceback
import sys

import torch
from torch import nn

import model.combined_model
from yaml_option import load_config, merge_config, dump_config_str
import utility
from data import get_loader
from model.combined_model import CombinedModel
# import loss   # We should not use the "Loss" class in our code
from trainer import Trainer

from main import _get_loader_config, _test_and_add_key, showwarning


if __name__ == '__main__':
    warnings.showwarning = showwarning  # Make sure warning messages are printed with stack trace
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='User config file path')
    args = parser.parse_args()
    default_config_path = Path(__file__).parent / 'options/default.yaml'
    user_config_path = args.config if args.config else default_config_path
    config = load_config(default_config_path, user_config_path)
    torch.manual_seed(config['seed'])

    # The 'test_only' option is structured in the 'log' section in the 
    # config file, but the logger needs it. 
    config['log']['test_only'] = config['test']['test_only']
    logger = utility.Logger(config['log'])  # This is originally named as "checkpoint"

    if logger.ok:
        logger.write_file('config_content.yaml', dump_config_str(config))
        loaders = { }
        if config['test']['test_only']:
            # test mode
            loader_keys = [ ]  # TODO
            _test_and_add_key(loader_keys, config['data'], 'test')
        else:
            # training mode
            loader_keys = []
            _test_and_add_key(loader_keys, config['data'], 'train')
        for key in loader_keys:
            loader_config = _get_loader_config(key, config['data'])
            # loader_config['suppress_crop'] = True  # MODIFIED HERE TO SUPPRESS CROPPING
            loaders[key] = get_loader(
                    config=loader_config,
                    is_train=False)  # MODIFIED HERE TO SUPPRESS SHUFFLING
        model = CombinedModel(config).cuda()
        '''
        if config['hardware']['n_GPUs'] > 1:
            model = nn.DataParallel(model, range(config['hardware']['n_GPUs']))
        # The format of the following function call defines the API for trainer
        if not config['test']['test_only']:
            # training mode
            trainer.train()
        else:
            # test mode
            trainer.test()
            '''
        latent_directory = Path(logger.dir) / 'latents'
        trainer = Trainer(config, model, loaders, logger) 
        trainer.extract_latents(latent_directory, compress_global=True, save_local=False)
        



    
