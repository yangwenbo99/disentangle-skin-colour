#!/bin/env python3

'''main_get_stats.py: Script to get statistics (incl. mean and std of the most
active features) from the model's training set. 

Remember to change the following configs:
    - config path
    - checkpoint path
'''
import argparse
from pathlib import Path
from typing import Dict, Any, Union, List
import warnings
import traceback
import sys
import math
import json

from torchvision import transforms
import torchvision
from PIL import Image
import torch
from torch import nn
import numpy as np
from matplotlib import pyplot as plt

import model.combined_model
from yaml_option import load_config, merge_config, dump_config_str
import utility
from data import get_loader
from model.combined_model import CombinedModel
# import loss   # We should not use the "Loss" class in our code
from trainer import Trainer

from main import _get_loader_config, _test_and_add_key, showwarning
from notebooks.load_model import load_trainer_from_config, load_config_, load_model_
from main_test_images import load_image, forward_latent_modifiable, \
        finish_latent, forward_gen, save_tensor_as_png, save_image, \
        SET_MODEL

GHELRI_SCALE = 16
COMPRESS_G = True
COMPRESS_L = False



if __name__ == '__main__':

    warnings.showwarning = showwarning  # Make sure warning messages are printed with stack trace

    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='User config file path')
    parser.add_argument('-k', '--checkpoint', 
                        help='Checkpoint path for testing', 
                        default='')
    parser.add_argument('-o', '--output_dir', help='Output directory for testing')
    parser.add_argument('-s', '--size', type=int, default=192,
                        help='Size to which input images are resized (default: 196)')
    # The following is actually not needed in this script, but it is presented
    # for the consistency of interface. 
    parser.add_argument('-a', '--add-edge-image', action='store_true',
                        help='Whether to add edge image as an additional channel to GHELRI')
    args = parser.parse_args()
    #default_config_path = Path(__file__).parent / 'options/default.yaml'
    #user_config_path = args.config if args.config else default_config_path
    config = load_config_(args.config)
    torch.manual_seed(config['seed'])

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)


    # Set config for testing
    config['data']['train']['enabled'] = False  
    config['test']['test_only'] = True

    config['hardware']['n_GPUs'] = 1
    if args.checkpoint:
        config['log']['resume'] = str(args.checkpoint)

    config['data']['test'] = dict[Any, Any](config['data']['train'])
    config['data']['test']['enabled'] = True

    config['network']['netCprs']['enabled'] = True


    # The 'test_only' option is structured in the 'log' section in the 
    # config file, but the logger needs it. 
    config['log']['test_only'] = True
    config['test']['test_only'] = True
    model, logger = load_model_(config)
    model = model.cuda()

    trainer = load_trainer_from_config(model, config, logger)


    model.eval()   # BOOM... this is important for models involving BatchNorm & entropy bottleneck

    SET_MODEL(model)

    egs = []
    els = []

    for batchi, raw_data in enumerate(trainer.loaders['test']):
        x_0 = raw_data['B_img'].cuda()
        y_0 = raw_data['A_img'][:, 0].cuda()
        y_0_key = raw_data['A_img'][:, 1].cuda()
        # eg = model.forward_latent(y_0, COMPRESS_G)
        eg = forward_latent_modifiable(y_0)
        el = model.forward_latent_local(y_0, COMPRESS_L)
        egs.append(eg.detach().cpu())
        els.append(el.detach().cpu())
        
        del x_0, y_0, y_0_key

        if batchi % 50 == 0: 
            print(batchi)

        if batchi > 1000:
            break

    egs_np = np.concatenate([eg.numpy() for eg in egs], axis=0)
    cov_matrix = np.cov(egs_np, rowvar=False)
    # cov_matrix = cov_matrix / np.std(cov_matrix.flatten())

    vars_ = np.diag(cov_matrix)

    # Find the indices of the sorted values in vars in descending order
    sorted_indices = np.argsort(vars_)[::-1]

    # Print the first 10 entries in 'vars_' with the highest values
    print("First 10 entries in 'vars_' with the highest values:")
    for index in sorted_indices[:10]:
        print(f"Index: {index}, Value: {vars_[index]}")

    mean_values = np.mean(egs_np, axis=0)
    print("Entries with the highest variance:")
    for index in sorted_indices[:10]:
        print(f"Index: {index}, Mean: {mean_values[index]}, Variance: {vars_[index]}")

    active_cov_matrix = cov_matrix[np.ix_(sorted_indices[:10], sorted_indices[:10])]

    plt.figure(figsize=(10, 10))
    plt.imshow(np.abs(active_cov_matrix), cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.title('Covariance Matrix of 10 Most Active Components')
    plt.xticks(np.arange(10), labels=sorted_indices[:10])
    plt.yticks(np.arange(10), labels=sorted_indices[:10])
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / 'active_cov_matrix.png')
    plt.close()

    # Compute correlation matrix and std for active entries
    active_stds = np.sqrt(np.diag(active_cov_matrix))
    std_outer = np.outer(active_stds, active_stds)
    active_corr_matrix = active_cov_matrix / std_outer

    # Create figure with two subplots: correlation matrix on top, std on bottom
    fig, (ax_corr, ax_std) = plt.subplots(
        2, 1, figsize=(10, 12), 
        gridspec_kw={'height_ratios': [3, 1]}
    )

    # Top: Correlation matrix
    im = ax_corr.imshow(
        active_corr_matrix, cmap='coolwarm', interpolation='nearest',
        vmin=-1, vmax=1
    )
    cbar = fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
    cbar.set_label('Correlation')
    ax_corr.set_title('Correlation Matrix of 10 Most Active Components')
    ax_corr.set_xticks(np.arange(10))
    ax_corr.set_xticklabels(sorted_indices[:10])
    ax_corr.set_yticks(np.arange(10))
    ax_corr.set_yticklabels(sorted_indices[:10])

    # Add correlation values as text annotations
    for i in range(10):
        for j in range(10):
            val = active_corr_matrix[i, j]
            # Use white text for dark cells, black for light cells
            text_color = 'white' if abs(val) > 0.5 else 'black'
            ax_corr.text(
                j, i, f'{val:.2f}', ha='center', va='center',
                color=text_color, fontsize=8
            )

    # Bottom: Standard deviation bar plot
    x_positions = np.arange(10)
    ax_std.bar(x_positions, active_stds, color='steelblue', edgecolor='black')
    ax_std.set_title('Standard Deviation of Active Entries')
    ax_std.set_xticks(x_positions)
    ax_std.set_xticklabels(sorted_indices[:10])
    ax_std.set_ylabel('Std')
    ax_std.set_xlim(-0.5, 9.5)  # Align with the correlation matrix

    # Add invisible colorbar placeholder to align with the correlation matrix
    sm = plt.cm.ScalarMappable(cmap='coolwarm')
    sm.set_array([])
    cbar_std = fig.colorbar(sm, ax=ax_std, fraction=0.046, pad=0.04)
    cbar_std.ax.set_visible(False)

    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / 'active_corr_and_std.png')
    plt.close()

    # Save the mean and std values to a JSON file
    stats = [
            {
                'index': int(index), 
                'mean': float(mean_values[index]), 
                'std': float(math.sqrt(vars_[index]))
            }
            for index in sorted_indices[:10]
            ]
    with open(Path(args.output_dir) / 'active_feature_stats.json', 'w') as f:
        json.dump(stats, f, indent=4)
