#!/bin/env python3 
''' resize.py Find the "edges" of lesion images.  The "edges" founds are 
mainly corresponding to body hair, ruler, and blood vessels.

This script takes the output of resize.py as input.  Copy (hard link) the
output images, generate the "edge maps" and save them to the output 
directory.   Again, use use lmdb_pack.py to pack the output images to lmdb.
'''

import argparse
import json
from pathlib import Path
from joblib import Parallel, delayed
from typing import List
from PIL import Image, ImageFilter
import numpy as np
import csv
import os
import errno
import shutil

from image_filter import apply_filter

FILTER_CONFIG = {
        'pre_op': 'none',
        'edge_filter': 'laplace',
        'contrast_filter': 'local_contrast',
        'final_filter': 'none',
        }


def process_image(
        input_dir_path: Path,
        output_dir_path: Path,
        img_params: List[dict],
        ):
    if not img_params:
        # img_params may be empty
        return []
    assert len(img_params) == 1, "Expecting one image per entry"
    img_param = img_params[0]
    saved_name = img_param['saved_name']
    input_file_path = input_dir_path / saved_name
    output_ori_img_path = output_dir_path / saved_name
    # Using jpg for speed...  This is the compromize we are willing to make
    output_edge_img_path = output_dir_path / saved_name.replace('.jpg', '_edge.jpg')

    # Link the original image first
    try:
        os.link(input_file_path, output_ori_img_path)
    except OSError as e:
        assert e.errno == errno.EXDEV
        # File is on different filesystem, copy instead
        shutil.copy2(input_file_path, output_ori_img_path)

    apply_filter(
            input_file_path,
            output_edge_img_path,
            **FILTER_CONFIG,
            )
    img_params[0]['edge_saved_path'] = str(output_edge_img_path)
    img_params[0]['edge_saved_name'] = output_edge_img_path.name
    return img_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simulate image distortion')
    parser.add_argument('-i', '--input', type=str, required=True, help='directory to input image')
    parser.add_argument('-o', '--output', type=str, required=True, help='directory to output resized image')
    parser.add_argument('-c', '--config', type=str, default='', help='config file')
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
            config = {}

    with open(input_path / 'res.json', 'r') as f:
        imgs_params = json.load(f)
    print(f"Total {len(imgs_params)} images to process.")
    output_path.mkdir(parents=True, exist_ok=True)

    processed_imgs_params: List[List[dict]] = [
        process_image(input_path, output_path, img_params)
        for img_params in imgs_params
    ]
    with open(output_path / 'res.json', 'w') as f: 
        json.dump(imgs_params, f)

    with open(output_path / 'res.csv', 'w', newline='') as csvfile:
        fieldnames = ['name', 'C_name']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for img_param_group in imgs_params:
            for img_param in img_param_group:
                writer.writerow(
                        {
                            'name': img_param['saved_name'],
                            'C_name': img_param['edge_saved_name'],
                            }
                            )




