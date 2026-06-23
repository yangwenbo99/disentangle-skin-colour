#!/bin/env python3 
''' resize.py resize lesion images
'''

import argparse
import json
from pathlib import Path
from joblib import Parallel, delayed
from typing import List
from PIL import Image, ImageFilter
import numpy as np
import csv

IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']

def process_image(input_file_path, output_path, args, config):
    imgs_params = [ ] 
    img = Image.open(input_file_path)
    if args.crop_location[0] >= 0:
        x, y, w, h = args.crop_location
        img = img.crop((x, y, x + w, y + h))
    h, w = img.size
    if h < args.min_img_size or w < args.min_img_size:
        print(f"Image {input_file_path} is too small, skipping.")
        return imgs_params
    scale = args.target_img_size / max(h, w)
    hn, wn = round(h * scale), round(w * scale)
    if hn < args.min_img_size or wn < args.min_img_size:
        print(f"Image {input_file_path} after scaling is too small, skipping.")
        return imgs_params
    img = img.resize((hn, wn), Image.LANCZOS)
    # Remove the alpha channel if exists
    if img.mode == 'RGBA':
        img = img.convert('RGB')
    out_image_name = input_file_path.with_suffix('.jpg').name
    out_image_path = output_path / out_image_name
    img.save(out_image_path, quality=95)  # Let's still use JPEG for speed
    imgs_params.append({
        'ori_path': str(input_file_path),
        'saved_path': str(out_image_path),
        'saved_name': out_image_name,
        'original_size': (h, w),
        'scaled_size': (hn, wn)
    })
    return imgs_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Simulate image distortion')
    parser.add_argument('-i', '--input', type=str, required=True, help='directory to input image')
    parser.add_argument('--input_filelist', type=str, default='', help='directory to input filelist')
    parser.add_argument('--img_path_rel', action='store_true', help='if set, img path will be considered relative to input dir')
    parser.add_argument('--min_img_size', type=int, default=340, help='minimum image size on the shorter edge')
    parser.add_argument('--target_img_size', type=int, default=620, help='image size (on the longer edge) after resizing')
    parser.add_argument('--crop_img_size', type=int, default=-1, help='(deprecated) same as target_img_size, kept for compatibility')
    parser.add_argument('--crop_location', type=int, nargs=4, default=[-1, -1, -1, -1], 
                        help='Crop location before resizing.  Format: x, y, w, h.  '
                             'If no crop is needed, set all to -1 (default).')
    parser.add_argument('-o', '--output', type=str, required=True, help='directory to output resized image')
    parser.add_argument('-c', '--config', type=str, default='', help='config file')
    
    args = parser.parse_args()

    if args.crop_img_size > 0:
        args.target_img_size = args.crop_img_size
        print(f"Warning: --crop_img_size is deprecated, use --target_img_size instead. Setting target_img_size to {args.target_img_size}")

    input_path = Path(args.input)
    output_path = Path(args.output)
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
            config = {}
    if args.input_filelist:
        with open(args.input_filelist, 'r') as f:
            input_filelist = f.read().splitlines()
            if input_filelist[0].startswith('name,'):
                # A csv file with header
                input_filelist = [line.split(',')[0] for line in input_filelist[1:]]
        if args.img_path_rel: 
            input_filelist = [input_path / file for file in input_filelist]
        else: 
            input_filelist = [Path(file) for file in input_filelist]
        print(f"Loaded {len(input_filelist)} images from filelist.")
    else:
        input_filelist = list(sorted(p for p in input_path.glob('*') if p.suffix.lower() in IMAGE_EXTS))

    output_path.mkdir(parents=True, exist_ok=True)

    #imgs_params: List[List[dict]] = Parallel(n_jobs=8)(delayed(process_image)(
        #input_file_path, output_path, args, config
        #) for input_file_path in input_filelist)
    imgs_params: List[List[dict]] = [process_image(
        input_file_path, output_path, args, config
        ) for input_file_path in input_filelist]

    with open(output_path / 'res.json', 'w') as f: 
        json.dump(imgs_params, f)

    with open(output_path / 'res.csv', 'w', newline='') as csvfile:
        fieldnames = ['name']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for img_param_group in imgs_params:
            for img_param in img_param_group:
                writer.writerow({'name': img_param['saved_name']})
