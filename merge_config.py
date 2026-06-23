#!/bin/env python3

'''
python merge_config.py user_config.yaml patch.yaml --replacements old1:new1 old2:new2
'''

import yaml
import argparse
from typing import Any, Dict
from pathlib import Path

from yaml_option import merge_config, load_config, check_unused_keys

def replace_strings_in_config(config: Dict[str, Any], replacements: Dict[str, str]) -> Dict[str, Any]:
    for key, value in config.items():
        if isinstance(value, str):
            for old, new in replacements.items():
                if old in value:
                    config[key] = value.replace(old, new)
        elif isinstance(value, dict):
            replace_strings_in_config(value, replacements)
    return config

def set_nested_key(config: Dict[str, Any], key_path: str, value: Any,
                   dtype: str) -> None:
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

    keys = key_path.split('.')
    for key in keys[:-1]:
        if isinstance(config, dict):
            config = config.setdefault(key, {})
        elif isinstance(config, list):
            key_idx = int(key)
            config = config[key_idx]
        else:
            raise ValueError(f'Cannot set key {key} in non-dict/list config.')
    config[keys[-1]] = value


def main():
    parser = argparse.ArgumentParser(description='Merge YAML configs.')
    parser.add_argument('config_path', type=Path, nargs='+',
                        help='Path to the default config file(s)')
    parser.add_argument('-r', '--replacements', nargs='+', type=str, help='Pairs of strings to replace in the format old:new.')
    parser.add_argument('-o', '--output', type=str, help='Path to the output file.')
    parser.add_argument('-O', '--override', nargs='+', type=str, help='Options to override in the format key:value.')

    args = parser.parse_args()

    print(f"{args.config_path} used")
    config = load_config(args.config_path[0])
    for patch_path in args.config_path[1:]:
        # Merge each patch sequentially and warn for unused keys
        patch_config = load_config(patch_path)
        check_unused_keys(config, patch_config)
        config = merge_config(config, patch_config)


    if args.replacements:
        replacements = dict(replacement.split(':') for replacement in args.replacements)
        config = replace_strings_in_config(config, replacements)

    if args.override:
        for override in args.override:
            split = override.split(':')
            key_path, value = split[0], split[1]
            dtype = split[2] if len(split) > 2 else None
            set_nested_key(config, key_path, value, dtype)

    if args.output:
        with open(args.output, 'w') as f:
            yaml.dump(config, f)
    else:
        print(yaml.dump(config))

if __name__ == '__main__':
    main()
