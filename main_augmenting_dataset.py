#!/bin/env python3

import argparse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Union, List, Optional
import warnings
import traceback
import sys
from collections import defaultdict
import random
import csv

import torch
from torch import nn
from tqdm import trange
import torchvision

import model.combined_model
from yaml_option import load_config, merge_config, dump_config_str
import utility
from data import get_loader
from model.combined_model import CombinedModel
# import loss   # We should not use the "Loss" class in our code
from trainer import Trainer

from main import _get_loader_config, _test_and_add_key, showwarning
from postprocessing import apply_post_processing


def _compute_metrics(
        ref: torch.Tensor,
        out: torch.Tensor,
        mask: Optional[torch.Tensor],
        metrics_config: List[str],
        ssim_fn: Any,
        lpips_fn: Any,
        device: torch.device,
) -> Dict[str, float]:
    """Compute similarity metrics between ref and out, optionally after masking.
    ref, out: [1, C, H, W] in [-1, 1]. mask: [1, 1, H, W] or [1, H, W] in 0-1, or None.
    Returns dict of metric name -> scalar (SSIM higher better, LPIPS lower better).
    """
    ref = ref.to(device)
    out = out.to(device)
    # Normalize to [0, 1] for metric backends
    ref_01 = (ref + 1) / 2.0
    out_01 = (out + 1) / 2.0
    ref_01 = torch.clamp(ref_01, 0, 1)
    out_01 = torch.clamp(out_01, 0, 1)
    if mask is not None:
        mask = mask.to(device)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        ref_01 = ref_01 * mask
        out_01 = out_01 * mask
    result: Dict[str, float] = {}
    if 'ssim' in metrics_config and ssim_fn is not None:
        ssim_val = ssim_fn(ref_01, out_01)
        result['ssim'] = ssim_val.item() if hasattr(ssim_val, 'item') else float(ssim_val)
    if 'lpips' in metrics_config and lpips_fn is not None:
        lpips_val = lpips_fn(ref_01, out_01)
        result['lpips'] = lpips_val.item() if hasattr(lpips_val, 'item') else float(lpips_val)
    return result

NUM_SAMPLED_ENTRIES = 10
MAX_BATCH_SIZE = 8
COMPRESS_GLOBAL = True
COMPRESS_LOCAL = True


class LatentSampler(ABC):
    """Abstract base class for latent vector sampling strategies.
    
    Subclasses must implement the `sample` method to provide different
    sampling strategies for generating augmented latent vectors.
    """
    
    def __init__(self, num_active_entries: int = NUM_SAMPLED_ENTRIES):
        """Initialize the sampler.
        
        Args:
            num_active_entries: Number of most active latent channels to
                                resample. Other channels are kept intact.
        """
        self.num_active_entries = num_active_entries
        self.active_indices: Optional[torch.Tensor] = None
    
    @abstractmethod
    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Sample new latent vectors based on the original latent.
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        
        Returns:
            [repeat, C] tensor of sampled latent vectors
        """
        pass
    
    def get_active_indices(self) -> Optional[torch.Tensor]:
        """Return the indices of active channels being resampled."""
        return self.active_indices


class HistogramSampler(LatentSampler):
    """Sample latent vectors by resampling from histogram distributions.
    
    This sampler uses precomputed histograms of latent values to sample
    new values for the most active channels.
    """
    
    def __init__(
            self,
            histogram_path: Path,
            num_active_entries: int = NUM_SAMPLED_ENTRIES,
            device: str = 'cuda'
    ):
        """Initialize the histogram sampler.
        
        Args:
            histogram_path: Path to the histogram file (.pt) containing
                            'min_max' and 'histograms' keys.
            num_active_entries: Number of most active latent channels to
                                resample based on their value range.
            device: Device to place tensors on ('cuda' or 'cpu').
        """
        super().__init__(num_active_entries)
        self.device = device
        self._load_histograms(histogram_path)
    
    def _load_histograms(self, histogram_path: Path) -> None:
        """Load and process histogram data from file.
        
        Args:
            histogram_path: Path to the histogram file.
        """
        histogram_data = torch.load(histogram_path)
        min_max = histogram_data['min_max']  # [C, 2] tensor
        histograms = histogram_data['histograms']  # List of C tensors
        
        # Determine the most active channels by their range
        range_ = min_max[:, 1] - min_max[:, 0]
        self.active_indices = torch.topk(
            range_, k=self.num_active_entries
        ).indices
        
        # Keep only the most active channels
        self.active_min_max = min_max[self.active_indices].to(self.device)
        self.active_histograms = [
            histograms[i].to(self.device) 
            for i in self.active_indices.tolist()
        ]
        
        print(f"Loaded histogram from {histogram_path}")
        print(f"Selected {self.num_active_entries} most active channels: "
              f"{self.active_indices.tolist()}")
    
    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Sample latent vectors by resampling the most active entries.
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        
        Returns:
            [repeat, C] tensor of sampled latent vectors
        """
        # Ensure ori_eg is 1D
        if ori_eg.dim() == 2:
            ori_eg = ori_eg.squeeze(0)
        
        C = ori_eg.shape[0]
        K = len(self.active_histograms)
        
        # Initialize output with repeated original latents
        sampled_latents = ori_eg.unsqueeze(0).expand(repeat, C).clone()
        
        # For each active channel, sample from its histogram
        for k in range(K):
            hist = self.active_histograms[k].float()
            # Convert histogram to probability distribution
            probs = hist / hist.sum()
            
            # Sample indices from the histogram
            sampled_indices = torch.multinomial(
                probs, num_samples=repeat, replacement=True
            )
            
            # Convert indices to actual values
            min_val = self.active_min_max[k, 0].item()
            sampled_values = sampled_indices.float() + min_val
            
            # Update the corresponding channel in the sampled latents
            channel_idx = self.active_indices[k].item()
            rand = torch.rand_like(sampled_values) - 0.5
            sampled_latents[:, channel_idx] = sampled_values + rand
        
        return sampled_latents


class DirectSampler(LatentSampler):
    """Sample latent vectors by repeating remembered latent vectors.
    """
    def __init__(
            self, 
            latent_dir: Path,
            histogram_path: Optional[Path] = None,
            csv_file_list: Path = None,
            num_active_entries: int = NUM_SAMPLED_ENTRIES,
            device: str = 'cuda'
            ):
        """Initialize the direct sampler.
        """
        super().__init__(num_active_entries)
        self.device = device
        self.latent_dir = latent_dir
        if histogram_path is not None:
            HistogramSampler._load_histograms(
                self,
                histogram_path
            )
        
        # Load all latents from the directory
        with open(latent_dir / 'fnames.txt', 'r') as f:
            lines = f.readlines()
        pivot_idx = max(i for i, l in enumerate(lines) if l.startswith('#'))
        image_fnames = [l.split('.')[0] for l in lines[pivot_idx + 1:]]
        latents = []
        for i in range(len(image_fnames)):
            latent = torch.load(args.latent_dir / f'latent_{i:05d}_000.pt')
            latents.append(latent)
        latents = torch.stack(latents).to(self.device)

        print("Loaded latents:", latents.shape) # [N, C], N ~ 1942, C ~ 256

        with open(csv_file_list, 'r') as f:
            reader = csv.DictReader(f)
            file_list = [row['name'].split('.')[0] for row in reader]
        print(f"Found {len(file_list)} files in the CSV file list.")
        file_set = set(file_list)

        filtered_latents = []
        filtered_fnames = []
        for fname, latent in zip(image_fnames, latents):
            if fname.split('.')[0] in file_set:
                filtered_latents.append(latent)
                filtered_fnames.append(fname)
        assert len(filtered_latents) == len(file_list), \
                f"Length mismatch: {len(filtered_latents)} vs {len(file_list)}"
        self.latents = torch.stack(filtered_latents)  # [N, C]

    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Sample latent vectors by selecting from existing latents.
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        """
        sampled_indices = torch.randint(
            low=0,
            high=self.latents.shape[0],
            size=(repeat,),
            device=self.device
        )
        sampled_latents = self.latents[sampled_indices, :].to(self.device)


        if self.active_indices is None:
            return sampled_latents
        else:
            # Replace only the active entries
            if ori_eg.dim() == 1:
                ori_eg = ori_eg.unsqueeze(0)
            ori_eg_expanded = ori_eg.expand(repeat, -1).clone().to(self.device)
            ori_eg_expanded[:, self.active_indices] = \
                sampled_latents[:, self.active_indices]
            return ori_eg_expanded


class NormalizingFlowSampler(LatentSampler):
    """Sample latent vectors using a trained normalizing flow model.
    
    This sampler uses a pretrained normalizing flow (from normflows library)
    to generate new latent vectors by sampling from the learned distribution.
    """
    
    def __init__(
            self,
            flow_model_path: Path,
            num_active_entries: int = NUM_SAMPLED_ENTRIES,
            device: str = 'cuda'
    ):
        """Initialize the normalizing flow sampler.
        
        Args:
            flow_model_path: Path to the saved normalizing flow model (.pt)
                containing model_state_dict, data_mean, data_std, args,
                and optionally active_indices.
            num_active_entries: Not used directly; active indices are loaded
                from the saved model if available.
            device: Device to place tensors on ('cuda' or 'cpu').
        """
        super().__init__(num_active_entries)
        self.device = device
        self._load_flow_model(flow_model_path)
    
    def _load_flow_model(self, flow_model_path: Path) -> None:
        """Load the normalizing flow model from file.
        
        Args:
            flow_model_path: Path to the saved model checkpoint.
        
        Raises:
            ValueError: If the flow model has fewer active channels than
                num_active_entries.
        """
        import normflows as nf
        
        checkpoint = torch.load(
            flow_model_path, map_location=self.device, weights_only=False
        )
        
        # Extract saved configuration
        saved_args = checkpoint['args']
        self.data_mean = checkpoint['data_mean'].to(self.device)
        self.data_std = checkpoint['data_std'].to(self.device)
        
        # Get active indices if saved (numpy array -> tensor)
        # Active indices are sorted by variance (highest first) in the
        # training script, so we can trim from the end to discard least active
        if 'active_indices' in checkpoint:
            loaded_active_indices = torch.from_numpy(
                checkpoint['active_indices']
            ).to(self.device)
            n_loaded = len(loaded_active_indices)
            
            # Check dimension compatibility with num_active_entries
            if n_loaded < self.num_active_entries:
                raise ValueError(
                    f"Flow model has {n_loaded} active channels, but "
                    f"num_active_entries={self.num_active_entries}. "
                    "The flow model must have at least as many active "
                    "channels as num_active_entries."
                )
            elif n_loaded > self.num_active_entries:
                # Trim to only use the most active entries (first N, since
                # they are sorted by variance in descending order)
                self.active_indices = \
                    loaded_active_indices[:self.num_active_entries]
                print(f"  Flow model has {n_loaded} active channels, "
                      f"using only the top {self.num_active_entries}")
            else:
                self.active_indices = loaded_active_indices
            
            # Model dimension is the full dimension it was trained on
            dim = n_loaded
        else:
            self.active_indices = None
            dim = len(self.data_mean)
        
        # Store the flow output dimension for use in sample()
        self._n_flow_dims = dim
        
        # Recreate the model architecture
        self.model = self._create_flow_model(
            dim=dim,
            n_flows=saved_args['n_flows'],
            hidden_dim=saved_args['hidden_dim'],
            flow_type=saved_args['flow_type']
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Loaded normalizing flow model from {flow_model_path}")
        print(f"  Flow type: {saved_args['flow_type']}, "
              f"n_flows: {saved_args['n_flows']}, "
              f"hidden_dim: {saved_args['hidden_dim']}")
        if self.active_indices is not None:
            print(f"  Active indices ({len(self.active_indices)}): "
                  f"{self.active_indices.tolist()}")
    
    def _create_flow_model(
            self,
            dim: int,
            n_flows: int,
            hidden_dim: int,
            flow_type: str
    ):
        """Create a normalizing flow model matching the training script.
        
        Args:
            dim: Dimensionality of the data
            n_flows: Number of flow layers
            hidden_dim: Hidden dimension in the coupling networks
            flow_type: Type of flow ('realnvp' or 'nsf')
        
        Returns:
            A normflows NormalizingFlow model
        """
        import normflows as nf
        
        # Base distribution: standard Gaussian
        base = nf.distributions.DiagGaussian(dim)
        
        flows = []
        if flow_type == 'realnvp':
            for _ in range(n_flows):
                flows.append(
                    nf.flows.MaskedAffineAutoregressive(
                        features=dim,
                        hidden_features=hidden_dim,
                        num_blocks=2
                    )
                )
                flows.append(nf.flows.LULinearPermute(dim))
        elif flow_type == 'nsf':
            for _ in range(n_flows):
                flows.append(
                    nf.flows.AutoregressiveRationalQuadraticSpline(
                        dim, num_blocks=2, num_hidden_channels=hidden_dim
                    )
                )
                flows.append(nf.flows.LULinearPermute(dim))
        else:
            raise ValueError(f"Unknown flow type: {flow_type}")
        
        return nf.NormalizingFlow(base, flows)
    
    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Sample latent vectors from the normalizing flow.
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        
        Returns:
            [repeat, C] tensor of sampled latent vectors
        """
        # Ensure ori_eg is 2D [1, C]
        if ori_eg.dim() == 1:
            ori_eg = ori_eg.unsqueeze(0)
        
        C = ori_eg.shape[1]
        
        with torch.no_grad():
            # Sample from the flow (in normalized space)
            # Flow outputs [repeat, _n_flow_dims] samples
            samples_normalized, _ = self.model.sample(repeat)
            # Denormalize to original scale
            samples = samples_normalized * self.data_std + self.data_mean
        
        if self.active_indices is None:
            # Flow was trained on all dimensions
            return samples
        else:
            # Flow was trained only on active dimensions;
            # keep original values for inactive dimensions.
            # Note: active_indices may have been trimmed to num_active_entries,
            # so we only use the first len(active_indices) columns from samples
            n_use = len(self.active_indices)
            output = ori_eg.expand(repeat, C).clone().to(self.device)
            output[:, self.active_indices] = samples[:, :n_use]
            return output


class NormalizationSampler(LatentSampler):
    """Normalization sampler is different from all other samplers.  
    Others are for augmenting the training set, but the normalization sampler
    is for normalizing both the training and testing set. 
    The "sampling" process is to assign each image a latent vector equals 
    the population mean.
    """
    def __init__(
            self, 
            latent_dir: Path,
            histogram_path: Optional[Path] = None,
            csv_file_list: Path = None,
            num_active_entries: int = -1,
            device: str = 'cuda'
            ):
        '''
        @param num_active_entries: Ignored
        '''
        super().__init__(num_active_entries)
        self.device = device
        self.latent_dir = latent_dir

        # Load all latents from the directory
        with open(latent_dir / 'fnames.txt', 'r') as f:
            lines = f.readlines()
        pivot_idx = max(i for i, l in enumerate(lines) if l.startswith('#'))
        image_fnames = [l.split('.')[0] for l in lines[pivot_idx + 1:]]
        latents = []
        for i in range(len(image_fnames)):
            latent = torch.load(args.latent_dir / f'latent_{i:05d}_000.pt')
            latents.append(latent)
        latents = torch.stack(latents).to(self.device)

        print("Loaded latents:", latents.shape) # [N, C], N ~ 1942, C ~ 256
        with open(csv_file_list, 'r') as f:
            reader = csv.DictReader(f)
            file_list = [row['name'].split('.')[0] for row in reader]
        print(f"Found {len(file_list)} files in the CSV file list.")
        file_set = set(file_list)

        filtered_latents = []
        filtered_fnames = []
        for fname, latent in zip(image_fnames, latents):
            if fname.split('.')[0] in file_set:
                filtered_latents.append(latent)
                filtered_fnames.append(fname)
        assert len(filtered_latents) == len(file_list), \
                f"Length mismatch: {len(filtered_latents)} vs {len(file_list)}"
        latents = torch.stack(filtered_latents)  # [N, C]
        self.mean_latent = latents.mean(dim=0, keepdim=True).to(self.device) # [1, C]
        self.std_latent = latents.std(dim=0, keepdim=True).to(self.device) # [1, C]

    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Returning the population mean repeated to appropriate shape
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        """
        return self.mean_latent.expand(repeat, -1)

class NaiveGaussianSampler(NormalizationSampler):
    """
    Sample latent vectors by assuming it has diagonal Gaussian distribution.

    Since the data preparation process is essentially the same as the 
    NormalizationSampler, we reuse the code
    """
    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        """Returning the population mean repeated to appropriate shape
        
        Args:
            ori_eg: [C] or [1, C] original latent vector
            repeat: Number of samples to generate
        """
        # Sample from the Gaussian distribution defined by the population mean and std
        samples = self.mean_latent + self.std_latent * torch.randn(
            (repeat, self.mean_latent.shape[1]), device=self.device
        )
        return samples


class FlowAndDirectSampler(LatentSampler):
    '''This is the sampler corresponding to the `__flow_active` dataset
    in the technical document.  This method uses the FlowSampler to sample
    active channels and uses the DirectSampler to sample inactive channels, 
    then combines them together.
    '''
    def __init__(
            self,
            flow_sampler: NormalizingFlowSampler,
            direct_sampler: DirectSampler,
            num_active_entries: int = NUM_SAMPLED_ENTRIES
    ):
        super().__init__(num_active_entries)
        self.flow_sampler = flow_sampler
        self.direct_sampler = direct_sampler
        self.direct_sampler.active_indices = None
        self.active_indices = flow_sampler.get_active_indices()

    def sample(self, ori_eg: torch.Tensor, repeat: int) -> torch.Tensor:
        # Sample active channels using the flow sampler
        flow_samples = self.flow_sampler.sample(ori_eg, repeat)
        # Sample inactive channels using the direct sampler
        direct_samples = self.direct_sampler.sample(ori_eg, repeat)
        assert self.active_indices is not None, \
                "FlowAndDirectSampler requires active_indices to be defined"
        # Combine the samples
        output = direct_samples.clone()
        output[:, self.active_indices] = flow_samples[:, self.active_indices]
        return output


def create_sampler(args: argparse.Namespace) -> LatentSampler:
    """Factory function to create the appropriate sampler based on args.
    
    Args:
        args: Parsed command-line arguments containing sampling_mode and
              related configuration.
    
    Returns:
        An instance of LatentSampler subclass.
    
    Raises:
        ValueError: If the sampling mode is not supported.
    """
    if args.sampling_mode == 'histogram':
        return HistogramSampler(
                histogram_path=args.histogram_path,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
    elif args.sampling_mode == 'direct':
        return DirectSampler(
                latent_dir=args.latent_dir,
                histogram_path=args.histogram_path,
                csv_file_list=args.csv_file_list,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
    elif args.sampling_mode == 'flow':
        return NormalizingFlowSampler(
                flow_model_path=args.flow_model_path,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
    elif args.sampling_mode == 'normalization':
        return NormalizationSampler(
                latent_dir=args.latent_dir,
                histogram_path=args.histogram_path,
                csv_file_list=args.csv_file_list,
                num_active_entries=-1  # Not used for this sampler
                )
    elif args.sampling_mode == 'naive_gaussian':
        return NaiveGaussianSampler(
                latent_dir=args.latent_dir,
                histogram_path=args.histogram_path,
                csv_file_list=args.csv_file_list,
                num_active_entries=-1  # Not used for this sampler
                )
    elif args.sampling_mode == 'flow_active':
        flow_sampler = NormalizingFlowSampler(
                flow_model_path=args.flow_model_path,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
        direct_sampler = DirectSampler(
                latent_dir=args.latent_dir,
                histogram_path=args.histogram_path,
                csv_file_list=args.csv_file_list,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
        return FlowAndDirectSampler(
                flow_sampler=flow_sampler,
                direct_sampler=direct_sampler,
                num_active_entries=NUM_SAMPLED_ENTRIES
                )
    else:
        raise ValueError(f"Unknown sampling mode: {args.sampling_mode}")


if __name__ == '__main__':
    warnings.showwarning = showwarning  # Make sure warning messages are printed with stack trace
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', help='User config file path')
    parser.add_argument('-o', '--output-dir', type=Path, required=True,
                        help='Directory to save the augmented images')
    parser.add_argument('-r', '--repeat', type=int, default=2,
                        help='How many augmented images to generate per input image')
    parser.add_argument('-b', '--balance-labels', action='store_true',
                        help='If set, balance the labels by sampling more for images with rare labels')
    parser.add_argument('-p', '--post-process', action='store_true',
                        help='If set, apply post-processing to the augmented images')
    parser.add_argument('--lesion-mask-dir', type=Path, default=None,
                        help='If provided, input and result images are ANDed '
                        'with the mask before computing similarity metrics. '
                        'Directory is read recursively; masks are matched by '
                        'stem: {name}_Mask.png or {name}_Mash.jpg for image '
                        '{name}.jpg or {name}_aug_*.jpg.')
    parser.add_argument('--matrics', type=str, nargs='*', default=None,
                        metavar='METRIC',
                        help='Similarity metrics to compute: ssim, lpips. '
                        'If given, metrics are reported (and optionally '
                        'before/after post-processing when -p is set).')
    parser.add_argument('-s', '--sampling-mode', type=str, default='histogram',
                        choices=['histogram', 'direct', 'flow', 'normalization', 'naive_gaussian', 'flow_active'],
                        help='Latent sampling strategy: histogram (resample '
                        'from histograms), direct (sample from existing '
                        'latents), or flow (sample from normalizing flow)'
                        )
    parser.add_argument('-H', '--histogram-path', type=Path, default=None,
                        help='Path to the histogram file for latent sampling. '
                        'If provided for the direct sample mode, they will be '
                        'used to determine the most active channels and '
                        'resampling is only done on those channels.'
                        )
    parser.add_argument('--latent-dir', type=Path, default=None,
                        help='Directory containing the latents '
                        '(required for direct sampling mode)')
    parser.add_argument('--flow-model-path', type=Path, default=None,
                        help='Path to a trained normalizing flow model (.pt) '
                        '(required for flow sampling mode)')
    parser.add_argument(
            '--csv-file-list', type=Path, required=True,
            help='Path to a text file containing the list of images whose '
            'latents are to be used for direct sampling')
    args = parser.parse_args()
    if args.sampling_mode == 'histogram':
        assert args.histogram_path is not None, \
            "Histogram path must be provided when using histogram sampling mode."
    elif args.sampling_mode in ['direct', 'normalization', 'naive_gaussian']:
        if args.latent_dir is None:
            raise ValueError(
                "Latent directory must be provided when using direct "
                "sampling mode."
            )
        if args.csv_file_list is None:
            raise ValueError(
                "CSV file list must be provided when using direct "
                "sampling mode."
            )
    elif args.sampling_mode == 'flow':
        if args.flow_model_path is None:
            raise ValueError(
                "Flow model path (--flow-model-path) must be provided when "
                "using flow sampling mode."
            )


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
            loader_config['suppress_crop'] = True  # MODIFIED HERE TO SUPPRESS CROPPING
            loader_config['single_image'] = True
            loader_config['batch_size'] = 1  # Process one image at a time due to the different image size
            loader_config['minimal_divider'] = 16
            if args.lesion_mask_dir is not None:
                loader_config['lesion_mask_dir'] = args.lesion_mask_dir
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

        # Check the global compressor is EntropyBottleneck
        if config['network']['netCprs']['type'] != 'EntropyBottleneck':
            raise ValueError("This script only supports EntropyBottleneck for global latent compression.")
        if config['network']['netCprs'].get('tail', ''):
            raise ValueError("This script does not support a tail in the compressor wrapper. "
                             "and neither does other scripts in this project support it. "
                             "They just don't complain."
                             )
        

        ###############################
        # Determine sampling weights for balancing labels
        ###############################
        if args.balance_labels:
            # Get the distribution of the labels from the dataset
            df = trainer.loaders['train'].dataset.df
            label_counts = df['malignant'].value_counts().to_dict()
            max_count = max(label_counts.values())
            sampling_weights = {
                label: max_count / count for label, count in label_counts.items()
            }
        else:
            sampling_weights = defaultdict(lambda: 1.0)

        ###############################
        # Initialize latent sampler
        ###############################
        sampler = create_sampler(args)

        args.output_dir.mkdir(parents=True, exist_ok=True)

        ###############################
        # Metrics setup (for demo: SSIM & LPIPS, optionally with mask)
        ###############################
        metrics_config: List[str] = []
        if args.matrics:
            metrics_config = [
                m.lower() for m in args.matrics
                if m.lower() in ('ssim', 'lpips')
            ]
        ssim_fn: Any = None
        lpips_fn: Any = None
        if metrics_config:
            if 'ssim' in metrics_config:
                from piq import ssim as piq_ssim
                ssim_fn = lambda x, y: piq_ssim(
                    x, y, data_range=1.0, reduction='mean'
                )
            if 'lpips' in metrics_config:
                from loss.degrad import LPIPS_Loss
                lpips_fn = LPIPS_Loss().cuda()
                lpips_fn.eval()
        metric_records: List[Dict[str, float]] = []
        device_metrics = torch.device('cuda')

        ###############################
        # Augmenting the dataset
        ###############################
        trainer.model.eval()
        train_loader = trainer.loaders['train']
        max_len = len(train_loader.dataset)
        with trange(0, max_len) as pbar, \
                open(args.output_dir / 'augmented_list.csv', 'w') as f_list:
            fields = ['name']
            if 'malignant' in trainer.loaders['train'].dataset.df.columns:
                fields.append('malignant')
            writer = csv.DictWriter(f_list, fieldnames=fields)
            writer.writeheader()

            for batch_idx, paired_vars_l in enumerate(train_loader):
                # Update progress bar
                # pbar.set_description(f"Processing image {batch_idx + 1}/{max_len}")
                pbar.update(1)
                with torch.no_grad():
                    paired_vars = {
                            'x_0': paired_vars_l['B_img'].cuda(),
                            'y_0': paired_vars_l['A_img'][:, ...].cuda(),
                            # 'y_0_key': paired_vars_l['A_img'][:, 1, ...].cuda(),
                            }

                    if 'C_img' in paired_vars_l:
                        x_0_a = paired_vars_l['C_img'].cuda()
                        paired_vars['x_0'] = torch.cat((paired_vars['x_0'], x_0_a), dim=1)

                    # determining the repetition for this image
                    repeat = args.repeat
                    if args.balance_labels:
                        label = paired_vars_l['malignant'][0].item()
                        repeat = args.repeat * sampling_weights[label]
                        repeat_int = int(repeat)
                        repeat_frac = repeat - repeat_int
                        if random.random() < repeat_frac:
                            repeat_int += 1
                        repeat = repeat_int

                    eg = trainer.model(
                            'latent', 
                            y=paired_vars['y_0'],
                            compress=COMPRESS_GLOBAL
                            ) # [1, C]

                    el = trainer.model(
                            'latent_local',
                            y=paired_vars['y_0'],
                            compress=COMPRESS_LOCAL
                            ) # [1, Cl, Hl, Wl]

                    # Pre-compute reproduced image for post-processing
                    # (only once, outside the batch loop)
                    if args.post_process:
                        reproduced = trainer.model(
                                'partial',
                                x=paired_vars['x_0'],
                                eg=eg,
                                el=el,
                        )[0] # [1, C, H, W]
                    
                    # Process repetitions in batches to avoid OOM
                    for batch_start in range(0, repeat, MAX_BATCH_SIZE):
                        batch_end = min(batch_start + MAX_BATCH_SIZE, repeat)
                        batch_size = batch_end - batch_start
                        
                        # Sample new global latent vectors for this batch
                        sampled_egs_batch = sampler.sample(
                            ori_eg=eg,
                            repeat=batch_size
                        )
                        # Expand other variables to match the batch size
                        el_batch = el.expand(batch_size, -1, -1, -1)
                        paired_vars_batch = {
                            'x_0': paired_vars['x_0'].expand(
                                batch_size, -1, -1, -1
                            ),
                            'y_0': paired_vars['y_0'].expand(
                                batch_size, -1, -1, -1
                            ),
                        }
                        # Generate augmented images
                        outputs_batch = trainer.model(
                                'partial',
                                x=paired_vars_batch['x_0'],
                                eg=sampled_egs_batch,
                                el=el_batch,
                        )[0] # [batch_size, C, H, W]
                        mask_batch = paired_vars_l.get('lesion_mask')
                        ref_y = paired_vars['y_0']
                        if metrics_config:
                            for i in range(batch_size):
                                rec = _compute_metrics(
                                    ref_y,
                                    outputs_batch[i : i + 1],
                                    mask_batch,
                                    metrics_config,
                                    ssim_fn,
                                    lpips_fn,
                                    device_metrics,
                                )
                                if args.post_process:
                                    rec = {
                                        k + '_before': v
                                        for k, v in rec.items()
                                    }
                                metric_records.append(rec)
                        if args.post_process:
                            outputs_batch = apply_post_processing(
                                input_img=paired_vars['y_0'],
                                reproduced_img=reproduced.expand_as(
                                    paired_vars_batch['y_0']
                                ),
                                manipulated_img=outputs_batch,
                                weight='quadratic'
                            )
                            if metrics_config:
                                for i in range(batch_size):
                                    rec_after = _compute_metrics(
                                        ref_y,
                                        outputs_batch[i : i + 1],
                                        mask_batch,
                                        metrics_config,
                                        ssim_fn,
                                        lpips_fn,
                                        device_metrics,
                                    )
                                    idx = len(metric_records) - batch_size + i
                                    for k, v in rec_after.items():
                                        metric_records[idx][
                                            k + '_after'
                                        ] = v
                        # Save augmented images and update the csv file
                        for i in range(batch_size):
                            out_img = outputs_batch[i, ...]
                            aug_idx = batch_start + i
                            out_fname = (
                                f"{paired_vars_l['A_path'][0].split('.')[0]}"
                                f"_aug_{aug_idx:03d}.png"
                            )
                            torchvision.utils.save_image(
                                out_img,
                                args.output_dir / out_fname,
                                normalize=True,
                                value_range=(-1, 1)
                            )
                            row = {'name': out_fname}
                            if 'malignant' in (
                                trainer.loaders['train'].dataset.df.columns
                            ):
                                row['malignant'] = (
                                    paired_vars_l['malignant'][0].item()
                                )
                            writer.writerow(row)

        ###############################
        # Report metrics (demo: before/after post-processing if -p)
        ###############################
        if metric_records and metrics_config:
            all_keys = list(metric_records[0].keys())
            with open(args.output_dir / 'metrics.csv', 'w', newline='') as mf:
                mwriter = csv.DictWriter(mf, fieldnames=all_keys)
                mwriter.writeheader()
                mwriter.writerows(metric_records)
            # Summary: mean per metric
            summary: Dict[str, float] = {}
            for k in all_keys:
                vals = [r[k] for r in metric_records if k in r and r[k] is not None]
                if vals:
                    summary[k] = sum(vals) / len(vals)
            if summary:
                print('Metrics summary (mean over augmented images):')
                for k, v in sorted(summary.items()):
                    print(f'  {k}: {v:.6f}')

