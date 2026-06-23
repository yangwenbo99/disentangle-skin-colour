import os
from decimal import Decimal
from typing import Dict, Union, List, Tuple, Optional, Iterable
from pathlib import Path
import itertools
import json

import torch
from torch import Tensor
from torch import nn
import torch.optim as optim
import torch.optim.lr_scheduler as lrs
from tqdm import trange
from torchvision import transforms
from torchvision.transforms import functional as F
from timm.data.loader import MultiEpochsDataLoader



import utility
from visualizer import Visualizer
import model
from data import single_dataset
from model.combined_model import CombinedModel
from model.utility import get_barebone
from loss.color import get_color_losses
from loss.degrad import get_degrade_losses
from loss.latent import get_latent_losses
from loss.diversity import DiversityLoss
from loss.contra import get_contra_losses
from model.utility import get_barebone
from trainer import Trainer as MainTrainer


class Trainer(MainTrainer):
    # Let's use the main trainer due to our laziness
    def __init__(
            self, 
            config: Dict[str, Union[str, int, dict]], 
            model: CombinedModel, 
            loaders: Dict[str, MultiEpochsDataLoader], 
            logger: utility.Logger):
        self.config = config
        self.logger = logger
        self.model = model
        self.loaders = loaders

        self.logger.write_log(json.dumps(config, indent=2))


        barebone = get_barebone(self.model)

        # Optimizers and schedulers
        self.optimizer_gen = optim.Adam(
                params=barebone.get_param_gen(add_option=True), 
                lr=config['optim']['lr'], eps=config['optim']['epsilon'],
                betas=(config['optim']['beta1'], config['optim']['beta2']), 
                )
        self.optimizer_dis = optim.Adam(
                params=barebone.get_param_dis(add_option=True),
                lr=config['optim']['lr'], eps=config['optim']['epsilon'],
                betas=(config['optim']['beta1'], config['optim']['beta2']), 
                )
        self.scheduler_gen = lrs.StepLR(
            self.optimizer_gen, step_size=config['optim']['lr_decay_gen'],
            gamma=config['optim']['gamma_gen'])
        self.scheduler_dis = lrs.StepLR(
            self.optimizer_gen, step_size=config['optim']['lr_decay_dis'],
            gamma=config['optim']['gamma_dis'])

        # Loading
        if ckpt_name := config['log']['resume']:
            if 'ckpt_name' in config['log']:
                assert ckpt_name == config['log']['ckpt_name'], f"Conflict ckpt name: {ckpt_name} vs {config['log']['ckpt_name']}"
            print(f"[*] Loading model from checkpoint: {ckpt_name}")
            ckpt_dir = os.path.dirname(ckpt_name)
            name_stem = Path(ckpt_name).stem
            try: 
                self.load_model(
                        ckpt_dir=ckpt_dir,
                        name=name_stem, 
                        load_optim=not config['test']['test_only'])
            except:
                print("Unable to Load optimizers")
                assert config['log']['skip_missing']
                self.load_model(
                        ckpt_dir=ckpt_dir,
                        name=name_stem, 
                        load_optim=False)
            for _ in range(len(logger.log)):
                self.scheduler_gen.step()
                self.scheduler_dis.step()

        # Loss functions
        self.degrade_loss, self.degrade_loss_w, self.degrade_loss_name = get_degrade_losses(config['loss']['degrade_loss'], n_GPUs=config['hardware']['n_GPUs'])
        # GHELRI_mod: DELETED
        # self.color_loss, self.color_loss_w, self.color_loss_name = get_color_losses(config['loss']['color_loss'])
        self.latent_loss, self.latent_loss_w, self.latent_loss_name = get_latent_losses(config['loss']['latent_loss'])
        # GHELRI_mod: DELETED
        # self.contra_loss, self.contra_loss_w, self.contra_loss_name = get_contra_losses(config['loss']['contra_loss'], n_GPUs=config['hardware']['n_GPUs'])
        # self.contra_loss = torch.nn.CrossEntropyLoss().cuda()
        # GHELRI_mod: DELETED
        # self.diversity_loss_fn = None
        assert ('add_random_state' not in config['network'] or 
                not config['network']['add_random_state']), \
                "You are using the config for a wrong trainer. "  \
                "GHELRI does not need random states."

        # Logging
        self.screen_output_line: List[str] = [ ]
        self.log_file_output_line: List[str] = [ ]
        self.global_step = 0
        self.epoch = 0
        if not config['test']['test_only']:
            self.visualizer = Visualizer(checkpoints_dir=logger.dir, name=config['log']['save'])
            # TODO: Fix vidualizer

        # Settings
        if ('enabled' in config['network']['netCprs_ghelri'] and
                not config['network']['netCprs_ghelri']['enabled']):
            raise ValueError("GHELRI compression network must be enabled...  Otherwise why would you train a network for GHELRI?")


