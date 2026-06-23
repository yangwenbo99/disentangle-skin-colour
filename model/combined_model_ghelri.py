'''combined_model_ghelri.py  The combined model for compressing GHELRI
'''
from importlib import import_module
from typing import List
import math
from typing import Any, Dict, List, Union

import torch
import torch.nn.functional as F
from torch import nn
from compressai.entropy_models.entropy_models import EntropyBottleneck

from .blindsr import DASR, LPE, Encoder
from .blindsrlocal import IDASR, LPEL, LPELOri, DummyLPEL
from .blindsrlocal_abl import LPEL as LPEL_abl
from .mirnet_v2 import MIRNet_v2
from .Discriminator import DiscriminatorLinear
from moco.builder import MoCo, DummyMoCo
from .iclr_compression import ImageCompressor
from .compressors import CompressorHeadMLP
from .combined_model import CompressorWraper
from .ghelri import GHELRIEncoder, GHELRIDecoder


class CombinedModel(nn.Module):
    def __init__(self, config: dict[str, Any]):
        super(CombinedModel, self).__init__()

        # Encoder
        netE_type = eval(config['network_ghelri']['netE']['type'])
        self.netE: GHELRIEncoder = netE_type(**config['network']['netE']['args'])

        # Compressor
        self.netCprs = CompressorWraper(config['network_ghelri']['netCprs'])

        # Generator (Decompressor + Decoder)
        netG_type = eval(config['network_ghelri']['netG']['type'])
        self.netG: GHELRIDecoder = netG_type(**config['network_ghelri']['netG']['args'])

        # Discriminator
        # The advised type should be default
        net_G_input_dim = config['network']['netG']['in_dim'] if 'in_dim' in config['network']['netG'] else 1
        _C = config['network']['netP']['C']
        NDF = config['network']['netP']['NDF']
        if config['network']['netP']['strategy'] == 'conditioned':
            raise ValueError('Conditioned discriminator does not make sense for GHELRI')
            self.netP = DiscriminatorLinear(_C + net_G_input_dim, ndf=NDF, in_width=config['data']['patch_size']) # .cuda()
        elif config['network']['netP']['strategy'] == 'qiqa':
            raise NotImplementedError('QIQA discriminator is not implemented for GHELRI')
        elif config['network']['netP']['strategy'] == 'patched':
            self.netP = DiscriminatorLinear(_C * 2, ndf=NDF, in_width=config['data']['patch_size'] // 4) # .cuda()
        else:
            self.netP = DiscriminatorLinear(_C, ndf=NDF, in_width=config['data']['patch_size']) # .cuda()

        self.config = config


    def get_state_dict(self) -> Dict[str, dict]:
        '''Get the state dicts of the parts that require saving
        '''
        return {
                'netE': self.netE.state_dict(),
                'netCprs': self.netCprs.state_dict(),
                'netG': self.netG.state_dict(),
                'netP': self.netP.state_dict(),
                }


    def load_state_dict(self, state_dict: Dict[str, dict]) -> None:
        '''Load the state dicts of the parts that require loading
        '''
        self.netE.load_state_dict(state_dict['netE'])
        self.netCprs.load_state_dict(state_dict['netCprs'])
        self.netG.load_state_dict(state_dict['netG'])
        self.netP.load_state_dict(state_dict['netP'])

    def get_param_gen(self, add_option=True) -> List[torch.nn.Parameter]:
        '''Get the parameters to be passed to optimizer for the generation parts
        '''
        f = lambda x: x.requires_grad
        if add_option: 
            return [
                    {'params': filter(f, self.netE.parameters()), 'lr': self.config['optim']['lr_E_ghelri']},
                    {'params': filter(f, self.netCprs.parameters()), 'lr': self.config['optim']['lr_C_ghelri']},
                    {'params': filter(f, self.netG.parameters()), 'lr': self.config['optim']['lr_G_ghelri']},
                    ]
        else:
            return filter(f, list(self.netE.parameters()) + 
                               list(self.netCprs.parameters()) + 
                               list(self.netG.parameters()))

    def get_param_dis(self, add_option=True) -> List[torch.nn.Parameter]:
        '''Get the parameters to be passed to optimizer for the discrimination parts
        '''
        f = lambda x: x.requires_grad
        if add_option: 
            return [{'params': filter(f, self.netP.parameters()), 'lr': self.config['optim']['lr_P_ghelri']}] # type: ignore

        else:
            return filter(f, self.netP.parameters()) # type: ignore


    def forward_latent(self, y: torch.Tensor, compress=True) -> torch.Tensor:
        '''Get the latent representation from the input image
        '''
        e = self.netE(y)
        if compress:
            e, _, _ = self.netCprs(e)
        return e


        
