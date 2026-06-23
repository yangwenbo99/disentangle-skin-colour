'''contra.py  Utility for Contrastive Loss
'''
import torch
from torch import nn

def get_contra_losses(degrade_loss_args: str, n_GPUs=-1):
    '''
    @param n_GPUs: the number of GPUs for constructing DataParallel.  
                   Only used in some loss functions
    '''
    losses = []
    loss_weights = []
    loss_names = []
    if len(degrade_loss_args) == 0:
        print("[*] No degrade loss specified, returning an empty list.")
        return losses, loss_weights, loss_names
    for loss_raw in degrade_loss_args.strip(",").split(","):
        loss_weight, loss_type = loss_raw.split("*")
        loss_weight = float(loss_weight)
        loss_type = loss_type.lower()
        loss_weights.append(loss_weight)
        loss_names.append(loss_type)
        
        if loss_type == "ce":
            losses.append(nn.CrossEntropyLoss().cuda())
        elif loss_type == "skip":
            losses.append(dummy_contra_loss)
        else:
            raise ValueError(f"[*] Unknown degrade loss type: {loss_type}")

        print(f"[*] Using degrade loss type: {loss_type}, weight: {loss_weight}")
    
    return losses, loss_weights, loss_names


def dummy_contra_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    Dummy contrastive loss function that does nothing.
    This is used as a placeholder when no contrastive loss is needed.
    """
    # Simply returning a zero tensor should be fine for now... as this loss
    # is always added to other losses.  This SHOULD not create errors when 
    # propagate .backward()....
    device = x.device if x is not None else torch.device('cuda:0')
    dtype = x.dtype if x is not None else torch.float32
    return torch.tensor(0.0, device=device, dtype=dtype)
