import io
import os
from importlib import import_module
from typing import Dict, Union, Tuple, List


from .base_dataset import BaseDataset

class CombinedDataset(BaseDataset):
    def __init__(
            self, 
            opt: Dict[str, Union[str, int, List[int], List[dict]]], 
            train=True, 
            *args, **kwargs):
        """Initialize this dataset class.

        @param train: If set, this dataset is for training.  Otherwise, it is for testing.
        @param opt: stores all the experiment flags; should be a dict.
            The dict contains a special key 'subset', which is a list of dicts 
            for each subset/dataset.  
            Another optional special key 'repetition' may also be presented, 
            in which case, it should has the same length as 'subset', and 
            each value should be an integer specifying how many times the
            corresponding subset is repeated to form the final dataset.
            All other keys are passed to subsets' configurations. 
        """
        super(CombinedDataset, self).__init__(opt)
        SPECIAL_KEYS = ['subset', 'repetition', 'type', 'enabled']

        if 'repetition' in opt:
            self.repetition = opt['repetition']
        else:
            self.repetition = [1 for _ in range(len(opt['subset']))]

        # Prepare each subset's config
        extra_opts = {k: v for k, v in opt.items() if k not in SPECIAL_KEYS}
        self.subset_configs = []
        for i, subset_opt in enumerate(opt['subset']):
            subset_config = dict(extra_opts)  # start from extra options
            subset_config.update(subset_opt)
            self.subset_configs.append(subset_config)

        # Create each subset dataset
        self.subsets = []
        for i, subset_config in enumerate(self.subset_configs):
            subset_dataset = self._get_dataset(
                dataset_name=subset_config['type'], 
                config=subset_config, 
                train=train)
            self.subsets.append(subset_dataset)

        # Build a look-up table for fast indexing
        self.items = []  # each item is a tuple (subset_index, sample_index)
        for subset_idx, (subset_dataset, rep) in enumerate(zip(self.subsets, self.repetition)):
            n_samples = len(subset_dataset)
            for r in range(rep):
                for sample_idx in range(n_samples):
                    self.items.append( (subset_idx, sample_idx) )

        print(f"CombinedDataset initialized with {len(self.subsets)} subsets, total {len(self.items)} samples.")

    def __len__(self):
        """Return the total number of samples in the dataset."""
        return len(self.items)

    def __getitem__(self, index):
        """Return a data point and its metadata information.

        @param index: a random integer for data indexing
        @return: a dictionary that contains the following key-value pairs:
                 - 'A_img': [2, 3, h, w] two images patches cropped from an image in domain A. 
                 - 'A_path': the path of the image A
                 If used for paired learning, the following keys will also 
                 be presented:
                 - 'B_img': [3, h, w] an image in domain B
                 - 'B_path': the path of the image B
        """
        subset_idx, sample_idx = self.items[index]
        data = self.subsets[subset_idx][sample_idx]
        return data

    
    @staticmethod
    def _get_dataset(dataset_name: str, config: dict, train: bool):
        module = import_module('data.' + dataset_name.lower())  # load the right dataset loader module
        dataset = getattr(module, dataset_name.replace("_", ""))(config, train=train)  # load the dataset, args.data_train is the  dataset name
        return dataset





