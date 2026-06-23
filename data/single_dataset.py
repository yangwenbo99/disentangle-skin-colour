import io
import os
from pathlib import Path
from typing import Dict, Union, Tuple, Any, Optional

import lmdb
import pandas as pd
import torch
import PIL
from PIL import Image, ImageFile
from torch import nn
from torchvision.transforms import v2  # LOL, this line is needed to use v2...
                                       # even though the identifier v2 is not used directly
from torchvision import transforms as transforms
from torchvision.transforms.v2 import Transform
import torchvision.transforms.functional as F

from .base_dataset import BaseDataset
from .transforms import RandomSplineMap, RandomGrayscale, ScaleAtTest, parse_label

# ImageFile.LOAD_TRUNCATED_IMAGES = True  # Allow loading truncated images

_FORMAT_LIST = {
        'jpg': 'JPEG',
        'jpeg': 'JPEG',
        'png': 'PNG',
        'bmp': 'BMP',
        'avif': 'AVIF',
        }


def _build_lesion_mask_map(mask_dir: Path) -> Dict[str, str]:
    """Build a map from base stem to mask file path.
    Recursively list mask_dir. For files named {base}_Mask.png or {base}_Mash.jpg,
    map base -> full path. Later matches override earlier ones.
    """
    out: Dict[str, str] = {}
    suffix_marks = ('_Mask', '_Mash')
    for p in mask_dir.rglob('*'):
        if not p.is_file():
            continue
        stem = p.stem
        for suf in suffix_marks:
            if stem.endswith(suf):
                base = stem[: -len(suf)]
                out[base] = str(p.resolve())
                break
    return out


def _image_stem_to_mask_base(stem: str) -> str:
    """For lesion image stem (e.g. 'x' or 'x_aug_000'), return base name for mask lookup."""
    if '_aug_' in stem:
        return stem.split('_aug_')[0]
    return stem


class SingleDataset(BaseDataset):
    """This dataset class can load a set of images specified by the path --dataroot /path/to/data.

    It can be used for generating CycleGAN results only for one side with the model option '-model test'.
    """

    def __init__(self, opt: Dict[str, Union[str, int]], train=True, *args, **kwargs):
        """Initialize this dataset class.

        @param train: If set, this dataset is for training.  Otherwise, it is for testing.
        @param opt: stores all the experiment flags; should be a dict.  
            It should contains the following contents:
            - type (str): The type of the dataset. Should be 'Single_DataSet' for this class.
            - list_type (str): The type of the list. Should be 'paired_csv' for paired training or 'unpaired_csv' for unpaired training
            - n_threads (int): The number of threads for loading the dataset.
            - batch_size (int): The batch size for the data loader.
            - crop_size (int): The size of the crop patch.
            - patch_size (int): The final patch size. The images will be resized to this size.
            - use_lmdb (bool, optional, assumed to be False): Whether to use LMDB for storing the dataset.
            - db_basedir (str): The base directory for the LMDB database. This must be presented if use_lmdb is True.
            - root (str): The root directory of the dataset.  At this moment, only useful if not using LMDB. 
            - csv (str): The path to the CSV file containing the dataset.
            - csv_A_column (str): The column name in the CSV file for image A. Should be 'name' for paired training.
            - csv_B_column (str): The column name in the CSV file for image B. Should be 'ref_name' for paired training and empty for unpaired. 
            - csv_C_column (str): The (optional) column name in the CSV file for image C. Should be 'C_name' if additional training input is needed.  See technical report for details.
            - csv_path_is_relative (bool): Whether the paths in the CSV file are relative to the root directory.
            - suppress_crop (bool): If True, the images will not be cropped.
            - use_ghelri (bool): If True, use GHELRI to generate image B.  Alternatively, 
                it can be set to a string with one of the following values:
                'simple': simple normalization instead
                'ghelri': same as True
                'glrhei': downsample first, then histogram equalize.  (note that the order of the adjectives is actually inverted from what was expected from the typical grammatical order, same as GHELRI)
                'spline-ds': spline from n control points (n == spline_n + 1), then downsample
                'ds-spline': downsample first, then spline
            - spline_n (int): number of control sections for spline normalization.  Default: 8
            - labels (Optional[List[str]]): The list of labels for the dataset.  Default: None.
            - label_types (Optional[List[str]]): The list of types of the labels.  Default: None.
                                                 The list should have the same length as labels.
                                                 If not specified, all labels are assumed to be 'str'
            - lesion_mask_dir (Optional[Union[str, Path]]): If set, load lesion masks from this
                directory (recursively).  Masks are matched by stem: for image {name}.jpg or
                {name}_aug_{num:03d}.jpg the mask should be {name}_Mask.png or {name}_Mash.jpg.
        """
        BaseDataset.__init__(self, opt)

        self.use_db = opt['use_lmdb'] if 'use_lmdb' in opt else False
        if self.use_db:
            print(f"[*] Using lmdb: {opt['db_basedir']}")
            self.use_db = True
            self.db_basedir = opt['db_basedir']
        self.list_type = opt['list_type']
        self.use_relative_path = opt['csv_path_is_relative'] if 'csv_path_is_relative' in opt else False
        self.suppress_crop = opt['suppress_crop'] if 'suppress_crop' in opt else False  # NOTE: reserved for future use
        self.single_image = 'single_image' in opt and opt['single_image']

        self.min_size = opt['min_size'] if 'min_size' in opt else -1

        if not 'csv' in self.list_type:
            raise ValueError(f"[*] list_type {self.list_type} is not supported. Only 'paired_csv' and 'unpaired_csv' are supported.")

        csv_file: str = opt['csv']
        # if not train:
            # csv_file = csv_file.replace("train", "test")
        self.df = pd.read_csv(csv_file)
        self.A_paths = self.df[opt['csv_A_column']].tolist()
        self.B_paths = ''
        if opt['csv_B_column']:
            assert self.list_type == 'paired_csv'
            print(f"[*] Using GT: {opt['csv_B_column']}")
            self.B_paths = self.df[opt['csv_B_column']].tolist()
        else:
            assert self.list_type == 'unpaired_csv'

        if opt['use_ghelri']:
            assert self.list_type == 'unpaired_csv', "Only one method of obtaining image B is allowed.  You are selecting both supplying it in the CSV and using GHELRI."
            self.use_ghelri = opt['use_ghelri']
        else:
            self.use_ghelri = False

        if not self.suppress_crop:
            if opt['crop_size'] != opt['patch_size']:
                self.transform_head = transforms.v2.Resize(opt['patch_size'])
            else:
                self.transform_head = nn.Identity()
        else:
            self.transform_head = ScaleAtTest(
                    opt['patch_size'], opt['crop_size'],
                    opt.get('minimal_divider', -1))
        self.transform_tail = transforms.v2.Compose([
                transforms.v2.ToImage(),
                transforms.v2.ToDtype(torch.float32, scale=True),
                transforms.v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
        self.transform = transforms.v2.Compose([
                self.transform_head,
                self.transform_tail
                ])
        if self.use_ghelri:
            # Convert the input image ([..., C, H, W]) to a grayscale, 
            # histogram-equalized, low-resolution image.
            if opt.get('grayscale_method', 'default') == 'default':
                grayscale_transform = transforms.v2.Grayscale(num_output_channels=3)
            elif opt['grayscale_method'] == 'random':
                grayscale_transform = RandomGrayscale()
            else:
                raise ValueError(f"[*] Unknown grayscale method: {opt['grayscale_method']}")

            if self.use_ghelri in [True, 'ghelri', 'glrhei']:
                ghelri_transforms = [
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                        grayscale_transform,
                        transforms.v2.RandomEqualize(p=1),
                        transforms.v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                        ]
            elif self.use_ghelri == 'simple':
                ghelri_transforms = [
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                        grayscale_transform,
                        SelfNormalize(),
                        ]
            elif self.use_ghelri == 'simple-nonorm':
                # Same as 'simple', but without self-normalization
                ghelri_transforms = [
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                        grayscale_transform,
                        transforms.v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                        ]
            elif self.use_ghelri == 'passthrough':
                ghelri_transforms = [
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                        grayscale_transform,
                        transforms.v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                        ]
            elif self.use_ghelri in ['spline-ds', 'ds-spline']:
                spline_n = opt['spline_n'] if 'spline_n' in opt else 8
                ghelri_transforms = [
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                        grayscale_transform,
                        RandomSplineMap(n_sections=spline_n),
                        transforms.v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                        ]
            else:
                raise ValueError(f"[*] Unknown GHELRI type: {self.use_ghelri}")
            self.transform_ghelri = transforms.v2.Compose(ghelri_transforms)
            self.ghelri_scale = opt['ghelri_scale']

        self.has_img_C = False
        if 'csv_C_column' in opt and opt['csv_C_column']:
            self.has_img_C = True
            print(f"[*] Using additional input: {opt['csv_C_column']}")
            self.C_paths = self.df[opt['csv_C_column']].tolist()
            # Currently, the same transform for C and A is used.
            self.transform_C_head = self.transform_head
            self.transform_C_tail = self.transform_tail
            self.transform_C = self.transform

        self.input_noise_level = opt['input_noise_level']

        self._mask_path_map: Optional[Dict[str, str]] = None
        if 'lesion_mask_dir' in opt and opt['lesion_mask_dir']:
            mask_dir = Path(opt['lesion_mask_dir'])
            self._mask_path_map = _build_lesion_mask_map(mask_dir)

        self.labels = opt.get('labels', None)
        if self.labels is not None:
            self.label_types = opt.get('label_types', ['str'] * len(self.labels))

    def __init_db__(self):
        """Initialize the database."""
        db = lmdb.open(self.db_basedir, readonly=True, lock=False, readahead=False, meminit=False)
        self.txn = db.begin(write=False)

    def __get_img__(self, img_path: str) -> Image.Image:
        """
        Get the image from the given path.

        @param img_path: The path of the image.
        @return: The image in RGB format.
        """
        if self.use_db:
            imgbuf = self.txn.get(img_path.encode())
            try:
                img = Image.open(io.BytesIO(imgbuf), formats=[_FORMAT_LIST[img_path.split('.')[-1].lower()]]
                                 ).convert('RGB')
            except PIL.UnidentifiedImageError as e:
                print(f"[*] Failed to load image {img_path}: {e}")
                raise e
        else:
            if self.use_relative_path:
                img_path = os.path.join(self.root, img_path)
            img = Image.open(img_path).convert('RGB')
        return img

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
        if self.use_db and (not hasattr(self, "txn") or self.txn is None):
            self.__init_db__()

        A_path = self.A_paths[index]
        A_img_ori = self.__get_img__(A_path)

        if self.min_size > 0 and (
                A_img_ori.height < self.min_size or A_img_ori.width < self.min_size):
            # If the image is smaller than the minimum size, resize it
            # assert A_img_ori.width == A_img_ori.height
            A_img_ori = F.resize(A_img_ori, self.min_size)

        # random crop
        crop_size = self.opt['crop_size']
        crop_i_1 = torch.randint(0, A_img_ori.height - crop_size + 1, size=(1,)).item()
        crop_j_1 = torch.randint(0, A_img_ori.width - crop_size + 1, size=(1,)).item()
        crop_i_2 = torch.randint(0, A_img_ori.height - crop_size + 1, size=(1,)).item()
        crop_j_2 = torch.randint(0, A_img_ori.width - crop_size + 1, size=(1,)).item()

        A_img1_head, A_img = self._prepare_image(
                self.transform_head, self.transform_tail, 
                A_img_ori, crop_size, 
                crop_i_1, crop_j_1, crop_i_2, crop_j_2,
                self.input_noise_level,
                single_image=self.single_image
                )

        res = {"A_img": A_img, "A_path": A_path}

        if self.B_paths:
            B_path = self.B_paths[index]
            B_img_ori = self.__get_img__(B_path)

            if B_img_ori.size != A_img_ori.size:
                B_img_ori = B_img_ori.resize(A_img_ori.size)

            if not self.suppress_crop:
                B_img = self.transform(F.crop(B_img_ori, crop_i_1, crop_j_1, crop_size, crop_size))
            else:
                B_img = self.transform(B_img_ori)
            if self.input_noise_level > 0:
                noise = torch.randn_like(B_img) * self.input_noise_level
                B_img = B_img + noise
                B_img = torch.clamp(B_img, -1, 1)
            res.update({"B_img": B_img, "B_path": B_path})
        elif self.use_ghelri:
            # If using GHELRI, we need to generate a low-resolution image
            A_img1_ghelri = self._to_ghelri(A_img1_head, scale=self.ghelri_scale, upsample=True)
            A_img_ghelri = A_img1_ghelri
            res.update({"B_img": A_img_ghelri, "B_path": A_path + "_ghelri"})

        if self.has_img_C:
            C_path = self.C_paths[index]
            C_img_ori = self.__get_img__(C_path)

            if self.min_size > 0 and (
                    C_img_ori.height < self.min_size or C_img_ori.width < self.min_size):
                C_img_ori = F.resize(C_img_ori, self.min_size)
            assert C_img_ori.size == A_img_ori.size, \
                    f"[*] Image C size {C_img_ori.size} does not match image A size {A_img_ori.size}."

            _, C_img = self._prepare_image(
                    self.transform_C_head, self.transform_C_tail, 
                    C_img_ori, crop_size, 
                    crop_i_1, crop_j_1, crop_i_2, crop_j_2,
                    input_noise_level=0,
                    single_image=True,
                    )
            res.update({"C_img": C_img, "C_path": C_path})

        # Load lesion mask if requested (for demo metrics: resize/crop to match A_img)
        if self._mask_path_map is not None:
            a_stem = Path(A_path).stem
            base = _image_stem_to_mask_base(a_stem)
            mask_path = self._mask_path_map.get(base)
            if mask_path is not None:
                mask_pil = Image.open(mask_path).convert('L')
                # Masks often differ in size or aspect ratio; resize to lesion image
                mask_pil = mask_pil.resize(
                    A_img_ori.size, Image.Resampling.BILINEAR
                )
                if not self.suppress_crop:
                    mask_pil = F.crop(
                        mask_pil, crop_i_1, crop_j_1, crop_size, crop_size
                    )
                mask_head = self.transform_head(mask_pil)
                if not isinstance(mask_head, torch.Tensor):
                    mask_head = transforms.v2.Compose([
                        transforms.v2.ToImage(),
                        transforms.v2.ToDtype(torch.float32, scale=True),
                    ])(mask_head)
                if mask_head.dim() == 2:
                    mask_head = mask_head.unsqueeze(0)
                mask_bin = (mask_head > 0.5).float().clamp(0.0, 1.0)
                res["lesion_mask"] = mask_bin
            # If no mask found for this image, do not add key (caller may skip metrics)

        # Add labels if available
        if self.labels is not None:
            for label, dtype in zip(self.labels, self.label_types):
                value = self.df.iloc[index][label]
                parsed_value = parse_label(value, dtype)
                res.update({label: parsed_value})

        return res

    def _prepare_image(
            self, 
            transform_head: nn.Module,
            transform_tail: nn.Module,
            img: Image.Image,
            crop_size: int,
            crop_i_1, crop_j_1, crop_i_2, crop_j_2,
            input_noise_level: float,
            single_image: bool = False
            ) -> torch.Tensor:
        """Prepare the image for the model.

        @param img: The input image.
        @return: the transformed image
        """
        if not self.suppress_crop:
            img1_head = transform_head(F.crop(img, crop_i_1, crop_j_1, crop_size, crop_size))
            img1 = transform_tail(img1_head)
            img2_head = transform_head(F.crop(img, crop_i_2, crop_j_2, crop_size, crop_size))
            img2 = transform_tail(img2_head)
        else:
            # H, W = img.height, img.width
            # He = H % 64
            # H = H  - He
            # We = W % 64
            # W = W  - We
            # img1_head = img2_head = transform_head(F.crop(img, He // 2, We // 2, H, W))
            img1_head = img2_head = transform_head(img)
            img1 = img2 = transform_tail(img1_head)
        if not single_image:
            img = torch.stack((img1, img2), 0)
        else:
            img = img1
        if input_noise_level > 0:
            noise = torch.randn_like(img) * input_noise_level
            img = img + noise
            img = torch.clamp(img, -1, 1)

        return img1_head, img


    def _to_ghelri(self, img: torch.Tensor, scale=16, upsample=True):
        '''Convert the input image to a grayscale, histogram-equalized, 
        low-resolution image (GHELRI).  If upsample is True, the image will 
        be upsampled to the original size.
        '''
        # h, w = img.size  # The order here is wrong.... but since we always 
        # used square images for training, it was never detected
        w, h = img.width, img.height
        if self.use_ghelri in ['ds-spline', 'glrhei']:
            # Downsample first
            img = transforms.v2.functional.resize(img, (h // scale, w // scale), interpolation=transforms.v2.InterpolationMode.BICUBIC)
            img = self.transform_ghelri(img)
        else:
            # Downsample after
            img = self.transform_ghelri(img)
            img = transforms.v2.functional.resize(img, (h // scale, w // scale), interpolation=transforms.v2.InterpolationMode.BICUBIC)
        if upsample:
            img = transforms.v2.functional.resize(img, (h, w), interpolation=transforms.v2.InterpolationMode.BICUBIC)
        return img

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.A_paths)


class SelfNormalize(Transform):
    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        mean = torch.mean(inpt, dim=[1,2], keepdim=True)
        std = torch.std(inpt, dim=[1,2], keepdim=True)
        outpt = (inpt - mean) / (std + 1e-8)
        return outpt


if __name__ == "__main__":
    # Testing code
    import matplotlib.pyplot as plt

    def test_single_dataset():
        # Define the options for the SingleDataset
        opt = {
            'type': 'Single_DataSet',
            'list_type': 'paired_csv',
            'n_threads': 1,
            'batch_size': 1,
            'crop_size': 128,
            'patch_size': 128,
            'use_lmdb': False,
            'root': '/mnt/hdd/datasets/ffhq',
            'csv': '/mnt/hdd/datasets/ffhq/filelist.csv',
            'csv_A_column': 'name',
            'csv_B_column': 'ref_name',
            'csv_path_is_relative': True,
            'suppress_crop': False
        }

        # Initialize the dataset
        dataset = SingleDataset(opt)

        # Get the first image and its cropped version
        data = dataset[0]
        A_img = data['A_img'][0]  # get the first cropped image
        A_img = A_img.permute(1, 2, 0)  # change from CxHxW to HxWxC for visualization

        # Display the original image
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.imshow((A_img + 1) / 2)  # denormalize
        plt.title('Original Image')

        # Display the cropped image
        A_img_cropped = data['A_img'][1]  # get the second cropped image
        A_img_cropped = A_img_cropped.permute(1, 2, 0)  # change from CxHxW to HxWxC for visualization
        plt.subplot(1, 2, 2)
        plt.imshow((A_img_cropped + 1) / 2)  # denormalize
        plt.title('Cropped Image')

        plt.show()
    test_single_dataset()
