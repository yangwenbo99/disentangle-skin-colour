#!/bin/bash
# Example SLURM job script. Uncomment and adjust cluster-specific settings.
# #SBATCH --account=YOUR_SLURM_ACCOUNT
# #SBATCH --cpus-per-task=12
# #SBATCH --mem=100GB
# #SBATCH --gres=gpu:h100:1
# #SBATCH --time=1-00:00:00
# #SBATCH --mail-user=YOUR_EMAIL@example.com
# #SBATCH --mail-type=END,FAIL
# #SBATCH --output=out/%x-%j.out

# Instead of using images directly from SkinCap, we have some cleaning
# and cropping steps to concentrate more on the problematic skin regions.

# Activate your Python environment and install dependencies before running.
# torchcubicspline is required for spline-based data augmentation.

USE_GHELRI='passthrough'
LAMBDA_BPP_L=0.01
echo 'This experiment uses random grayscale conversion'
ANNOTATION="bpp-$LAMBDA_BPP_L"
COLOR_LOSS='3*rgbn,3*ciede_weighted'
BATCH_SIZE=18

TMP_BASE_DIR=${SLURM_TMPDIR:-/tmp}

EXP_NAME="poc_exp_2r-${ANNOTATION}"
CFG_PATH=$TMP_BASE_DIR/config.yaml

python merge_config.py \
    options/nibi/ori_test.yaml \
	options/nibi/ori_test_patch_1.yaml \
	options/nibi/combined_dataset_with_edge_images.yaml \
	options/nibi/ori_test_patch_1a-ghelri-2.yaml \
	options/nibi/enable_local_latent.yaml \
	options/nibi/random_grayscale.yaml \
    -o $CFG_PATH \
    -r EXP_NAME:$EXP_NAME \
	-O log.overwrite:false:bool \
	   data.train.use_ghelri:$USE_GHELRI:str \
	   loss.color_loss:$COLOR_LOSS:str \
	   loss.lambda_bpp_l:$LAMBDA_BPP_L:float \
	   data.train.batch_size:$BATCH_SIZE:int


python main.py -c $CFG_PATH
