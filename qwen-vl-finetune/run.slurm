#!/bin/bash
#SBATCH --job-name="train_qwen_plain"
#SBATCH --output="out.%j.%N.out"
#SBATCH --partition=gpuA100x4
#SBATCH --mem=208G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1  # could be 1 for py-torch
#SBATCH --gpus-per-node=4
#SBATCH --account=bbqq-delta-gpu    # <- match to a "Project" returned by the "accounts" command
#SBATCH -t 47:59:00
#SBATCH -e slurm-%j.err
#SBATCH -o slurm-%j.out

# Initialize conda for bash shell
eval "$(conda shell.bash hook)"

# Activate the conda environment
conda activate /taiga/illinois/eng/ece/n-ahuja/xiaodan/.conda/envs/qwen

# Change to working directory
cd /taiga/illinois/eng/ece/n-ahuja/xiaodan/Qwen3-VL/qwen-vl-finetune

# Set environment variables
export TRITON_CACHE_DIR=/scratch/bbqq/xiaodan/.triton/autotune
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export TORCHCODEC_ENABLED=0  # Disable problematic torchcodec

srun bash scripts/sft_qwen3_4b.sh