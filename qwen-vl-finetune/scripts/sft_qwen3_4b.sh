#!/bin/bash

# Distributed training configuration
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}

# DeepSpeed configuration
deepspeed=./scripts/zero3.json

# Model configuration
llm=Qwen/Qwen3-VL-4B-Instruct  # Using HuggingFace model ID

# Training hyperparameters
lr=1e-5
batch_size=1
grad_accum_steps=16

# Training entry point
entry_file=qwenvl/train/train_qwen.py

# Dataset configuration (replace with public dataset names)
datasets=finegym

# Output configuration
run_name="qwen3vl4b"
project_name="qwen3-vl-training"
timestamp=$(date +%Y%m%d%H%M%S)
output_dir=./output/qwen3_4b_sft_${datasets}_bs${batch_size}_lr${lr}_ga${grad_accum_steps}_${timestamp}

# Set wandb project name and API key via environment variables
export WANDB_PROJECT=${project_name}
export WANDB_API_KEY=7a619517ba1cd397bbfbb3405fc7470c60740dbf

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp True \
    --tune_mm_llm True \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 20 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --video_max_pixels 2097152 \
    --video_min_pixels 4096 \
    --video_fps 16 \
    --video_min_frames 32 \
    --video_max_frames 128 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 29 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 0 \
    --run_name ${run_name} \
    --report_to wandb"

# Set NCCL timeout to 1 hour (3600 seconds) to prevent timeout during slow operations
export NCCL_TIMEOUT=3600
# Enable NCCL debug info if needed
# export NCCL_DEBUG=INFO

# Launch training
torchrun --nproc_per_node=4 \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}