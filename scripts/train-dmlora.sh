#!/bin/sh
set -eu
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

head=8
rank=8
alpha=16

base_model="${BASE_MODEL:-meta-llama/Meta-Llama-3-8B}"

model_path=checkpoints/llama3-lora-r$rank-a$alpha-subspace$head

mkdir -p "$model_path"

python -u finetune.py \
  --base_model "$base_model" \
  --data_path 'ft-training_set/commonsense_170k.json' \
  --output_dir "$model_path" \
  --batch_size 16 \
  --micro_batch_size 16 \
  --num_epochs 3 \
  --learning_rate 3e-4 \
  --cutoff_len 256 \
  --val_set_size 120 \
  --eval_step 80 \
  --save_step 80 \
  --adapter_name lora \
  --lora_r $rank \
  --lora_alpha $alpha \
  --lora_head $head \
  --target_modules '["q_proj", "k_proj", "v_proj", "up_proj", "down_proj"]'
