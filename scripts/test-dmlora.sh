#!/bin/sh
set -eu
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

head=8
rank=8
alpha=16

base_model="${BASE_MODEL:-meta-llama/Meta-Llama-3-8B}"

model_path=checkpoints/llama3-lora-r$rank-a$alpha-subspace$head
results_path=results/llama3-lora-r$rank-a$alpha-subspace$head

mkdir -p "$results_path"

for ds in ARC-Easy openbookqa social_i_qa ARC-Challenge winogrande piqa boolq hellaswag
do
  python -u commonsense_evaluate.py \
    --model LLaMA3 \
    --adapter LoRA \
    --dataset "$ds" \
    --batch_size 1 \
    --base_model "$base_model" \
    --lora_weights "$model_path" \
    --save_dir "$results_path"
done
