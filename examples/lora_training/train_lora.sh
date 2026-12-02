#!/usr/bin/env bash
# Train a LoRA on Ideogram 4.6 dev with the recommended settings (see README.md). They are a starting
# point, so feel free to change them. Run from diffusers' examples/dreambooth directory:
#
#   DATA_DIR=/path/to/my_pairs OUTPUT_DIR=my-lora bash train_lora.sh                       # image-to-image
#   DATA_DIR=/path/to/my_images OUTPUT_DIR=my-lora REFERENCE_COLUMN= bash train_lora.sh   # text-to-image
#
# DATA_DIR is an imagefolder: images plus a metadata.jsonl with "file_name" and "text" per image and,
# for image-to-image, a REFERENCE_COLUMN naming each input image (see README.md).
#
# The batch is NUM_GPUS x BATCH_PER_GPU images per step (48 recommended: 8 GPUs x 6). Keep that total
# if you change the GPU count, e.g. 4 GPUs x 12, or add gradient accumulation.
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-ideogram-ai/Ideogram-4.6-dev}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to your imagefolder}"
OUTPUT_DIR="${OUTPUT_DIR:-my-lora}"
REFERENCE_COLUMN="${REFERENCE_COLUMN-reference_path}"
NUM_GPUS="${NUM_GPUS:-8}"
BATCH_PER_GPU="${BATCH_PER_GPU:-6}"
# The training size: images are resized to RESOLUTION x RESOLUTION, which must be a multiple of 16.
# Pick it near your images' size.
RESOLUTION="${RESOLUTION:-1024}"
# Caption tokens plus, for image-to-image, the input image's tokens: (width / 32) x (height / 32),
# so 1024 for a 1024x1024 input. Training stops with an error if a sample doesn't fit; a lower value
# uses less memory.
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-2048}"
MAX_TRAIN_STEPS="${MAX_TRAIN_STEPS:-2500}"

REFERENCE_FLAGS=()
if [[ -n "${REFERENCE_COLUMN}" ]]; then
  REFERENCE_FLAGS=(--reference_column="${REFERENCE_COLUMN}")
fi

# --caption_dropout_prob: 10% of samples train with neither caption nor input image, which is what
#   the pipeline's guidance pass sees, so the LoRA can also be sampled with guidance_scale > 1.
# --instance_prompt is required by the script but unused: every image has its own caption.
accelerate launch --multi_gpu --num_processes="${NUM_GPUS}" --num_machines=1 --mixed_precision=bf16 \
  train_dreambooth_lora_ideogram4_6.py \
  --pretrained_model_name_or_path="${MODEL_NAME}" \
  --dataset_name="${DATA_DIR}" \
  --caption_column=text \
  ${REFERENCE_FLAGS[@]+"${REFERENCE_FLAGS[@]}"} \
  --instance_prompt=unused \
  --output_dir="${OUTPUT_DIR}" \
  --resolution="${RESOLUTION}" \
  --train_batch_size="${BATCH_PER_GPU}" \
  --gradient_accumulation_steps=1 \
  --rank=256 \
  --lora_alpha=256 \
  --learning_rate=1e-5 \
  --lr_scheduler=constant \
  --lr_warmup_steps=0 \
  --adam_beta2=0.95 \
  --adam_epsilon=1e-15 \
  --adam_weight_decay=0.0 \
  --logit_mean=1.0 \
  --logit_std=1.0 \
  --max_train_steps="${MAX_TRAIN_STEPS}" \
  --max_sequence_length="${MAX_SEQUENCE_LENGTH}" \
  --caption_dropout_prob=0.1 \
  --ema_decay=0.999 \
  --fp32_trainable_params \
  --mixed_precision=bf16 \
  --disable_training_autocast \
  --gradient_checkpointing \
  --cache_latents \
  --checkpointing_steps=500 \
  --seed=0 \
  --report_to=tensorboard
