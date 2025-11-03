#!/bin/bash

MODEL1_PATH="LLAVA PATH"
OUTPUT_DIR_BASE="./out"
MODE="base"

ALPHA_LIST=(0.9)

MODEL2_LIST=(
  "Med-LLM PATH"
)

for MODEL2_PATH in "${MODEL2_LIST[@]}"; do
  MODEL2_NAME=$(basename "$MODEL2_PATH")

  for ALPHA in "${ALPHA_LIST[@]}"; do
    echo "Merging $MODEL1_PATH with $MODEL2_NAME using alpha=$ALPHA..."

    python merge.py \
      --model1_path "$MODEL1_PATH" \
      --model2_path "$MODEL2_PATH" \
      --output_dir "$OUTPUT_DIR_BASE" \
      --alpha "$ALPHA" \
      --mode "$MODE"
  done
done
