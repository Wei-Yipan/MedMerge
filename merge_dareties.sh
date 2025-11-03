#!/bin/bash

MODEL1_PATH="LLAVA PATH"

MODEL2_LIST=(
"Med LLM PATH LIST"
)

BASE_MODEL_PATH="BASE MODEL PATH"

OUTPUT_DIR_BASE="./out"
ALPHA_LIST=(0.5)

DENSITY=0.2

MODE="dareties"

for MODEL2_PATH in "${MODEL2_LIST[@]}"; do
  MODEL2_NAME=$(basename "$MODEL2_PATH")

  echo "Merging with $MODEL2_NAME..."
  echo "Using Merging Method : $MODE..."

  for ALPHA in "${ALPHA_LIST[@]}"; do
    echo "Merging $MODEL1_PATH with $MODEL2_NAME using alpha=$ALPHA..."
    python merge.py \
      --model1_path "$MODEL1_PATH" \
      --model2_path "$MODEL2_PATH" \
      --basemodel_path "$BASE_MODEL_PATH" \
      --output_dir "$OUTPUT_DIR_BASE" \
      --alpha "$ALPHA" \
      --density "$DENSITY" \
      --mode "$MODE" 
  done
done
