#!/bin/bash

VLM_PATH="LLAVA-PATH"
MED_PATHS=(
"Med LLM PATH LIST"
)
BASEMODEL_PATH="BASE LLM PATH"
MODEL2_PATH="None"
OUTPUT_DIR_BASE="ours_out"

# "L2base"  "AVG" "seq" 
MERGE_MODES=("AVG")

ALPHAS=(0.5)

for MODE in "${MERGE_MODES[@]}"; do
  for ALPHA in "${ALPHAS[@]}"; do
    echo ">>> Running merge with alpha = $ALPHA"
    echo ">>> Running merge with mode  = $MODE"

    MED_PATHS_ARG=""
    for path in "${MED_PATHS[@]}"; do
      MED_PATHS_ARG+=" $path"
    done

    python merge.py \
      --model1_path "$VLM_PATH" \
      --model2_path "$MODEL2_PATH" \
      --med_paths $MED_PATHS_ARG \
      --output_dir "$OUTPUT_DIR_BASE" \
      --alpha "$ALPHA" \
      --basemodel_path "$BASEMODEL_PATH" \
      --mode "$MODE"

    echo "✔ Merge with alpha=$ALPHA and mode=$MODE completed."
    echo ""
  done
done