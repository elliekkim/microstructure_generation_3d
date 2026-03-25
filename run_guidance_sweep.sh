#!/usr/bin/env bash
set -e

MODEL_PATH="epoch=3999.ckpt"
BASE_OUT="./guidance_sweep_outputs"

STEPS=18
NUM_GENERATE=1
EMA=True

for W in 0.5 1.0 2.0 4.0
do
  OUT_DIR="${BASE_OUT}/w_${W}"
  mkdir -p "$OUT_DIR"

  python generate.py \
    --generate_method generate_based_on_tensor \
    --model_path "$MODEL_PATH" \
    --output_path "$OUT_DIR" \
    --steps "$STEPS" \
    --num_generate "$NUM_GENERATE" \
    --tensor_w "$W" \
    --ema "$EMA"
done