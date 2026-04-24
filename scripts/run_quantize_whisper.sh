#!/usr/bin/env bash
# set -euo pipefail

export CUDA_VISIBLE_DEVICES=0
export CUDA_LAUNCH_BLOCKING=1

export TORCH_USE_CUDA_DSA=1
# export PYTORCH_NO_CUDA_MEMORY_CACHING=1
# export TORCH_LINALG_PREFER_CUSOLVER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# NUM_CALIBRATION_SAMPLES=(1024)

# for NUM_CALIBRATION_SAMPLE in "${NUM_CALIBRATION_SAMPLES[@]}"; do
#   python3 scripts/quantize_whisper.py \
#     --calibration-dir data/librispeech_asr_clean_train100 \
#     --calibration-pattern 'clean/train.100/*.parquet' \
#     --num-calibration-samples $NUM_CALIBRATION_SAMPLE
# done

python3 scripts/quantize_whisper.py \
  --calibration-dir /home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation \
  --calibration-pattern 'validation-*.parquet' \
  --num-calibration-samples 64 \
  # --text-column transcription \