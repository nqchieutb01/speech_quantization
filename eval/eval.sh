
# python3 eval_qwen_omni.py \
#   --checkpoint /home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-gptq-FP8_DYNAMIC-G128-256-en \
#   --parquet "/home/chieu.nguyen/Documents/speech_quantization/data/librispeech_asr_clean_test/clean/test/0000.parquet" \
#   --batch-size 16 \
#   --device cuda \
#   --language en \

python3 eval_qwen_omni.py \
  --checkpoint /home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-gptq-FP8_DYNAMIC-G128-256-en \
  --parquet "/home/chieu.nguyen/Documents/speech_quantization/data/librispeech_asr_other_test/other/test/0000.parquet" \
  --batch-size 8 \
  --device cuda \
  --language en \

# python3 eval_whisper.py \
#   --checkpoint /home/chieu.nguyen/Documents/speech_quantization/whisper_models/whisper-large-v3-en-AWQ-W4A16-G128-64 \
#   --parquet "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/test/test-*.parquet" \
#   --batch-size 16 \
#   --device cuda \
#   --language vi \
#   --max-samples 200 \