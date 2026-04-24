# python3 benchmark_qwen_omni.py \
#   --checkpoint /home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-W4A16-G128-128 \
#   --batch-size 1 \
#   --max-samples 64 \
#   --device cuda \
#   --language vi \

python3 benchmark_qwen_omni_gptq.py --checkpoint /home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-gptq-FP8_DYNAMIC-G128-256-en_thinker