#!/usr/bin/env bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn

qwen_omni_model_name=(/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-gptq-FP8_DYNAMIC-G128-256-en)

# For Qwen2.5-Omni
for model in "${qwen_omni_model_name[@]}"; do
    lmms-eval \
        --model qwen2_5_omni \
        --model_args "pretrained=${model}" \
        --gen_kwargs "max_new_tokens=128" \
        --batch_size 1 \
        --output_path "output/${model}/results_voicebench" \
        --tasks voicebench \
        --log_samples \
        # --limit 1
done

# # For Whisper

# whisper_model_name=("/home/chieu.nguyen/Documents/speech_quantization/whisper_models/whisper_large_v3_RTN")

# for model in "${whisper_model_name[@]}"; do
#     lmms-eval \
#         --model whisper \
#         --model_args "pretrained=${model}" \
#         --gen_kwargs "max_new_tokens=128" \
#         --batch_size 16 \
#         --output_path "output/${model}/results_voicebench" \
#         --tasks voicebench \
#         --log_samples \
#         # --limit 1
# done