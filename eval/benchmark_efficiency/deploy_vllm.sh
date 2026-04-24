vllm serve openai/whisper-large-v3 \
        --host 0.0.0.0 \
        --port 8001 \
        --tensor-parallel-size 1 \
        --max-model-len 448 \
        --max-num-seqs 128 \
        --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_record_shapes": true, "torch_profiler_with_flops": true}'

# vllm serve openai/whisper-large-v3 \
#         --host 0.0.0.0 \
#         --port 8001 \
#         --tensor-parallel-size 1 \
#         --max-model-len 448 \
#         --max-num-seqs 128 \
#         --gpu-memory-utilization 0.7 \
#         --profiler-config '{"profiler": "torch", "torch_profiler_dir": "./vllm_profile", "torch_profiler_record_shapes": true, "torch_profiler_with_flops": true}'