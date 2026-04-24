# Speech Quantization

This repository contains scripts and evaluation workflows for quantizing speech and multimodal speech models (for example, Whisper and Qwen2.5-Omni), then benchmarking both quality and efficiency.

## Environment setup

```bash
uv venv speech_quantization --python=3.12
source speech_quantization/bin/activate
```

Install `lmms-eval` in editable mode:

```bash
cd lmms-eval
uv pip install -e ".[all]"
cd ..
```

Install required packages:

```bash
uv pip install llmcompressor
uv pip install vllm==0.19.0
```

## FlashAttention installation

Install FlashAttention:

```bash
uv pip install flash-attn --no-build-isolation
```

If you hit CUDA-related issues, install a local CUDA toolkit first:

```bash
mkdir -p "$HOME/cuda"
cd "$HOME/cuda"
wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
bash cuda_12.1.1_530.30.02_linux.run --silent --toolkit --installpath="$HOME/cuda/cuda-12.1"
export CUDA_HOME="$HOME/cuda/cuda-12.1"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
```

Then retry:

```bash
uv pip install flash-attn --no-build-isolation
```

## Optional dependencies (efficiency benchmark)

If you want to run efficiency benchmarks with GPTQ/AWQ baselines:

```bash
uv pip install gptqmodel==2.0.0
uv pip install accelerate
uv pip install autoawq==0.2.9
```

## Download calibration data

- English: [lmms-lab/librispeech](https://huggingface.co/datasets/lmms-lab/librispeech)
- Vietnamese: [doof-ferb/LSVSC](https://huggingface.co/datasets/doof-ferb/LSVSC)

## Run quantization

From the repository root:

```bash
bash scripts/run_quantize_whisper.sh
bash scripts/run_quantize_qwen_omni.sh
```

## Run evaluation

Evaluate WER/accuracy:

```bash
bash eval/eval.sh
```

Or run `lmms-eval`:

```bash
bash eval/lmms_eval.sh
```

## Run efficiency benchmark

```bash
bash eval/benchmark_efficiency/benchmark.sh
```

