import argparse
import base64
import importlib
import json
import os
import statistics
import time
from io import BytesIO

import numpy as np
import soundfile as sf
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration


DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/"
    "validation-00000-of-00003.parquet"
)
DEFAULT_CHECKPOINT = "Qwen/Qwen2.5-Omni-7B"
DEFAULT_GPTQ_CHECKPOINT = (
    "/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/"
    "Qwen2.5-Omni-7B-W4A16-G128-256"
)


def _ensure_qwen25_omni_spk_dict(model_dir: str, repo_id: str = "Qwen/Qwen2.5-Omni-7B") -> None:
    """Full `Qwen2_5OmniForConditionalGeneration` (used by GPTQModel) requires `spk_dict.pt` in the model folder."""
    root = os.path.abspath(model_dir)
    target = os.path.join(root, "spk_dict.pt")
    if os.path.isfile(target):
        return
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id=repo_id, filename="spk_dict.pt", local_dir=root)


def _checkpoint_is_llmcompressor_pack_quant(checkpoint: str) -> bool:
    """True for local llmcompressor / compressed-tensors `pack-quantized` thinker exports."""
    root = os.path.abspath(checkpoint)
    if not os.path.isdir(root):
        return False
    cfg_path = os.path.join(root, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return False
    if qc.get("format") == "pack-quantized":
        return True
    for group in qc.get("config_groups", {}).values():
        if isinstance(group, dict) and group.get("format") == "pack-quantized":
            return True
    return False


def _load_model(args):
    """Return (model, loader_name) where `model` supports `.generate` and `.parameters()`."""
    if args.loader == "transformers":
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            args.checkpoint,
            device_map=args.device,
            torch_dtype="auto",
            trust_remote_code=True,
        ).eval()
        return model, "transformers"

    if args.loader == "gptqmodel":
        ckpt = args.checkpoint
        # GPTQModel builds full `Qwen2_5OmniForConditionalGeneration`; llmcompressor thinker
        # checkpoints use different keys + `pack-quantized`, which mis-loads and breaks
        # `CompressedLinear` at runtime (e.g. group_size validation). Use Transformers thinker.
        if _checkpoint_is_llmcompressor_pack_quant(ckpt):
            print(
                "[benchmark_qwen_omni] Checkpoint is llmcompressor `pack-quantized` / thinker layout; "
                "loading with Transformers thinker (GPTQModel full-Omni path is incompatible)."
            )
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                ckpt,
                device_map=args.device,
                torch_dtype="auto",
                trust_remote_code=True,
            ).eval()
            return model, "transformers"

        from gptqmodel import GPTQModel

        if os.path.isdir(os.path.abspath(ckpt)):
            _ensure_qwen25_omni_spk_dict(ckpt)
        gptq_model = GPTQModel.load(
            ckpt,
            device_map=args.device,
            trust_remote_code=True,
        )
        return gptq_model, "gptqmodel"

    raise ValueError(f"Unknown --loader {args.loader!r}")

SYSTEM_PROMPT = "You are a speech recognition model."
VI_PROMPT = "Transcribe the Vietnamese audio into text without any punctuation marks."
EN_PROMPT = "Transcribe the English audio into text without any punctuation marks."


def audio_to_base64(audio_obj):
    """
    Convert HF audio dict / AudioDecoder / path into base64 WAV data URI in-memory.
    No temporary audio files are created.
    """
    if isinstance(audio_obj, str):
        if audio_obj.startswith("data:audio"):
            return audio_obj
        with open(audio_obj, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:audio/wav;base64,{encoded}"

    if isinstance(audio_obj, dict):
        if "array" in audio_obj and "sampling_rate" in audio_obj:
            audio_array = audio_obj["array"]
            sampling_rate = int(audio_obj["sampling_rate"])
        elif "path" in audio_obj:
            return audio_to_base64(audio_obj["path"])
        else:
            raise ValueError(f"Unsupported audio dict keys: {audio_obj.keys()}")
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        audio_array = samples.data
        sampling_rate = int(samples.sample_rate)
        if isinstance(audio_array, torch.Tensor):
            audio_array = audio_array.detach().cpu().float().numpy()
    else:
        raise TypeError(f"Unsupported audio type: {type(audio_obj)}")

    audio_array = np.asarray(audio_array)
    if audio_array.ndim == 2 and audio_array.shape[0] <= 8:
        audio_array = audio_array.T

    buffer = BytesIO()
    sf.write(buffer, audio_array, sampling_rate, format="WAV")
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("utf-8")
    return f"data:audio/wav;base64,{encoded}"


def build_inputs(processor, audio_inputs, prompt, sys_prompt):
    process_mm_info = importlib.import_module("qwen_omni_utils").process_mm_info
    messages_batch = []
    text_batch = []

    for audio_input in audio_inputs:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "audio", "audio": audio_to_base64(audio_input)},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        messages_batch.append(messages)
        text_batch.append(
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )

    audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)
    return processor(
        text=text_batch,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=True,
    )


def percentile(values, q):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = int(round((q / 100.0) * (len(sorted_values) - 1)))
    return float(sorted_values[idx])


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen2.5-Omni on parquet audio.")
    parser.add_argument(
        "--loader",
        type=str,
        default="gptqmodel",
        choices=("transformers", "gptqmodel"),
        help=(
            "`transformers`: Qwen2_5OmniThinkerForConditionalGeneration (HF compressed-tensors / fp). "
            "`gptqmodel`: GPTQModel.load for native GPTQ Omni checkpoints; "
            "local `pack-quantized` thinker dirs are auto-loaded via Transformers (GPTQModel path incompatible)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "Model path or hub id. Default: "
            f"{DEFAULT_GPTQ_CHECKPOINT} when --loader gptqmodel, else {DEFAULT_CHECKPOINT}."
        ),
    )
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--language", type=str, default="vi", choices=["vi", "en"])
    parser.add_argument("--warmup-steps", type=int, default=1)
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = (
            DEFAULT_GPTQ_CHECKPOINT if args.loader == "gptqmodel" else DEFAULT_CHECKPOINT
        )

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    model, loader_name = _load_model(args)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"

    prompt = VI_PROMPT if args.language == "vi" else EN_PROMPT

    batch_latencies = []
    sample_latencies = []
    new_tokens_per_batch = []
    generated_texts = []
    peak_mem_gb = []
    measured_sample_count = 0

    num_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    for batch_idx in tqdm(range(num_batches), desc="Benchmark"):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(ds))
        batch_rows = [ds[i] for i in range(start, end)]
        audio_inputs = [row["audio"] for row in batch_rows]

        model_inputs = build_inputs(
            processor=processor,
            audio_inputs=audio_inputs,
            prompt=prompt,
            sys_prompt=SYSTEM_PROMPT,
        )
        model_device = next(model.parameters()).device
        model_dtype = next(model.parameters()).dtype
        model_inputs = model_inputs.to(model_device).to(model_dtype)

        is_warmup = batch_idx < args.warmup_steps
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            if loader_name == "gptqmodel":
                # GPTQModel wraps `Qwen2_5OmniForConditionalGeneration`: route text-only ASR to thinker,
                # pass thinker token cap explicitly (plain `max_new_tokens` is not forwarded as thinker cap).
                output_ids = model.generate(
                    **model_inputs,
                    use_audio_in_video=True,
                    generation_mode="text",
                    thinker_max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    thinker_do_sample=False,
                    eos_token_id=151645,
                )
            else:
                output_ids = model.generate(
                    **model_inputs,
                    use_audio_in_video=True,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=151645,
                )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        prompt_len = model_inputs.input_ids.shape[1]
        generated_only_ids = output_ids[:, prompt_len:]
        decoded = processor.batch_decode(
            generated_only_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        if not is_warmup:
            batch_size = len(batch_rows)
            measured_sample_count += batch_size
            batch_latencies.append(wall_s)
            sample_latencies.append(wall_s / batch_size)
            new_tokens_per_batch.append(int(generated_only_ids.shape[1] * batch_size))
            generated_texts.extend(decoded)

            if torch.cuda.is_available():
                peak_mem_gb.append(torch.cuda.max_memory_allocated() / (1024**3))

    effective_samples = measured_sample_count
    effective_batches = len(batch_latencies)
    total_time = sum(batch_latencies)
    total_tokens = sum(new_tokens_per_batch)

    print("\n=== Qwen2.5-Omni Benchmark ===")
    print(f"loader:              {loader_name}")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"parquet:             {args.parquet}")
    print(f"dataset_rows:        {len(ds)}")
    print(f"warmup_batches:      {args.warmup_steps}")
    print(f"measured_batches:    {effective_batches}")
    print(f"batch_size:          {args.batch_size}")
    print(f"max_new_tokens:      {args.max_new_tokens}")
    print(f"language:            {args.language}")

    if total_time > 0 and effective_batches > 0:
        print(f"total_measured_time: {total_time:.3f} s")
        print(f"avg_batch_latency:   {statistics.mean(batch_latencies):.3f} s")
        print(f"p50_batch_latency:   {percentile(batch_latencies, 50):.3f} s")
        print(f"p95_batch_latency:   {percentile(batch_latencies, 95):.3f} s")
        print(f"avg_sample_latency:  {statistics.mean(sample_latencies):.3f} s")
        print(f"requests_per_sec:    {effective_samples / total_time:.3f}")
        print(f"tokens_per_sec:      {total_tokens / total_time:.3f}")
    else:
        print("No measured batches. Increase --max-samples or reduce --warmup-steps.")

    if peak_mem_gb:
        print(f"avg_peak_mem:        {statistics.mean(peak_mem_gb):.3f} GB")
        print(f"max_peak_mem:        {max(peak_mem_gb):.3f} GB")

    if generated_texts:
        print("\nSample output:")
        print(generated_texts[0])


if __name__ == "__main__":
    main()
