import argparse
import base64
import importlib
import importlib.util
import json
import os
import statistics
import sys
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch
from accelerate.big_modeling import init_empty_weights, load_checkpoint_and_dispatch
from awq.models import base as awq_base
from awq.models.base import BaseAWQForCausalLM
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoConfig,
    PretrainedConfig,
)
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniThinkerConfig,
)


DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/"
    "validation-00000-of-00003.parquet"
)
DEFAULT_AWQ_CHECKPOINT = (
    "/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/"
    "Qwen2.5-Omni-7B-awq-W4A16-G128-256"
)

SYSTEM_PROMPT = "You are a speech recognition model."
VI_PROMPT = "Transcribe the Vietnamese audio into text without any punctuation marks."
EN_PROMPT = "Transcribe the English audio into text without any punctuation marks."
DEFAULT_LOW_VRAM_DEVICE_MAP = {
    "model": "cuda",
    "lm_head": "cuda",
    "visual": "cpu",
    "audio_tower": "cpu",
}


def replace_transformers_module() -> None:
    original_mod_name = "transformers.models.qwen2_5_omni.modeling_qwen2_5_omni"
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    new_mod_path = scripts_dir / "modeling_qwen2_5_omni_low_VRAM_mode.py"

    if original_mod_name in sys.modules:
        del sys.modules[original_mod_name]

    spec = importlib.util.spec_from_file_location(original_mod_name, str(new_mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load patched modeling file from {new_mod_path}")
    new_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(new_mod)
    sys.modules[original_mod_name] = new_mod


def patch_autoconfig_for_qwen_omni_thinker() -> None:
    original_from_pretrained = AutoConfig.from_pretrained

    def _patched_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        try:
            return original_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        except ValueError as exc:
            if "qwen2_5_omni_thinker" not in str(exc):
                raise

            config_dict, _ = PretrainedConfig.get_config_dict(
                pretrained_model_name_or_path, **kwargs
            )
            if config_dict.get("model_type") != "qwen2_5_omni_thinker":
                raise

            config = Qwen2_5OmniThinkerConfig.from_dict(config_dict)
            if isinstance(getattr(config, "text_config", None), dict):
                config.text_config = SimpleNamespace(**config.text_config)

            thinker_cfg = getattr(config, "thinker_config", None)
            if thinker_cfg is not None and not hasattr(thinker_cfg, "pad_token_id"):
                fallback_pad = getattr(config, "pad_token_id", None)
                if fallback_pad is None:
                    fallback_pad = getattr(
                        getattr(config, "text_config", None), "pad_token_id", None
                    )
                setattr(thinker_cfg, "pad_token_id", fallback_pad)
            return config

    AutoConfig.from_pretrained = _patched_from_pretrained


def patch_awq_model_type_mapping() -> None:
    awq_base.TRANSFORMERS_AUTO_MAPPING_DICT["qwen2_5_omni_thinker"] = "AutoModelForCausalLM"


def patch_awq_unknown_kernel_version() -> None:
    original_load_quantized_modules = BaseAWQForCausalLM._load_quantized_modules
    supported_versions = {"marlin", "gemm", "gemv", "gemv_fast"}

    def _patched_load_quantized_modules(
        self, model, quant_config, version, use_exllama, use_exllama_v2, use_ipex=False
    ):
        resolved_version = version
        if (
            not use_ipex
            and not use_exllama
            and not use_exllama_v2
            and version not in supported_versions
        ):
            resolved_version = "gemm"
        return original_load_quantized_modules(
            self, model, quant_config, resolved_version, use_exllama, use_exllama_v2, use_ipex
        )

    BaseAWQForCausalLM._load_quantized_modules = _patched_load_quantized_modules


def patch_awq_quant_config_from_compressed_tensors() -> None:
    original_load_config = BaseAWQForCausalLM._load_config

    def _patched_load_config(
        self,
        model_path,
        model_filename,
        safetensors=True,
        trust_remote_code=True,
        max_seq_len=4096,
        download_kwargs=None,
        **config_kwargs,
    ):
        model_weights_path, config, quant_config = original_load_config(
            self,
            model_path,
            model_filename,
            safetensors=safetensors,
            trust_remote_code=trust_remote_code,
            max_seq_len=max_seq_len,
            download_kwargs=download_kwargs,
            **config_kwargs,
        )

        if quant_config.w_bit is None or quant_config.q_group_size is None:
            cfg_path = os.path.join(model_path, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    raw_cfg = json.load(f)
                qcfg = raw_cfg.get("quantization_config", {}) or {}
                group_0 = ((qcfg.get("config_groups") or {}).get("group_0") or {})
                weights = group_0.get("weights") or {}
                bits = weights.get("num_bits")
                group_size = weights.get("group_size")
                symmetric = weights.get("symmetric")
                if bits is not None:
                    quant_config.w_bit = bits
                if group_size is not None:
                    quant_config.q_group_size = group_size
                if symmetric is not None:
                    quant_config.zero_point = not bool(symmetric)

        if not quant_config.version:
            quant_config.version = "gemm"

        return model_weights_path, config, quant_config

    BaseAWQForCausalLM._load_config = _patched_load_config


replace_transformers_module()
patch_autoconfig_for_qwen_omni_thinker()
patch_awq_model_type_mapping()
patch_awq_unknown_kernel_version()
patch_awq_quant_config_from_compressed_tensors()
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration


class Qwen2_5_OmniAWQForConditionalGeneration(BaseAWQForCausalLM):
    layer_type = "Qwen2_5OmniDecoderLayer"
    max_seq_len_key = "max_position_embeddings"
    modules_to_not_convert = ["visual"]

    @staticmethod
    def get_model_layers(model: "Qwen2_5OmniThinkerForConditionalGeneration"):
        return model.model.layers

    @staticmethod
    def get_act_for_scaling(module: "Qwen2_5OmniThinkerForConditionalGeneration"):
        return dict(is_scalable=False)

    @staticmethod
    def move_embed(model: "Qwen2_5OmniThinkerForConditionalGeneration", device: str):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.visual = model.visual.to(device)
        model.audio_tower = model.audio_tower.to(device)
        model.visual.rotary_pos_emb = model.visual.rotary_pos_emb.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
        for layer in model.model.layers:
            layer.self_attn.rotary_emb = layer.self_attn.rotary_emb.to(device)

    @staticmethod
    def get_layers_for_scaling(module, input_feat, module_kwargs):
        layers = []
        layers.append(
            dict(
                prev_op=module.input_layernorm,
                layers=[module.self_attn.q_proj, module.self_attn.k_proj, module.self_attn.v_proj],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )

        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            layers.append(
                dict(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat["self_attn.o_proj"],
                )
            )

        layers.append(
            dict(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )
        layers.append(
            dict(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )
        return layers

    @classmethod
    def from_quantized(
        cls,
        model_path,
        model_type,
        model_filename="",
        max_new_tokens=None,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        safetensors=True,
        fuse_layers=True,
        use_exllama=False,
        use_exllama_v2=False,
        use_ipex=False,
        device_map="balanced",
        max_memory=None,
        offload_folder=None,
        download_kwargs=None,
        **config_kwargs,
    ):
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                index_data = json.load(f)
            weight_map = index_data.get("weight_map", {}) or {}
            has_packed_weights = any("weight_packed" in key for key in weight_map.keys())
            has_awq_qweight = any("qweight" in key for key in weight_map.keys())
            print(has_awq_qweight)
            print('-'*100)
            if has_packed_weights and not has_awq_qweight:
                model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    model_path,
                    device_map=device_map,
                    # attn_implementation="eager",
                    torch_dtype=torch_dtype,
                    trust_remote_code=trust_remote_code,
                    **config_kwargs,
                )
                model.eval()
                return cls(
                    model,
                    model_type,
                    is_quantized=True,
                    config=model.config,
                    quant_config=None,
                    processor=None,
                )

        model_weights_path, config, quant_config = cls._load_config(
            cls,
            model_path,
            model_filename,
            safetensors,
            trust_remote_code,
            max_seq_len=max_new_tokens,
            download_kwargs=download_kwargs,
            **config_kwargs,
        )

        if hasattr(config, "_attn_implementation"):
            config._attn_implementation = "eager"
        with init_empty_weights():
            model = Qwen2_5OmniThinkerForConditionalGeneration._from_config(
                config=config,
                torch_dtype=torch_dtype,
            )

        cls._load_quantized_modules(
            cls,
            model,
            quant_config,
            quant_config.version,
            use_exllama=use_exllama,
            use_exllama_v2=use_exllama_v2,
            use_ipex=use_ipex,
        )
        model.tie_weights()

        load_checkpoint_and_dispatch(
            model,
            checkpoint=model_weights_path,
            device_map=device_map,
            max_memory=max_memory,
            no_split_module_classes=[cls.layer_type],
            offload_folder=offload_folder,
            dtype=torch_dtype,
        )
        model.eval()
        return cls(
            model,
            model_type,
            is_quantized=True,
            config=config,
            quant_config=quant_config,
            processor=None,
        )


def audio_to_base64(audio_obj):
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


def _to_device_dtype(batch, target_device: str, target_dtype: torch.dtype):
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            if value.dtype.is_floating_point:
                moved[key] = value.to(device=target_device, dtype=target_dtype)
            else:
                moved[key] = value.to(device=target_device)
        else:
            moved[key] = value
    return moved


def _pick_runtime_device_dtype(model):
    first_dtype = None
    for param in model.parameters():
        if first_dtype is None:
            first_dtype = param.dtype
        if param.device.type != "meta":
            return param.device, param.dtype
    fallback_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fallback_dtype = first_dtype if first_dtype is not None else torch.float16
    return fallback_device, fallback_dtype


def _ensure_concrete_generation_tokens(model, processor):
    eos_id = getattr(processor.tokenizer, "eos_token_id", None)
    pad_id = getattr(processor.tokenizer, "pad_token_id", None)
    if eos_id is None:
        eos_id = 151645
    if pad_id is None:
        pad_id = eos_id

    model.generation_config.eos_token_id = int(eos_id)
    model.generation_config.pad_token_id = int(pad_id)
    if hasattr(model.config, "eos_token_id"):
        model.config.eos_token_id = int(eos_id)
    if hasattr(model.config, "pad_token_id"):
        model.config.pad_token_id = int(pad_id)


def _load_awq_model(args):
    device_map = _resolve_device_map(args.device_map)
    model = Qwen2_5_OmniAWQForConditionalGeneration.from_quantized(
        args.checkpoint,
        model_type="qwen2_5_omni_thinker",
        device_map=device_map,
        torch_dtype=torch.float16,
    )
    return model.model if hasattr(model, "model") else model


def _resolve_device_map(device_map_arg: str):
    lowered = device_map_arg.strip().lower()
    if lowered in {"low_vram", "low-vram"}:
        return dict(DEFAULT_LOW_VRAM_DEVICE_MAP)
    if lowered.startswith("{"):
        return json.loads(device_map_arg)
    return device_map_arg


def main():
    parser = argparse.ArgumentParser(description="Benchmark Qwen2.5-Omni AWQ on parquet audio.")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_AWQ_CHECKPOINT)
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--language", type=str, default="vi", choices=["vi", "en"])
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument(
        "--device-map",
        type=str,
        default="low_vram",
        help=(
            "Device map preset/string/JSON. Use `low_vram` (default) to keep visual/audio_tower on CPU, "
            "or pass `cuda` / `balanced` / JSON dict string."
        ),
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    model = _load_awq_model(args)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    _ensure_concrete_generation_tokens(model, processor)
    prompt = VI_PROMPT if args.language == "vi" else EN_PROMPT

    batch_latencies = []
    sample_latencies = []
    new_tokens_per_batch = []
    generated_texts = []
    peak_mem_gb = []
    measured_sample_count = 0

    model_device, model_dtype = _pick_runtime_device_dtype(model)

    num_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    for batch_idx in tqdm(range(num_batches), desc="Benchmark AWQ"):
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
        model_inputs = _to_device_dtype(model_inputs, str(model_device), model_dtype)

        is_warmup = batch_idx < args.warmup_steps
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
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

        prompt_len = model_inputs["input_ids"].shape[1]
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

    print("\n=== Qwen2.5-Omni AWQ Benchmark ===")
    print("loader:              autoawq (custom qwen omni thinker)")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"parquet:             {args.parquet}")
    print(f"dataset_rows:        {len(ds)}")
    print(f"warmup_batches:      {args.warmup_steps}")
    print(f"measured_batches:    {effective_batches}")
    print(f"batch_size:          {args.batch_size}")
    print(f"max_new_tokens:      {args.max_new_tokens}")
    print(f"language:            {args.language}")
    print(f"device_map:          {args.device_map}")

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
