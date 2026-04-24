"""
Benchmark Qwen2.5-Omni **thinker** checkpoints quantized with HF compressed-tensors
(`pack-quantized` + `weight_packed` / `weight_scale`) via GPTQModel.from_quantized.

Same parquet / prompts / metrics as `eval/benchmark_qwen_omni.py`, but uses the
loader setup from `scripts/low_VRAM_gptq.py` (config unwrap, quant parser patches,
MODEL_MAP override).

Run from repo root:
  python eval/benchmark_qwen_omni_gptq.py --checkpoint .../Qwen2.5-Omni-7B-W4A16-G128-256

Or from `eval/`:
  python benchmark_qwen_omni_gptq.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import statistics
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniConfig,
    Qwen2_5OmniVisionEncoderConfig,
)

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

# Reuse dataset I/O and metrics from the reference benchmark (same file dir).
_spec = importlib.util.spec_from_file_location(
    "benchmark_qwen_omni",
    _EVAL_DIR / "benchmark_qwen_omni.py",
)
_ref = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_ref)

build_inputs = _ref.build_inputs
percentile = _ref.percentile
DEFAULT_PARQUET = _ref.DEFAULT_PARQUET
DEFAULT_GPTQ_CHECKPOINT = _ref.DEFAULT_GPTQ_CHECKPOINT
SYSTEM_PROMPT = _ref.SYSTEM_PROMPT
VI_PROMPT = _ref.VI_PROMPT
EN_PROMPT = _ref.EN_PROMPT


def _apply_pack_quant_gptq_patches() -> None:
    import gptqmodel.quantization.config as qc

    if getattr(qc._normalize_format, "_gptq_omni_pack_quant_patch", False):
        return

    _orig_f = qc._normalize_format
    _orig_m = qc._normalize_quant_method

    def _normalize_format_hf(v):
        if isinstance(v, str):
            sl = v.lower()
            if sl == "pack-quantized":
                return qc.FORMAT.GPTQ
            # HF compressed-tensors FP8 checkpoints may use this label.
            if sl == "float-quantized":
                return qc.FORMAT.GPTQ
            t = v.strip()
            if t and all(c.isdigit() or c == "." for c in t):
                return qc.FORMAT.GPTQ
        return _orig_f(v)

    def _normalize_method_hf(v):
        if isinstance(v, str) and v.lower() == "compressed-tensors":
            return qc.METHOD.GPTQ
        return _orig_m(v)

    _normalize_format_hf._gptq_omni_pack_quant_patch = True  # type: ignore[attr-defined]
    qc._normalize_format = _normalize_format_hf
    qc._normalize_quant_method = _normalize_method_hf


class Qwen2_5OmniThinkerForConditionalGenerationFromOmniRoot(
    Qwen2_5OmniThinkerForConditionalGeneration
):
    @classmethod
    def _unwrap_thinker_config(cls, config):
        if config is None or not isinstance(config, Qwen2_5OmniConfig):
            return config
        thinker_cfg = config.thinker_config
        root_vision = getattr(config, "vision_config", None)
        if isinstance(root_vision, dict):
            json_h = root_vision.get("hidden_size")
            if json_h is not None and json_h != getattr(thinker_cfg.vision_config, "hidden_size", None):
                thinker_cfg.vision_config = Qwen2_5OmniVisionEncoderConfig(**root_vision)
        for _tok in ("vision_start_token_id", "vision_end_token_id", "vision_token_id"):
            if hasattr(config, _tok):
                setattr(thinker_cfg, _tok, getattr(config, _tok))
        root_text = getattr(config, "text_config", None)
        if isinstance(root_text, dict):
            rs = root_text.get("rope_scaling") or {}
            mrope = rs.get("mrope_section")
            if mrope is not None:
                txt = thinker_cfg.text_config
                rp = dict(txt.rope_parameters or {})
                rp["mrope_section"] = mrope
                txt.rope_parameters = rp
                if isinstance(getattr(txt, "rope_scaling", None), dict):
                    rs2 = dict(txt.rope_scaling)
                    rs2["mrope_section"] = mrope
                    txt.rope_scaling = rs2
        return thinker_cfg

    @classmethod
    def from_config(cls, config, **kwargs):
        cfg = cls._unwrap_thinker_config(config)
        kwargs.pop("trust_remote_code", None)
        return cls._from_config(cfg, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, **kwargs):
        config = cls._unwrap_thinker_config(config)
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, config=config, **kwargs)


def _register_thinker_gptq_model_map() -> None:
    from gptqmodel.models.auto import MODEL_MAP, SUPPORTED_MODELS
    from gptqmodel.models.base import BaseQModel
    from gptqmodel.models._const import CPU
    from gptqmodel.utils.model import move_to

    class Qwen25OmniThinkerGPTQ(BaseQModel):
        loader = Qwen2_5OmniThinkerForConditionalGenerationFromOmniRoot
        base_modules = [
            "model.embed_tokens",
            "model.norm",
            "token2wav",
            "audio_tower",
            "model.rotary_emb",
            "visual",
        ]
        pre_lm_head_norm_module = "model.norm"
        require_monkeypatch = False
        module_tree = [
            "model",
            "layers",
            "#",
            {
                "input_layernorm": ("input_layernorm:!",),
                "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
                "post_attention_layernorm": ("post_attention_layernorm:!",),
                "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
            },
        ]
        layers_node = "model.layers"
        layer_type = "Qwen2_5OmniDecoderLayer"
        layer_modules = [
            ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
            ["self_attn.o_proj"],
            ["mlp.up_proj", "mlp.gate_proj"],
            ["mlp.down_proj"],
        ]

        def pre_quantize_generate_hook_start(self):
            self.visual = move_to(self.visual, device=self.quantize_config.device)
            self.audio_tower = move_to(self.audio_tower, device=self.quantize_config.device)

        def pre_quantize_generate_hook_end(self):
            self.visual = move_to(self.visual, device=CPU)
            self.audio_tower = move_to(self.audio_tower, device=CPU)

        def preprocess_dataset(self, sample):
            return sample

    MODEL_MAP["qwen2_5_omni"] = Qwen25OmniThinkerGPTQ
    if "qwen2_5_omni" not in SUPPORTED_MODELS:
        SUPPORTED_MODELS.append("qwen2_5_omni")


def _default_device_map_low_vram() -> dict[str, str]:
    return {
        "model": "cuda",
        "lm_head": "cuda",
        "visual": "cpu",
        "audio_tower": "cuda",
    }


def load_gptq_pack_quant_thinker(
    checkpoint: str,
    *,
    device_map: dict[str, str] | None = None,
    dtype: torch.dtype = torch.float16,
    attn_implementation: str = "sdpa",
):
    """Load quantized thinker via GPTQModel.from_quantized (compressed-tensors pack layout)."""
    _apply_pack_quant_gptq_patches()
    _register_thinker_gptq_model_map()
    from gptqmodel import GPTQModel

    dm = device_map if device_map is not None else _default_device_map_low_vram()
    return GPTQModel.from_quantized(
        checkpoint,
        device_map=dm,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    )


def _model_device_dtype(model) -> tuple[torch.device, torch.dtype]:
    """Resolve device/dtype for moving batch tensors (handles GPTQModel wrapper)."""
    inner = model.model if hasattr(model, "model") else model
    p = next(inner.parameters(), None)
    if p is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float16
    return p.device, p.dtype


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark pack-quantized Qwen2.5-Omni thinker (GPTQModel.from_quantized)."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=DEFAULT_GPTQ_CHECKPOINT,
        help="Local directory with config.json + quantized safetensors.",
    )
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--device-layout",
        type=str,
        default="low_vram",
        choices=("low_vram", "cuda_all"),
        help="low_vram: text on GPU, vision+audio on CPU (matches scripts/low_VRAM_gptq.py). "
        "cuda_all: single entry device_map for all modules (may OOM).",
    )
    parser.add_argument("--language", type=str, default="vi", choices=["vi", "en"])
    parser.add_argument("--warmup-steps", type=int, default=1)
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    device_map = (
        _default_device_map_low_vram()
        if args.device_layout == "low_vram"
        else {"": "cuda" if torch.cuda.is_available() else "cpu"}
    )

    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    model = load_gptq_pack_quant_thinker(args.checkpoint, device_map=device_map)
    processor = Qwen2_5OmniProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"

    prompt = VI_PROMPT if args.language == "vi" else EN_PROMPT
    model_dev, model_dtype = _model_device_dtype(model)

    batch_latencies: list[float] = []
    sample_latencies: list[float] = []
    new_tokens_per_batch: list[int] = []
    generated_texts: list[str] = []
    peak_mem_gb: list[float] = []
    measured_sample_count = 0

    num_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    for batch_idx in tqdm(range(num_batches), desc="Benchmark GPTQ thinker"):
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
        model_inputs = model_inputs.to(model_dev).to(model_dtype)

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

    print("\n=== Qwen2.5-Omni GPTQ (thinker, pack-quantized) ===")
    print(f"loader:              gptqmodel.from_quantized + thinker MODEL_MAP")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"device_layout:       {args.device_layout}")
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
