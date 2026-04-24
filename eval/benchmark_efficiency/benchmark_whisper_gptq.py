"""
Benchmark Whisper **pack-quantized** checkpoints (`compressed-tensors` + `pack-quantized`)
via `GPTQModel.from_quantized`.

Uses the same parquet layout as `eval/benchmark_qwen_omni.py` (audio dict column),
timing / throughput metrics, and optional WER when `jiwer` is installed and a text
column exists.

Run:
  python eval/benchmark_whisper_gptq.py --checkpoint whisper_models/whisper-large-v3-W4A16-G128-256
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, WhisperProcessor

from gptqmodel.models.base import BaseQModel

_EVAL_DIR = Path(__file__).resolve().parent
if str(_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_EVAL_DIR))

_spec = importlib.util.spec_from_file_location(
    "benchmark_qwen_omni",
    _EVAL_DIR / "benchmark_qwen_omni.py",
)
_ref = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_ref)

percentile = _ref.percentile
DEFAULT_PARQUET = _ref.DEFAULT_PARQUET

DEFAULT_WHISPER_GPTQ = (
    "/home/chieu.nguyen/Documents/speech_quantization/whisper_models/"
    "whisper-large-v3-W4A16-G128-256"
)

# Whisper `generate(language=...)` expects full language names (see HF docs).
WHISPER_LANGUAGE = {
    "vi": "vietnamese",
    "en": "english",
}


def _apply_pack_quant_gptq_patches() -> None:
    import gptqmodel.quantization.config as qc

    if getattr(qc._normalize_format, "_gptq_hf_ct_pack_quant_patch", False):
        return

    _orig_f = qc._normalize_format
    _orig_m = qc._normalize_quant_method

    def _normalize_format_hf(v):
        if isinstance(v, str):
            sl = v.lower()
            if sl == "pack-quantized":
                return qc.FORMAT.GPTQ
            t = v.strip()
            if t and all(c.isdigit() or c == "." for c in t):
                return qc.FORMAT.GPTQ
        return _orig_f(v)

    def _normalize_method_hf(v):
        if isinstance(v, str) and v.lower() == "compressed-tensors":
            return qc.METHOD.GPTQ
        return _orig_m(v)

    _normalize_format_hf._gptq_hf_ct_pack_quant_patch = True  # type: ignore[attr-defined]
    qc._normalize_format = _normalize_format_hf
    qc._normalize_quant_method = _normalize_method_hf


class WhisperForConditionalGenerationGPTQ(BaseQModel):
    """GPTQModel layout for HF Whisper + llmcompressor `pack-quantized` Linear layers."""

    loader = AutoModelForSpeechSeq2Seq
    lm_head = "proj_out"
    pre_lm_head_norm_module = "model.decoder.layer_norm"
    module_tree = [
        "model",
        "decoder",
        "layers",
        "#",
        {
            "self_attn_layer_norm": ("self_attn_layer_norm:!",),
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
            "encoder_attn_layer_norm": ("encoder_attn_layer_norm:!",),
            "encoder_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
            "final_layer_norm": ("final_layer_norm:!",),
            "fc1": ("fc1",),
            "fc2": ("fc2",),
        },
    ]

    @classmethod
    def extract_layers_node(cls):
        # Encoder + decoder stacks are both quantized; default `get_base_modules` would
        # treat the sibling (`model.encoder` vs `model.decoder`) as non-quant "base"
        # prefixes and drop all encoder linears — override `get_base_modules` below.
        return ["model.encoder.layers", "model.decoder.layers"]

    @classmethod
    def get_base_modules(cls, model):
        return [
            "model.encoder.conv1",
            "model.encoder.conv2",
            "model.encoder.embed_positions",
            "model.decoder.embed_tokens",
            "model.decoder.embed_positions",
            "model.decoder.layer_norm",
        ]


def _register_whisper_gptq() -> None:
    from gptqmodel.models.auto import MODEL_MAP, SUPPORTED_MODELS

    MODEL_MAP["whisper"] = WhisperForConditionalGenerationGPTQ
    if "whisper" not in SUPPORTED_MODELS:
        SUPPORTED_MODELS.append("whisper")


def load_whisper_gptq(
    checkpoint: str,
    *,
    device_map: dict[str, str] | None = None,
    dtype: torch.dtype = torch.float16,
    attn_implementation: str = "sdpa",
):
    _apply_pack_quant_gptq_patches()
    _register_whisper_gptq()
    from gptqmodel import GPTQModel

    dm = device_map if device_map is not None else {"": "cuda" if torch.cuda.is_available() else "cpu"}
    return GPTQModel.from_quantized(
        checkpoint,
        device_map=dm,
        dtype=dtype,
        attn_implementation=attn_implementation,
        trust_remote_code=True,
    )


def _model_device_dtype(model) -> tuple[torch.device, torch.dtype]:
    inner = model.model if hasattr(model, "model") else model
    p = next(inner.parameters(), None)
    if p is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float16
    return p.device, p.dtype


def _pick_text_column(ds) -> str | None:
    for col in ("text", "sentence", "transcript", "normalized_text"):
        if col in ds.column_names:
            return col
    return None


def _maybe_wer(refs: list[str], hyps: list[str]) -> float | None:
    try:
        from jiwer import wer
    except ImportError:
        return None
    if not refs or not hyps:
        return None
    return float(wer(refs, hyps))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark pack-quantized Whisper (GPTQModel.from_quantized)."
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_WHISPER_GPTQ)
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--language",
        type=str,
        default="vi",
        help="Short code mapped to Whisper `language=` (vi -> vietnamese, en -> english).",
    )
    parser.add_argument("--task", type=str, default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--compute-wer", action="store_true", help="Compute WER if jiwer is installed.")
    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    whisper_lang = WHISPER_LANGUAGE.get(args.language, args.language)

    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    text_col = _pick_text_column(ds) if args.compute_wer else None
    if args.compute_wer and text_col is None:
        print("[benchmark_whisper_gptq] --compute-wer set but no text column found; skipping WER.")

    model = load_whisper_gptq(args.checkpoint)
    processor = WhisperProcessor.from_pretrained(args.checkpoint)
    model_dev, model_dtype = _model_device_dtype(model)

    batch_latencies: list[float] = []
    sample_latencies: list[float] = []
    new_tokens_per_batch: list[int] = []
    decoded_texts: list[str] = []
    refs_for_wer: list[str] = []
    peak_mem_gb: list[float] = []
    measured_sample_count = 0

    num_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    for batch_idx in tqdm(range(num_batches), desc="Benchmark Whisper GPTQ"):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(ds))
        batch_rows = [ds[i] for i in range(start, end)]
        audio_inputs = [row["audio"] for row in batch_rows]

        arrays = [a["array"] for a in audio_inputs]
        srs = [int(a["sampling_rate"]) for a in audio_inputs]
        if len(set(srs)) != 1:
            raise ValueError(
                "Mixed sampling rates in one batch are not supported; use --batch-size 1 "
                f"or resample audio (got rates {srs})."
            )
        sampling_rate = srs[0]

        inputs = processor(
            arrays,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(model_dev).to(model_dtype)

        is_warmup = batch_idx < args.warmup_steps
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            # GPTQModel wrapper forwards `inputs=` unconditionally in one code path,
            # which conflicts with Whisper generation kwargs (`multiple values for inputs`).
            # Use the wrapped HF model directly for generation.
            gen_model = model.model if hasattr(model, "model") else model
            output_ids = gen_model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                task=args.task,
                language=whisper_lang,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        texts = processor.tokenizer.batch_decode(output_ids, skip_special_tokens=True)

        if not is_warmup:
            bs = len(batch_rows)
            measured_sample_count += bs
            batch_latencies.append(wall_s)
            sample_latencies.append(wall_s / bs)
            new_tokens_per_batch.append(int(output_ids.shape[1] * bs))
            decoded_texts.extend(texts)
            if text_col is not None:
                refs_for_wer.extend(str(row[text_col]) for row in batch_rows)

            if torch.cuda.is_available():
                peak_mem_gb.append(torch.cuda.max_memory_allocated() / (1024**3))

    effective_samples = measured_sample_count
    effective_batches = len(batch_latencies)
    total_time = sum(batch_latencies)
    total_tokens = sum(new_tokens_per_batch)

    print("\n=== Whisper GPTQ (pack-quantized) ===")
    print(f"loader:              gptqmodel.from_quantized + whisper MODEL_MAP")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"parquet:             {args.parquet}")
    print(f"dataset_rows:        {len(ds)}")
    print(f"warmup_batches:      {args.warmup_steps}")
    print(f"measured_batches:    {effective_batches}")
    print(f"batch_size:          {args.batch_size}")
    print(f"max_new_tokens:      {args.max_new_tokens}")
    print(f"language (Whisper):  {whisper_lang}")
    print(f"task:                {args.task}")

    if total_time > 0 and effective_batches > 0:
        print(f"total_measured_time: {total_time:.3f} s")
        print(f"avg_batch_latency:   {statistics.mean(batch_latencies):.3f} s")
        print(f"p50_batch_latency:   {percentile(batch_latencies, 50):.3f} s")
        print(f"p95_batch_latency:   {percentile(batch_latencies, 95):.3f} s")
        print(f"avg_sample_latency:  {statistics.mean(sample_latencies):.3f} s")
        print(f"requests_per_sec:    {effective_samples / total_time:.3f}")
        print(
            "tokens_per_sec:      "
            f"{total_tokens / total_time:.3f}  (total output positions incl. prefix; use batch_size=1 for clarity)"
        )
    else:
        print("No measured batches. Increase --max-samples or reduce --warmup-steps.")

    if peak_mem_gb:
        print(f"avg_peak_mem:        {statistics.mean(peak_mem_gb):.3f} GB")
        print(f"max_peak_mem:        {max(peak_mem_gb):.3f} GB")

    if args.compute_wer and text_col and decoded_texts and refs_for_wer:
        w = _maybe_wer(refs_for_wer, decoded_texts)
        if w is not None:
            print(f"WER ({text_col}):     {w:.4f}")
        else:
            print("WER:                 (install jiwer: pip install jiwer)")

    if decoded_texts:
        print("\nSample output:")
        print(decoded_texts[0])


if __name__ == "__main__":
    main()
