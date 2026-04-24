"""
Benchmark Whisper checkpoints produced by `scripts/quantize_whisper_awq.py`
(llmcompressor AWQ + `save_compressed=True`).

Those artifacts use `compressed-tensors` / `pack-quantized` weights (same layout as
`benchmark_whisper_gptq.py`), so inference uses `GPTQModel.from_quantized` with the
registered Whisper layout — not AutoAWQ `from_quantized` (native AWQ qweight tensors).

Run (from this directory):
  python benchmark_whisper_awq.py \\
    --checkpoint /path/to/whisper-large-v3-vi-AWQ-W4A16-G128-64
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, WhisperProcessor

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from benchmark_whisper_gptq import load_whisper_gptq

DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/"
    "validation-00000-of-00003.parquet"
)
DEFAULT_WHISPER_AWQ = (
    "/home/chieu.nguyen/Documents/speech_quantization/whisper_models/"
    "whisper-large-v3-vi-AWQ-W4A16-G128-64"
)

WHISPER_LANGUAGE = {
    "vi": "vietnamese",
    "en": "english",
}


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = int(round((q / 100.0) * (len(sorted_values) - 1)))
    return float(sorted_values[idx])


def _resolve_device_map(device_arg: str) -> dict[str, str] | str:
    s = device_arg.strip()
    if s.startswith("{"):
        return json.loads(s)
    return {"": s}


def _load_model(args: argparse.Namespace):
    if args.loader == "gptqmodel":
        device_map = _resolve_device_map(args.device)
        return load_whisper_gptq(
            args.checkpoint,
            device_map=device_map,
            dtype=torch.float16,
            attn_implementation=args.attn_implementation,
        )

    if args.loader == "transformers":
        dm = args.device
        if dm.strip().startswith("{"):
            dm = json.loads(dm.strip())
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.checkpoint,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=dm,
            trust_remote_code=True,
        ).eval()
        return model

    raise ValueError(f"Unknown --loader {args.loader!r}")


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
        description="Benchmark llmcompressor AWQ Whisper (pack-quantized) on parquet audio."
    )
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_WHISPER_AWQ)
    parser.add_argument("--parquet", type=str, default=DEFAULT_PARQUET)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--language",
        type=str,
        default="vi",
        choices=["vi", "en"],
        help="Short code mapped to Whisper `language=` (vi -> vietnamese, en -> english).",
    )
    parser.add_argument("--task", type=str, default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument(
        "--loader",
        type=str,
        default="gptqmodel",
        choices=("gptqmodel", "transformers"),
        help=(
            "`gptqmodel`: GPTQModel.from_quantized (default; matches pack-quantized AWQ/GPTQ saves). "
            "`transformers`: AutoModelForSpeechSeq2Seq.from_pretrained if your stack loads compressed weights natively."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help=(
            "Single device id (e.g. cuda, cuda:0, cpu) or JSON dict for gptqmodel device_map, "
            "e.g. '{\"\": \"cuda\"}'. For --loader transformers, also accepts balanced/auto or JSON device_map."
        ),
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="sdpa",
        choices=("sdpa", "eager", "flash_attention_2"),
        help="Attention backend passed to load_whisper_gptq when --loader gptqmodel.",
    )
    parser.add_argument("--compute-wer", action="store_true")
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
        print("[benchmark_whisper_awq] --compute-wer set but no text column found; skipping WER.")

    model = _load_model(args)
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
    for batch_idx in tqdm(range(num_batches), desc="Benchmark Whisper AWQ"):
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

    print("\n=== Whisper AWQ (llmcompressor pack-quant) ===")
    print(f"loader:              {args.loader}")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"parquet:             {args.parquet}")
    print(f"dataset_rows:        {len(ds)}")
    print(f"warmup_batches:      {args.warmup_steps}")
    print(f"measured_batches:    {effective_batches}")
    print(f"batch_size:          {args.batch_size}")
    print(f"max_new_tokens:      {args.max_new_tokens}")
    print(f"language (Whisper):  {whisper_lang}")
    print(f"task:                {args.task}")
    print(f"device:              {args.device}")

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
