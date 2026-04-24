import argparse
import statistics
import time

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/"
    "validation-00000-of-00003.parquet"
)
DEFAULT_CHECKPOINT = "openai/whisper-large-v3"
DEFAULT_GPTQ_CHECKPOINT = (
    "/home/chieu.nguyen/Documents/speech_quantization/whisper_models/"
    "whisper-large-v3-W4A16-G128-256"
)

WHISPER_LANGUAGE = {
    "vi": "vietnamese",
    "en": "english",
}


def _load_model(args):
    if args.loader == "transformers":
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            args.checkpoint,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            device_map=args.device,
            trust_remote_code=True,
        ).eval()
        return model, "transformers"

    if args.loader == "gptqmodel":
        from gptqmodel import GPTQModel

        model = GPTQModel.load(
            args.checkpoint,
            device_map=args.device,
            trust_remote_code=True,
        )
        # Use wrapped HF model for Whisper generation compatibility.
        if hasattr(model, "model"):
            return model.model.eval(), "gptqmodel"
        return model.eval(), "gptqmodel"

    raise ValueError(f"Unknown --loader {args.loader!r}")


def percentile(values, q):
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = int(round((q / 100.0) * (len(sorted_values) - 1)))
    return float(sorted_values[idx])


def _pick_text_column(ds):
    for col in ("text", "sentence", "transcript", "normalized_text"):
        if col in ds.column_names:
            return col
    return None


def _model_device_dtype(model):
    p = next(model.parameters(), None)
    if p is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu"), torch.float16
    return p.device, p.dtype


def main():
    parser = argparse.ArgumentParser(description="Benchmark Whisper on parquet audio.")
    parser.add_argument(
        "--loader",
        type=str,
        default="transformers",
        choices=("transformers", "gptqmodel"),
        help="`transformers`: AutoModelForSpeechSeq2Seq. `gptqmodel`: GPTQModel.load.",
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
    parser.add_argument("--task", type=str, default="transcribe", choices=("transcribe", "translate"))
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--compute-wer", action="store_true")
    args = parser.parse_args()

    if args.checkpoint is None:
        args.checkpoint = (
            DEFAULT_GPTQ_CHECKPOINT if args.loader == "gptqmodel" else DEFAULT_CHECKPOINT
        )

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")

    whisper_lang = WHISPER_LANGUAGE.get(args.language, args.language)

    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    text_col = _pick_text_column(ds) if args.compute_wer else None

    model, loader_name = _load_model(args)
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    model_device, model_dtype = _model_device_dtype(model)

    batch_latencies = []
    sample_latencies = []
    new_tokens_per_batch = []
    generated_texts = []
    peak_mem_gb = []
    refs_for_wer = []
    measured_sample_count = 0

    num_batches = (len(ds) + args.batch_size - 1) // args.batch_size
    for batch_idx in tqdm(range(num_batches), desc="Benchmark Whisper"):
        start = batch_idx * args.batch_size
        end = min(start + args.batch_size, len(ds))
        batch_rows = [ds[i] for i in range(start, end)]
        audio_inputs = [row["audio"] for row in batch_rows]

        arrays = [a["array"] for a in audio_inputs]
        srs = [int(a["sampling_rate"]) for a in audio_inputs]
        if len(set(srs)) != 1:
            raise ValueError(f"Mixed sampling rates in one batch are not supported: {srs}")
        sampling_rate = srs[0]

        model_inputs = processor(
            arrays,
            sampling_rate=sampling_rate,
            return_tensors="pt",
            padding=True,
        )
        model_inputs = model_inputs.to(model_device).to(model_dtype)

        is_warmup = batch_idx < args.warmup_steps
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **model_inputs,
                max_new_tokens=args.max_new_tokens,
                task=args.task,
                language=whisper_lang,
                do_sample=False,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0

        decoded = processor.batch_decode(
            output_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        if not is_warmup:
            batch_size = len(batch_rows)
            measured_sample_count += batch_size
            batch_latencies.append(wall_s)
            sample_latencies.append(wall_s / batch_size)
            new_tokens_per_batch.append(int(output_ids.shape[1] * batch_size))
            generated_texts.extend(decoded)

            if args.compute_wer and text_col is not None:
                refs_for_wer.extend(str(row[text_col]) for row in batch_rows)

            if torch.cuda.is_available():
                peak_mem_gb.append(torch.cuda.max_memory_allocated() / (1024**3))

    effective_samples = measured_sample_count
    effective_batches = len(batch_latencies)
    total_time = sum(batch_latencies)
    total_tokens = sum(new_tokens_per_batch)

    print("\n=== Whisper Benchmark ===")
    print(f"loader:              {loader_name}")
    print(f"checkpoint:          {args.checkpoint}")
    print(f"parquet:             {args.parquet}")
    print(f"dataset_rows:        {len(ds)}")
    print(f"warmup_batches:      {args.warmup_steps}")
    print(f"measured_batches:    {effective_batches}")
    print(f"batch_size:          {args.batch_size}")
    print(f"max_new_tokens:      {args.max_new_tokens}")
    print(f"language:            {whisper_lang}")
    print(f"task:                {args.task}")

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

    if args.compute_wer and text_col and refs_for_wer and generated_texts:
        try:
            from jiwer import wer

            print(f"WER ({text_col}):     {float(wer(refs_for_wer, generated_texts)):.4f}")
        except ImportError:
            print("WER:                 (install jiwer: pip install jiwer)")

    if generated_texts:
        print("\nSample output:")
        print(generated_texts[0])


if __name__ == "__main__":
    main()
