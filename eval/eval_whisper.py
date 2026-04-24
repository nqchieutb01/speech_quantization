"""
Evaluate OpenAI Whisper (e.g. openai/whisper-large-v3) on the same parquet
LibriSpeech-style setup as eval_asr.py: WER with whisper normalizers.
"""

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import editdistance as ed
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from evaluate_tokenizer import EvaluationTokenizer
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

english_normalizer = EnglishTextNormalizer()
basic_normalizer = BasicTextNormalizer()

PUNCS = "!,.?;:"

DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/"
    "data/librispeech_asr_clean_test/clean/test/0000.parquet"
)

class ParquetAudioDataset(torch.utils.data.Dataset):
    """Rows from a HuggingFace `datasets` parquet load (`train` split)."""

    def __init__(self, hf_dataset, group_key: str):
        self.ds = hf_dataset
        self.group_key = group_key

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        sample_id = row.get("id")
        if sample_id is None:
            sample_id = row.get("file", idx)

        return {
            "audio": row["audio"],
            "source": self.group_key,
            "gt": row["text"] if "text" in row else row["transcription"],
            "audio_path": str(row.get("file", "")),
            "utterance_id": str(sample_id),
        }


def get_audio_array_and_sr(audio_obj):
    """Return mono float numpy waveform and sampling rate for Whisper."""
    if isinstance(audio_obj, dict):
        if "array" in audio_obj and "sampling_rate" in audio_obj:
            audio_array = audio_obj["array"]
            sr = int(audio_obj["sampling_rate"])
        elif "path" in audio_obj:
            import soundfile as sf

            audio_array, sr = sf.read(audio_obj["path"], dtype="float32")
        else:
            raise ValueError(f"Unsupported audio dict keys: {audio_obj.keys()}")
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        audio_array = samples.data
        sr = int(samples.sample_rate)
        if isinstance(audio_array, torch.Tensor):
            audio_array = audio_array.detach().cpu().float().numpy()
    else:
        raise TypeError(f"Unsupported audio type: {type(audio_obj)}")

    audio_array = np.asarray(audio_array, dtype=np.float32)
    if audio_array.ndim == 2:
        if audio_array.shape[0] <= 8:
            audio_array = audio_array.T
        audio_array = audio_array.mean(axis=-1)
    return audio_array, sr


def whisper_inference_batch(
    model,
    processor,
    audio_inputs,
    language: str,
    device: torch.device,
    torch_dtype: torch.dtype,
):
    arrays = []
    srs = []
    for a in audio_inputs:
        arr, sr = get_audio_array_and_sr(a)
        arrays.append(arr)
        srs.append(sr)

    if len(set(srs)) > 1:
        raise ValueError(
            f"Mixed sampling rates in one batch ({set(srs)}); use batch_size=1 "
            "or resample upstream."
        )
    sr = srs[0]

    inputs = processor(
        arrays,
        sampling_rate=sr,
        return_tensors="pt",
        padding=True,
    )
    input_features = inputs.input_features.to(device=device, dtype=torch_dtype)

    # Use Whisper's `language` / `task` API (avoids oversized decoder prefix vs max_target_positions).
    pred_ids = model.generate(
        input_features,
        language=language,
        task="transcribe",
        max_new_tokens=256,
        num_beams=1,
        do_sample=False,
    )
    texts = processor.batch_decode(pred_ids, skip_special_tokens=True)
    return texts


def remove_sp(text, language):
    gt = re.sub(r"<\|.*?\|>", " ", text)
    gt = re.sub(rf"\s+", r" ", gt)
    gt = re.sub(f" ?([{PUNCS}])", r"\1", gt)
    gt = gt.lstrip(" ")
    if language == "zh":
        gt = re.sub(rf"\s+", r"", gt)
    return gt


def compute_wer(refs, hyps, language):
    distance = 0
    ref_length = 0
    tokenizer = EvaluationTokenizer(
        tokenizer_type="none",
        lowercase=True,
        punctuation_removal=True,
        character_tokenization=False,
    )
    for i in range(len(refs)):
        ref = refs[i]
        pred = hyps[i]
        if language in ["yue"]:
            pass
        if language in ["en"]:
            ref = english_normalizer(ref)
            pred = english_normalizer(pred)
        if language in ["zh"]:
            pass
        else:
            ref = basic_normalizer(ref)
            pred = basic_normalizer(pred)
        ref_items = tokenizer.tokenize(ref).split()
        pred_items = tokenizer.tokenize(pred).split()

        if i == 0:
            print(f"ref: {ref}")
            print(f"pred: {pred}")
            print(f"ref_items:\n{ref_items}\n{len(ref_items)}")
            print(f"pred_items:\n{pred_items}\n{len(pred_items)}")
        distance += ed.eval(ref_items, pred_items)
        ref_length += len(ref_items)
    return distance / ref_length


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate Whisper on parquet ASR data (same WER path as eval_asr.py).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="openai/whisper-large-v3",
        help="Hugging Face model id or local path (default: openai/whisper-large-v3).",
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default=DEFAULT_PARQUET,
        help="Parquet with columns: file, audio, text (or transcription), id, ...",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="If set, only evaluate the first N samples.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        choices=["en", "vi"],
        help="WER normalization and Whisper decoding language hint.",
    )
    args = parser.parse_args()

    repo_cache = Path(__file__).resolve().parent.parent / ".hf_datasets_cache"
    repo_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(repo_cache))

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    hf_ds = load_dataset("parquet", data_files=args.parquet, split="train")
    if args.max_samples is not None:
        hf_ds = hf_ds.select(range(min(args.max_samples, len(hf_ds))))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    processor = WhisperProcessor.from_pretrained(args.checkpoint)
    model = WhisperForConditionalGeneration.from_pretrained(
        args.checkpoint,
        dtype=torch_dtype,
    ).to(device)
    model.eval()

    group_key = Path(args.parquet).stem
    dataset = ParquetAudioDataset(hf_ds, group_key=group_key)

    gts = []
    sources = []
    rets = []
    audio_paths = []
    utterance_ids = []
    bs = max(1, args.batch_size)
    for start in tqdm(range(0, len(dataset), bs), total=(len(dataset) + bs - 1) // bs):
        batch_samples = [
            dataset[idx] for idx in range(start, min(start + bs, len(dataset)))
        ]
        batch_preds = whisper_inference_batch(
            model=model,
            processor=processor,
            audio_inputs=[s["audio"] for s in batch_samples],
            language=args.language,
            device=device,
            torch_dtype=torch_dtype,
        )
        for sample, pred in zip(batch_samples, batch_preds):
            gts.append(sample["gt"])
            rets.append(pred)
            sources.append(sample["source"])
            audio_paths.append(sample["audio_path"])
            utterance_ids.append(sample["utterance_id"])

    print(f"Evaluating {args.parquet} ({len(gts)} samples) ...")

    results = []
    for gt, response, source, ap, uid in zip(
        gts, rets, sources, audio_paths, utterance_ids
    ):
        results.append(
            {
                "gt": gt,
                "response": response,
                "source": source,
                "audio_path": ap,
                "id": uid,
            }
        )

    results_dict = {}
    for item in tqdm(results):
        src = item["source"]
        results_dict.setdefault(src, []).append(item)

    lan = args.language
    for src in results_dict:
        refs, hyps = [], []
        for result in results_dict[src]:
            r = remove_sp(result["gt"], lan)
            h = remove_sp(result["response"], lan)
            refs.append(r)
            hyps.append(h)
        wer = compute_wer(refs, hyps, lan)
        print(f"source: {src}  cnt: {len(refs)} wer: {wer:.4f}")

        time_prefix = time.strftime("%y%m%d%H%M%S", time.localtime())
        output_file = f"output/{args.checkpoint}/{time_prefix}.jsonl"
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "source": src,
                        "wer": wer,
                        "refs": refs,
                        "hyps": hyps,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
