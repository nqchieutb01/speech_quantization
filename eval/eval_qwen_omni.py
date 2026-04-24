import argparse
import importlib
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import random
import re
import time

import editdistance as ed
import numpy as np
import requests
import soundfile as sf
import torch
from datasets import load_dataset
from evaluate_tokenizer import EvaluationTokenizer
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniForConditionalGeneration

from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

english_normalizer = EnglishTextNormalizer()
basic_normalizer = BasicTextNormalizer()

PUNCS = "!,.?;:"

DEFAULT_PARQUET = (
    "/home/chieu.nguyen/Documents/speech_quantization/"
    "data/librispeech_asr_clean_test/clean/test/0000.parquet"
)

SYSTEM_PROMPT = (
    "You are a speech recognition model."
)
EN_PROMPT = "Transcribe the English audio into text without any punctuation marks."
VI_PROMPT = "Transcribe the Vietnamese audio into text without any punctuation marks."

def audio_to_base64(audio_obj):
    """
    Convert AudioDecoder / HF audio dict / numpy audio into base64 data URI.
    """

    # Case 1: already string (path or base64)
    if isinstance(audio_obj, str):
        if audio_obj.startswith("data:audio"):
            return audio_obj
        else:
            # read file and convert to base64
            with open(audio_obj, "rb") as f:
                encoded = base64.b64encode(f.read()).decode("utf-8")
            return f"data:audio/wav;base64,{encoded}"

    # Case 2: HF datasets dict
    if isinstance(audio_obj, dict):
        if "array" in audio_obj and "sampling_rate" in audio_obj:
            audio_array = audio_obj["array"]
            sr = audio_obj["sampling_rate"]
        elif "path" in audio_obj:
            return audio_to_base64(audio_obj["path"])
        else:
            raise ValueError(f"Unsupported audio dict: {audio_obj.keys()}")

    # Case 3: torchcodec / AudioDecoder
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        audio_array = samples.data
        sr = samples.sample_rate

        if isinstance(audio_array, torch.Tensor):
            audio_array = audio_array.detach().cpu().float().numpy()
    else:
        raise TypeError(f"Unsupported audio type: {type(audio_obj)}")

    # ensure numpy
    audio_array = np.asarray(audio_array)

    # convert to [time, channels] for soundfile
    if audio_array.ndim == 2:
        if audio_array.shape[0] <= 8:  # likely [channels, time]
            audio_array = audio_array.T

    # write to in-memory buffer
    buffer = BytesIO()
    sf.write(buffer, audio_array, sr, format="WAV")
    buffer.seek(0)

    # encode base64
    encoded = base64.b64encode(buffer.read()).decode("utf-8")

    return f"data:audio/wav;base64,{encoded}"

class ParquetAudioDataset(torch.utils.data.Dataset):
    """Rows from a HuggingFace `datasets` parquet load (`train` split)."""

    def __init__(self, hf_dataset, user_prompt: str, group_key: str):
        self.ds = hf_dataset
        self.group_key = group_key
        self.user_prompt = user_prompt

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        row = self.ds[idx]
        sample_id = row.get("id")
        if sample_id is None:
            sample_id = row.get("file", idx)    
        
        return {
            "audio": row["audio"],
            "prompt": self.user_prompt,
            "source": self.group_key,
            "gt": row["text"] if "text" in row else row["transcription"],
            "audio_path": str(row.get("file", "")),
            "utterance_id": str(sample_id),
        }


def read_audio(audio_path):
    if audio_path.startswith("http://") or audio_path.startswith("https://"):
        inputs = requests.get(audio_path).content
    else:
        with open(audio_path, "rb") as f:
            inputs = f.read()
    return inputs


def inference_batch(model, processor, audio_inputs, prompts, sys_prompt: str):
    process_mm_info = importlib.import_module("qwen_omni_utils").process_mm_info
    messages_batch = []
    texts = []
    for audio_input, prompt in zip(audio_inputs, prompts):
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
        texts.append(
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        )

    audios, images, videos = process_mm_info(messages_batch, use_audio_in_video=True)
    inputs = processor(
        text=texts,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=True,
    )
    model_device = next(model.parameters()).device
    model_dtype = next(model.parameters()).dtype
    inputs = inputs.to(model_device).to(model_dtype)
    output_ids = model.generate(
        **inputs,
        use_audio_in_video=True,
        # return_audio=False,
        max_new_tokens=256,
        do_sample=False,
        eos_token_id=151645
        # thinker_max_new_tokens=256,
        # thinker_do_sample=False,
    )
    output_ids = output_ids[:, inputs.input_ids.size(1) :]
    outputs = processor.batch_decode(
        output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return outputs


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="Qwen/Qwen2.5-Omni-7B",
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default=DEFAULT_PARQUET,
        help="Parquet file with columns: file, audio, text, speaker_id, chapter_id, id",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="If set, only evaluate the first N samples",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        choices=["en", "vi"],
        help="Language for WER normalization (LibriSpeech: en)",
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

    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        args.checkpoint,
        device_map=args.device,
        torch_dtype="auto",
        trust_remote_code=True,
        # attn_implementation="flash_attention_2"
    ).eval()
    
    processor = AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"

    group_key = Path(args.parquet).stem
    if args.language == "en":
        USER_PROMPT = EN_PROMPT
    else:
        USER_PROMPT = VI_PROMPT
    dataset = ParquetAudioDataset(hf_ds, USER_PROMPT, group_key=group_key)

    gts = []
    sources = []
    rets = []
    audio_paths = []
    utterance_ids = []
    bs = max(1, args.batch_size)
    for start in tqdm(range(0, len(dataset), bs), total=(len(dataset) + bs - 1) // bs):
        batch_samples = [dataset[idx] for idx in range(start, min(start + bs, len(dataset)))]
        batch_preds = inference_batch(
            model=model,
            processor=processor,
            audio_inputs=[sample["audio"] for sample in batch_samples],
            prompts=[sample["prompt"] for sample in batch_samples],
            sys_prompt=SYSTEM_PROMPT,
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

        # save wer to jsonl
        time_prefix = time.strftime("%y%m%d%H%M%S", time.localtime())
        output_file = f"output/{args.checkpoint}/{time_prefix}.jsonl"
        if not os.path.exists(output_file):
            os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, "a") as f:
            f.write(json.dumps({
                "source": src,
                "wer": wer,
                "refs": refs,
                "hyps": hyps,
            }, ensure_ascii=False) + "\n")