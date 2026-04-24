import argparse
import base64
import importlib
from io import BytesIO

from compressed_tensors.offload import dispatch_model
from datasets import load_dataset
import numpy as np
import soundfile as sf
from transformers import AutoProcessor, Qwen2_5OmniThinkerForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.awq import AWQModifier, AWQMapping

# Scope patterns to the thinker text stack (`model.layers.*`). Broad patterns like
# `re:.*q_proj$` also match `audio_tower.*.q_proj`, which breaks `match_modules_set`
# pairing (one giant group, then AWQ raises on multiple smooth layers).
_omni_thinker_lm_mappings = [
    AWQMapping(
        r"re:^model\.layers\.\d+\.input_layernorm$",
        [
            r"re:^model\.layers\.\d+\.self_attn\.q_proj$",
            r"re:^model\.layers\.\d+\.self_attn\.k_proj$",
            r"re:^model\.layers\.\d+\.self_attn\.v_proj$",
        ],
    ),
    AWQMapping(
        r"re:^model\.layers\.\d+\.self_attn\.v_proj$",
        [r"re:^model\.layers\.\d+\.self_attn\.o_proj$"],
    ),
    AWQMapping(
        r"re:^model\.layers\.\d+\.post_attention_layernorm$",
        [
            r"re:^model\.layers\.\d+\.mlp\.gate_proj$",
            r"re:^model\.layers\.\d+\.mlp\.up_proj$",
        ],
    ),
    AWQMapping(
        r"re:^model\.layers\.\d+\.mlp\.up_proj$",
        [r"re:^model\.layers\.\d+\.mlp\.down_proj$"],
    ),
]

DEFAULT_NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048
SYSTEM_PROMPT = "You are a speech recognition model."
VI_USER_PROMPT = "Transcribe the Vietnamese audio into text without any punctuation marks."
EN_USER_PROMPT = "Transcribe the English audio into text without any punctuation marks."
import random
import torch

random.seed(42)
torch.manual_seed(42)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantize Qwen2 Audio with configurable calibration samples."
    )
    parser.add_argument(
        "--num-calibration-samples",
        type=int,
        default=DEFAULT_NUM_CALIBRATION_SAMPLES,
        help=(
            "Number of calibration samples to use. "
            f"Default: {DEFAULT_NUM_CALIBRATION_SAMPLES}."
        ),
    )
    parser.add_argument(
        "--dataset-language",
        choices=["vi", "en"],
        default="vi",
        help="Calibration dataset language: 'vi' for parquet dataset, 'en' for MLCommons.",
    )
    return parser.parse_args()


args = parse_args()
NUM_CALIBRATION_SAMPLES = args.num_calibration_samples
DATASET_LANGUAGE = args.dataset_language

# Select model and load it.
MODEL_ID = "Qwen/Qwen2.5-Omni-7B"
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto")
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

# Select calibration dataset.
VI_DATASET_PATH = "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/validation-00000-of-00003.parquet"
EN_DATASET_ID = "MLCommons/peoples_speech"
EN_DATASET_SUBSET = "test"
EN_DATASET_SPLIT = "test"

if DATASET_LANGUAGE == "vi":
    # Load Vietnamese dataset from parquet and limit calibration samples.
    dataset = load_dataset("parquet", data_files={"train": VI_DATASET_PATH})
    ds = dataset["train"].select(
        range(min(NUM_CALIBRATION_SAMPLES, len(dataset["train"])))
    )
    USER_PROMPT = VI_USER_PROMPT
    TARGET_TEXT_KEY = "transcription"
else:
    # Old English dataset path is preserved.
    ds = load_dataset(
        EN_DATASET_ID,
        EN_DATASET_SUBSET,
        split=f"{EN_DATASET_SPLIT}[:{NUM_CALIBRATION_SAMPLES}]",
    )
    USER_PROMPT = EN_USER_PROMPT
    TARGET_TEXT_KEY = "text"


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
            sr = audio_obj["sampling_rate"]
        elif "path" in audio_obj:
            return audio_to_base64(audio_obj["path"])
        else:
            raise ValueError(f"Unsupported audio dict: {audio_obj.keys()}")
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        audio_array = samples.data
        sr = samples.sample_rate
    else:
        raise TypeError(f"Unsupported audio type: {type(audio_obj)}")

    audio_array = np.asarray(audio_array)
    if audio_array.ndim == 2 and audio_array.shape[0] <= 8:
        audio_array = audio_array.T
    buffer = BytesIO()
    sf.write(buffer, audio_array, sr, format="WAV")

    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("utf-8")
    return f"data:audio/wav;base64,{encoded}"


process_mm_info = importlib.import_module("qwen_omni_utils").process_mm_info


def preprocess(example):
    audio_for_model = audio_to_base64(example["audio"])
    # print(example.keys())
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_for_model},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": example[TARGET_TEXT_KEY]},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    # import pdb; pdb.set_trace();
    audios, images, videos = process_mm_info(messages, use_audio_in_video=True,)
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=True,
    )

    return {key: value[0] for key, value in inputs.items()}

# convert audio to base64
# def convert_audio_to_base64(example):
#     example["audio"] = audio_to_base64(example["audio"])
#     return example
# ds = ds.map(convert_audio_to_base64)

ds = ds.map(preprocess, remove_columns=ds.column_names, writer_batch_size=512)

# Recipe
recipe = AWQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head", r"re:.*audio_tower.*",r"re:.*visual.*",
            r"re:.*code2wav.*"],
    mappings=_omni_thinker_lm_mappings,
)

# Apply algorithms.
oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=MAX_SEQUENCE_LENGTH,
    num_calibration_samples=NUM_CALIBRATION_SAMPLES,
)

# Save to disk compressed.
SAVE_DIR = "qwen_audio_models/" + MODEL_ID.rstrip("/").split("/")[-1] + "-awq-W4A16-G128-" + str(NUM_CALIBRATION_SAMPLES) + "-" + DATASET_LANGUAGE
model.save_pretrained(SAVE_DIR, save_compressed=True)
processor.save_pretrained(SAVE_DIR)

print(f"Model saved to {SAVE_DIR}")
