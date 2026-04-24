import argparse
import glob
from pathlib import Path
import random
import torch
from compressed_tensors.offload import dispatch_model
from datasets import Audio, load_dataset
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    default_data_collator,
)

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier


DEFAULT_MODEL_ID = "openai/whisper-large-v3"
DEFAULT_CALIBRATION_DIR = "data/librispeech_asr_clean_train100"
DEFAULT_CALIBRATION_GLOB = "clean/train.100/*.parquet"
DEFAULT_NUM_CALIBRATION_SAMPLES = 512
DEFAULT_MAX_SEQUENCE_LENGTH = 512
DEFAULT_OUTPUT_SUFFIX = "GPTQ"
DEFAULT_BATCH_SIZE = 1
DEFAULT_SEED = 42

VI_DATASET_PATH = "/home/chieu.nguyen/Documents/speech_quantization/data/lsvsc/validation/validation-*.parquet"
EN_DATASET_PATH = "/home/chieu.nguyen/Documents/speech_quantization/data/librispeech_asr_clean_train100/clean/train.100/0000.parquet"

def set_seed(seed: int = DEFAULT_SEED) -> None:
    torch.manual_seed(seed)
    random.seed(seed)


set_seed()

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize Whisper with GPTQ.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--calibration-dir",
        default=DEFAULT_CALIBRATION_DIR,
        help=(
            "Local calibration dataset root or a Hugging Face dataset id. "
            "Defaults to the checked-in LibriSpeech parquet shard directory."
        ),
    )
    parser.add_argument(
        "--calibration-pattern",
        default=DEFAULT_CALIBRATION_GLOB,
        help="Glob for parquet shards relative to --calibration-dir.",
    )
    parser.add_argument(
        "--audio-column",
        default="audio",
        help="Name of the audio column in the calibration dataset.",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="Name of the transcript column in the calibration dataset.",
    )
    parser.add_argument(
        "--language",
        default="en",
        help="Whisper language token used for prefix generation.",
    )
    parser.add_argument(
        "--task",
        default="transcribe",
        help="Whisper task token used for prefix generation.",
    )
    parser.add_argument(
        "--num-calibration-samples",
        type=int,
        default=DEFAULT_NUM_CALIBRATION_SAMPLES,
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_SEQUENCE_LENGTH,
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write the compressed model. Defaults to <model>-W4A16-G128.",
    )
    parser.add_argument(
        "--audio-sampling-rate",
        type=int,
        default=16000,
        help="Sampling rate used when decoding local audio parquet rows.",
    )
    parser.add_argument(
        "--quantize-scheme",
        choices=["W4A16", "W8A8"],
        default="W4A16",
        help="Quantization scheme to use: 'W4A16' for 4-bit weight and 16-bit activation, 'W8A8' for 8-bit weight and 8-bit activation.",
    )
    return parser.parse_args()


def resolve_dataset_path(calibration_dir: str, calibration_pattern: str) -> str | None:
    root = Path(calibration_dir)
    if root.is_dir():
        preferred = str(root / calibration_pattern)
        if glob.glob(preferred):
            return preferred

        fallback = str(root / "*.parquet")
        if glob.glob(fallback):
            return fallback
    return None


def load_model(model_id: str):
    model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype="auto")
    model.config.forced_decoder_ids = None
    return model


def load_processor(model_id: str, language: str, task: str) -> WhisperProcessor:
    processor = WhisperProcessor.from_pretrained(model_id)
    processor.tokenizer.set_prefix_tokens(language=language, task=task)
    return processor


def load_raw_dataset(
    calibration_dir: str,
    calibration_pattern: str,
    num_calibration_samples: int,
):
    data_files = resolve_dataset_path(calibration_dir, calibration_pattern)
    split = f"train[:{min(1, num_calibration_samples)}]"
    if data_files is None:
        return load_dataset(calibration_dir, split=split)

    return load_dataset("parquet", data_files=data_files, split=split)


def load_calibration_dataset(args: argparse.Namespace):
    if args.language == "vi":
        dataset = load_dataset("parquet", data_files=VI_DATASET_PATH)
    else:
        dataset = load_dataset("parquet", data_files=EN_DATASET_PATH)
    
    ds = dataset["train"].select(
        range(min(args.num_calibration_samples, len(dataset["train"])))
    )
    return ds


def get_text(example: dict, text_column: str) -> str:
    value = example.get(text_column)
    if value is None:
        raise KeyError(
            f"Could not find transcript column '{text_column}'. Available keys: {sorted(example)}"
        )
    text = str(value).strip()
    return f" {text.capitalize()}"


def get_audio(example: dict, audio_column: str) -> dict:
    value = example.get(audio_column)
    if value is None:
        raise KeyError(
            f"Could not find audio column '{audio_column}'. Available keys: {sorted(example)}"
        )
    if isinstance(value, dict):
        return value
    if hasattr(value, "__getitem__"):
        return {
            "array": value["array"],
            "sampling_rate": value["sampling_rate"],
        }
    raise TypeError(
        f"Expected '{audio_column}' to be a decoded audio dict or decoder, got {type(value)!r}."
    )


def build_process_fn(processor: WhisperProcessor, audio_column: str, text_column: str):
    def process(sample):
        audio = get_audio(sample, audio_column)
        inputs = processor(
            audio=audio["array"],
            sampling_rate=audio.get("sampling_rate", 16000),
            text=get_text(sample, text_column),
            add_special_tokens=True,
            return_tensors="pt",
        )

        # Treat labels as the calibration prefill.
        inputs["decoder_input_ids"] = inputs["labels"]
        del inputs["labels"]

        # Strip the extra batch dimension added by the processor.
        return {key: value[0] for key, value in inputs.items()}

    return process


def prepare_calibration_dataset(
    calibration_ds,
    processor: WhisperProcessor,
    audio_column: str,
    text_column: str,
    output_path: str | None = "data/calibration_ds.parquet",
):
    calibration_ds = calibration_ds.map(
        build_process_fn(processor, audio_column, text_column),
        remove_columns=calibration_ds.column_names,
        num_proc=16,
    )

    return calibration_ds


def build_data_collator(model):
    def data_collator(features):
        for feature in features:
            feature["input_features"] = torch.tensor(
                feature["input_features"], dtype=model.dtype
            )

        return default_data_collator(features, return_tensors="pt")

    return data_collator


def build_recipe(quantize_scheme: str):
    return GPTQModifier(targets="Linear", scheme=quantize_scheme, ignore=["lm_head"])

def get_output_dir(model_id: str, quantize_scheme: str, num_calibration_samples: int, language: str, output_dir: str | None):
    if output_dir is not None:
        return output_dir
    model_name = model_id.rstrip("/").split("/")[-1]
    return f"whisper_models/{model_name}-{DEFAULT_OUTPUT_SUFFIX}-{quantize_scheme}-{num_calibration_samples}-{language}"


def run_quantization(
    model,
    calibration_ds,
    quantize_scheme: str,
    max_seq_length: int,
    num_calibration_samples: int,
    data_collator,
    batch_size: int = DEFAULT_BATCH_SIZE,
):
    recipe = build_recipe(quantize_scheme)
    oneshot(
        model=model,
        dataset=calibration_ds,
        recipe=recipe,
        max_seq_length=max_seq_length,
        num_calibration_samples=num_calibration_samples,
        data_collator=data_collator,
        batch_size=batch_size,
        pipeline="sequential",
    )


def save_artifacts(model, processor, model_id: str, quantize_scheme: str, num_calibration_samples: int, language: str, output_dir: str | None):
    output_dir = get_output_dir(model_id, quantize_scheme, num_calibration_samples, language, output_dir)
    model.save_pretrained(output_dir, save_compressed=True)
    processor.save_pretrained(output_dir)
    return output_dir


def main():
    args = parse_args()
    model = load_model(args.model_id)
    processor = load_processor(args.model_id, args.language, args.task)

    calibration_ds = load_calibration_dataset(args)
    calibration_ds = prepare_calibration_dataset(
        calibration_ds,
        processor,
        args.audio_column,
        args.text_column,
    )

    dispatch_model(model)
    data_collator = build_data_collator(model)
    run_quantization(
        model=model,
        calibration_ds=calibration_ds,
        quantize_scheme=args.quantize_scheme,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=args.num_calibration_samples,
        data_collator=data_collator,
    )

    output_dir = save_artifacts(
        model,
        processor,
        args.model_id,
        args.quantize_scheme,
        args.num_calibration_samples,
        args.language,
        args.output_dir,
    )
    print(f"Saved quantized model to {output_dir}")


if __name__ == "__main__":
    main()
