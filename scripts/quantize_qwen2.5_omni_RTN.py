import torch
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor, BitsAndBytesConfig

candidate_skip_modules = [
    "audio_encoder",
    "model.audio_encoder",
    "audio_tower",
    "model.audio_tower",
]

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    llm_int8_skip_modules=candidate_skip_modules,
)


model_path = "Qwen/Qwen2.5-Omni-7B"
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    quantization_config=bnb_config,
    # attn_implementation="flash_attention_2",
)
processor = Qwen2_5OmniProcessor.from_pretrained(model_path)


model.save_pretrained("qwen_audio_models/Qwen2.5-Omni-7B-RTN-4bit")
processor.save_pretrained("qwen_audio_models/Qwen2.5-Omni-7B-RTN-4bit")