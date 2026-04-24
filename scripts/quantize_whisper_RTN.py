from transformers import AutoModelForSpeechSeq2Seq, BitsAndBytesConfig
from transformers import AutoProcessor

import torch
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16 # Compute in float16, store in 4bit
)

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model_id = "openai/whisper-large-v3"

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True,
    quantization_config=bnb_config
)
processor = AutoProcessor.from_pretrained("openai/whisper-large-v3")


model.save_pretrained("whisper_models/whisper_large_v3_RTN")
processor.save_pretrained("whisper_models/whisper_large_v3_RTN")