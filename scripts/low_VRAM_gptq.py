# from modeling_qwen2_5_omni_low_VRAM_mode import Qwen2_5OmniForConditionalGeneration

from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniThinkerForConditionalGeneration
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniConfig,
    Qwen2_5OmniVisionEncoderConfig,
)
from transformers.utils.hub import cached_file

from gptqmodel import GPTQModel
import gptqmodel.quantization.config as _gptq_quant_cfg
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.auto import MODEL_MAP, SUPPORTED_MODELS
from gptqmodel.models._const import CPU
from gptqmodel.utils.model import move_to

# HF `compressed-tensors` + `pack-quantized` (`.weight_packed` / `.weight_scale` shards) is not in older
# gptqmodel FORMAT/METHOD enums; map to GPTQ + GEMM so QuantizeConfig and make_quant accept the checkpoint.
_orig_normalize_format = _gptq_quant_cfg._normalize_format
_orig_normalize_quant_method = _gptq_quant_cfg._normalize_quant_method


def _normalize_format_hf_compressed(v):
    if isinstance(v, str):
        sl = v.lower()
        if sl == "pack-quantized":
            # Must not map to FORMAT.GEMM: gptqmodel treats GEMM/GEMV as AWQQuantizeConfig.
            return _gptq_quant_cfg.FORMAT.GPTQ
        # QUANT_CONFIG_ARG_SYNONYMS maps JSON key `version` -> `format`; HF compressed-tensors
        # stores a semver string there (e.g. "0.14.0.1"), which is not a FORMAT enum value.
        t = v.strip()
        if t and all(ch.isdigit() or ch == "." for ch in t):
            return _gptq_quant_cfg.FORMAT.GPTQ
    return _orig_normalize_format(v)


def _normalize_quant_method_hf_compressed(v):
    if isinstance(v, str) and v.lower() == "compressed-tensors":
        return _gptq_quant_cfg.METHOD.GPTQ
    return _orig_normalize_quant_method(v)


_gptq_quant_cfg._normalize_format = _normalize_format_hf_compressed
_gptq_quant_cfg._normalize_quant_method = _normalize_quant_method_hf_compressed

from qwen_omni_utils import process_mm_info
from typing import Any, Dict

import inspect
import torch
import time
import soundfile as sf

model_path = "/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-W4A16-G128-256"
# model_path = snapshot_download(repo_id=model_path) # if you use local model file, delete this line


class Qwen2_5OmniThinkerForConditionalGenerationFromOmniRoot(Qwen2_5OmniThinkerForConditionalGeneration):
    """GPT-QModel passes the root `Qwen2_5OmniConfig`; the thinker stack expects `config.thinker_config`."""

    @classmethod
    def _unwrap_thinker_config(cls, config):
        if config is None or not isinstance(config, Qwen2_5OmniConfig):
            return config
        thinker_cfg = config.thinker_config
        # Flat `config.json` (no nested `thinker_config`) leaves `thinker_config` at HF defaults;
        # vision then wrongly matches text hidden size while root `vision_config` has the real dims.
        root_vision = getattr(config, "vision_config", None)
        if isinstance(root_vision, dict):
            json_h = root_vision.get("hidden_size")
            if json_h is not None and json_h != getattr(thinker_cfg.vision_config, "hidden_size", None):
                thinker_cfg.vision_config = Qwen2_5OmniVisionEncoderConfig(**root_vision)
        # `Qwen2_5OmniThinkerConfig` has no `vision_start_token_id` / `vision_end_token_id` / `vision_token_id`
        # fields, but `get_rope_index` on the thinker reads `self.config.vision_start_token_id` (Transformers
        # assumes the same ids as on the root Omni config). Copy them from the root config when present.
        for _tok in ("vision_start_token_id", "vision_end_token_id", "vision_token_id"):
            if hasattr(config, _tok):
                setattr(thinker_cfg, _tok, getattr(config, _tok))
        # Flat `config.json` keeps multimodal RoPE layout under `text_config.rope_scaling.mrope_section`,
        # but AutoConfig normalization can drop it from `text_config.rope_parameters`; attention then
        # raises KeyError on `rope_parameters["mrope_section"]`.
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
        # Transformers 5.5 uses `_from_config`; gptqmodel still calls `from_config` on the loader.
        cfg = cls._unwrap_thinker_config(config)
        kwargs.pop("trust_remote_code", None)
        return cls._from_config(cfg, **kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, config=None, **kwargs):
        config = cls._unwrap_thinker_config(config)
        return super().from_pretrained(pretrained_model_name_or_path, *model_args, config=config, **kwargs)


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
    # `from_quantized` uses `module_tree` (not `layers_node`) to find quantized layers.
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

    def preprocess_dataset(self, sample: Dict) -> Dict:
        return sample
    

# `model_type` must match AutoConfig.model_type for this checkpoint (lowercased in gptqmodel).
MODEL_MAP["qwen2_5_omni"] = Qwen25OmniThinkerGPTQ
if "qwen2_5_omni" not in SUPPORTED_MODELS:
    SUPPORTED_MODELS.append("qwen2_5_omni")

@classmethod
def patched_from_config(cls, config, *args, **kwargs):
    kwargs.pop("trust_remote_code", None)

    
    model = cls._from_config(config, **kwargs)
    spk_path = cached_file(
        model_path,
        "spk_dict.pt",
        subfolder=kwargs.pop("subfolder", None),
        cache_dir=kwargs.pop("cache_dir", None),
        force_download=kwargs.pop("force_download", False),
        proxies=kwargs.pop("proxies", None),
        resume_download=kwargs.pop("resume_download", None),
        local_files_only=kwargs.pop("local_files_only", False),
        token=kwargs.pop("use_auth_token", None),
        revision=kwargs.pop("revision", None),
    )
    if spk_path is None:
        raise ValueError(f"Speaker dictionary not found at {spk_path}")
    
    model.load_speakers(spk_path)

    
    return model

Qwen2_5OmniForConditionalGeneration.from_config = patched_from_config

device_map = {
    "model": "cuda",
    "lm_head": "cuda",
    "visual": "cpu",
    "audio_tower": "cuda",
}


# Pack-quantized checkpoints are not detected by `GPTQModel.load` (only `quant_format` / certain
# `method` strings flip that path). Use `from_quantized` so weights map to QuantLinear modules.
model = GPTQModel.from_quantized(
    model_path,
    device_map=device_map,
    dtype=torch.float16,
    attn_implementation="sdpa",
    trust_remote_code=True,
)
processor = Qwen2_5OmniProcessor.from_pretrained(model_path)

print("Finished loading model")

def video_inference(video_path, prompt, sys_prompt):
    messages = [
        {"role": "system", "content": [
                {"type": "text", "text": sys_prompt},
            ]},
        {"role": "user", "content": [
                {"type": "video", "video": video_path},
            ]
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True)
    inputs = inputs.to("cuda").to(model.dtype)

    gen_kw = {**inputs, "use_audio_in_video": True}
    if "return_audio" in inspect.signature(model.model.generate).parameters:
        gen_kw["return_audio"] = True
    output = model.generate(**gen_kw)
    if isinstance(output, tuple):
        text = processor.batch_decode(
            output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        audio = output[2] if len(output) > 2 else None
    else:
        text = processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        audio = None
    return text, audio


video_path = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2.5-Omni/draw.mp4"
system_prompt = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."

torch.cuda.reset_peak_memory_stats()
start = time.time()
response, audio  = video_inference(video_path, prompt=None, sys_prompt=system_prompt)
end = time.time()
peak_memory = torch.cuda.max_memory_allocated()

if audio is not None:
    audio_file_path = "./output_audio_gptq.wav"
    sf.write(
        audio_file_path,
        audio.reshape(-1).detach().cpu().numpy(),
        samplerate=24000,
    )
else:
    print("Thinker-only model: no `return_audio` from generate(); skipping wav write.")

print(response[0])
print(f"Total Inference Time: {end-start:.2f} s.")
print(f"Peak GPU Memory Used: {peak_memory / 1024 / 1024:.2f} MB")