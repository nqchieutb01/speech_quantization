import torch
import time
import sys
import importlib.util
import json
import os
from types import SimpleNamespace
import soundfile as sf

from awq.models.base import BaseAWQForCausalLM
from awq.models import base as awq_base
from transformers import AutoConfig, AutoProcessor, PretrainedConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig
from qwen_omni_utils import process_mm_info
from huggingface_hub import hf_hub_download
from accelerate.big_modeling import init_empty_weights, load_checkpoint_and_dispatch

from modeling_qwen2_5_omni_low_VRAM_mode import (
    Qwen2_5OmniDecoderLayer
)
# from modeling_qwen2_5_omni_low_VRAM_mode import Qwen2_5OmniThinkerForConditionalGeneration

def replace_transformers_module():
    original_mod_name = 'transformers.models.qwen2_5_omni.modeling_qwen2_5_omni'
    
    new_mod_path = 'modeling_qwen2_5_omni_low_VRAM_mode.py'

    if original_mod_name in sys.modules:
        del sys.modules[original_mod_name]

    spec = importlib.util.spec_from_file_location(original_mod_name, new_mod_path)
    new_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(new_mod)

    sys.modules[original_mod_name] = new_mod

replace_transformers_module()


def patch_autoconfig_for_qwen_omni_thinker():
    """
    Allow AWQ to load checkpoints whose config uses the newer
    `qwen2_5_omni_thinker` model_type while the local Transformers build
    only exposes `qwen2_5_omni`.
    """
    original_from_pretrained = AutoConfig.from_pretrained

    def _patched_from_pretrained(pretrained_model_name_or_path, *args, **kwargs):
        try:
            return original_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        except ValueError as exc:
            if "qwen2_5_omni_thinker" not in str(exc):
                raise

            config_dict, _ = PretrainedConfig.get_config_dict(
                pretrained_model_name_or_path, **kwargs
            )
            if config_dict.get("model_type") != "qwen2_5_omni_thinker":
                raise

            config = Qwen2_5OmniThinkerConfig.from_dict(config_dict)

            # AWQ expects attribute access when setting max_seq_len.
            if isinstance(getattr(config, "text_config", None), dict):
                config.text_config = SimpleNamespace(**config.text_config)

            # Some newer Omni thinker configs omit pad_token_id, but the
            # local modeling file expects it during init.
            thinker_cfg = getattr(config, "thinker_config", None)
            if thinker_cfg is not None and not hasattr(thinker_cfg, "pad_token_id"):
                fallback_pad = getattr(config, "pad_token_id", None)
                if fallback_pad is None:
                    fallback_pad = getattr(getattr(config, "text_config", None), "pad_token_id", None)
                setattr(thinker_cfg, "pad_token_id", fallback_pad)

            return config

    AutoConfig.from_pretrained = _patched_from_pretrained


def patch_awq_model_type_mapping():
    awq_base.TRANSFORMERS_AUTO_MAPPING_DICT["qwen2_5_omni_thinker"] = "AutoModelForCausalLM"


def patch_awq_unknown_kernel_version():
    """
    Some converted checkpoints expose an AWQ quantization version string that
    AutoAWQ doesn't recognize (e.g. non-gemm/gemv tags). Fall back to GEMM.
    """
    original_load_quantized_modules = BaseAWQForCausalLM._load_quantized_modules
    supported_versions = {"marlin", "gemm", "gemv", "gemv_fast"}

    def _patched_load_quantized_modules(
        self, model, quant_config, version, use_exllama, use_exllama_v2, use_ipex=False
    ):
        resolved_version = version
        if not use_ipex and not use_exllama and not use_exllama_v2 and version not in supported_versions:
            resolved_version = "gemm"
        return original_load_quantized_modules(
            self, model, quant_config, resolved_version, use_exllama, use_exllama_v2, use_ipex
        )

    BaseAWQForCausalLM._load_quantized_modules = _patched_load_quantized_modules


def patch_awq_quant_config_from_compressed_tensors():
    """
    Normalize quantization settings when model config uses compressed-tensors
    schema instead of native AutoAWQ keys.
    """
    original_load_config = BaseAWQForCausalLM._load_config

    def _patched_load_config(
        self,
        model_path,
        model_filename,
        safetensors=True,
        trust_remote_code=True,
        max_seq_len=4096,
        download_kwargs=None,
        **config_kwargs,
    ):
        model_weights_path, config, quant_config = original_load_config(
            self,
            model_path,
            model_filename,
            safetensors=safetensors,
            trust_remote_code=trust_remote_code,
            max_seq_len=max_seq_len,
            download_kwargs=download_kwargs,
            **config_kwargs,
        )

        # If AWQ keys are missing, extract equivalent values from
        # compressed-tensors quantization_config in config.json.
        if quant_config.w_bit is None or quant_config.q_group_size is None:
            cfg_path = os.path.join(model_path, "config.json")
            if os.path.exists(cfg_path):
                with open(cfg_path, "r", encoding="utf-8") as f:
                    raw_cfg = json.load(f)
                qcfg = raw_cfg.get("quantization_config", {}) or {}
                group_0 = ((qcfg.get("config_groups") or {}).get("group_0") or {})
                weights = group_0.get("weights") or {}

                bits = weights.get("num_bits")
                group_size = weights.get("group_size")
                symmetric = weights.get("symmetric")

                if bits is not None:
                    quant_config.w_bit = bits
                if group_size is not None:
                    quant_config.q_group_size = group_size
                if symmetric is not None:
                    quant_config.zero_point = not bool(symmetric)

        if not quant_config.version:
            quant_config.version = "gemm"

        return model_weights_path, config, quant_config

    BaseAWQForCausalLM._load_config = _patched_load_config


patch_autoconfig_for_qwen_omni_thinker()
patch_awq_model_type_mapping()
patch_awq_unknown_kernel_version()
patch_awq_quant_config_from_compressed_tensors()

class Qwen2_5_OmniAWQForConditionalGeneration(BaseAWQForCausalLM):
    layer_type = "Qwen2_5OmniDecoderLayer"
    max_seq_len_key = "max_position_embeddings"
    modules_to_not_convert = ["visual"]
    @staticmethod
    def get_model_layers(model: "Qwen2_5OmniThinkerForConditionalGeneration"):
        return model.model.layers

    @staticmethod
    def get_act_for_scaling(module: "Qwen2_5OmniThinkerForConditionalGeneration"):
        return dict(is_scalable=False)

    @staticmethod
    def move_embed(model: "Qwen2_5OmniThinkerForConditionalGeneration", device: str):
        model.model.embed_tokens = model.model.embed_tokens.to(device)
        model.visual = model.visual.to(device)
        model.audio_tower = model.audio_tower.to(device)
        
        model.visual.rotary_pos_emb = model.visual.rotary_pos_emb.to(device)
        model.model.rotary_emb = model.model.rotary_emb.to(device)
        
        for layer in model.model.layers:
            layer.self_attn.rotary_emb = layer.self_attn.rotary_emb.to(device)
        
    @staticmethod
    def get_layers_for_scaling(
        module: "Qwen2_5OmniDecoderLayer", input_feat, module_kwargs
    ):
        layers = []

        # attention input
        layers.append(
            dict(
                prev_op=module.input_layernorm,
                layers=[
                    module.self_attn.q_proj,
                    module.self_attn.k_proj,
                    module.self_attn.v_proj,
                ],
                inp=input_feat["self_attn.q_proj"],
                module2inspect=module.self_attn,
                kwargs=module_kwargs,
            )
        )

        # attention out
        # Please refer to https://github.com/mit-han-lab/llm-awq/pull/67#issue-1850622696
        if module.self_attn.v_proj.weight.shape == module.self_attn.o_proj.weight.shape:
            layers.append(
                dict(
                    prev_op=module.self_attn.v_proj,
                    layers=[module.self_attn.o_proj],
                    inp=input_feat["self_attn.o_proj"],
                )
            )

        # linear 1
        layers.append(
            dict(
                prev_op=module.post_attention_layernorm,
                layers=[module.mlp.gate_proj, module.mlp.up_proj],
                inp=input_feat["mlp.gate_proj"],
                module2inspect=module.mlp,
            )
        )

        # linear 2
        layers.append(
            dict(
                prev_op=module.mlp.up_proj,
                layers=[module.mlp.down_proj],
                inp=input_feat["mlp.down_proj"],
            )
        )

        return layers

    @classmethod
    def from_quantized(
        self,
        model_path,
        model_type,
        model_filename="",
        max_new_tokens=None,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        safetensors=True,
        fuse_layers=True,
        use_exllama=False,
        use_exllama_v2=False,
        use_ipex=False,
        device_map="balanced",
        max_memory=None,
        offload_folder=None,
        download_kwargs=None,
        **config_kwargs,
    ):
        # Some checkpoints use compressed-tensors naming (weight_packed/scale/shape)
        # and are not compatible with AutoAWQ qweight modules.
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as f:
                index_data = json.load(f)
            weight_map = index_data.get("weight_map", {}) or {}
            has_packed_weights = any("weight_packed" in key for key in weight_map.keys())
            has_awq_qweight = any("qweight" in key for key in weight_map.keys())
            print(has_awq_qweight)
            print('-'*100)
            if has_packed_weights and not has_awq_qweight:
                
                model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    model_path,
                    device_map=device_map,
                    torch_dtype=torch_dtype,
                    trust_remote_code=trust_remote_code,
                    **config_kwargs,
                )
                model.eval()
                config = model.config
                quant_config = None
                return self(
                    model,
                    model_type,
                    is_quantized=True,
                    config=config,
                    quant_config=quant_config,
                    processor=None,
                )

        model_weights_path, config, quant_config = self._load_config(
            self,
            model_path,
            model_filename,
            safetensors,
            trust_remote_code,
            max_seq_len=max_new_tokens,
            download_kwargs=download_kwargs,
            **config_kwargs,
        )

        with init_empty_weights():
            model = Qwen2_5OmniThinkerForConditionalGeneration._from_config(
                config=config,
                torch_dtype=torch_dtype,
            )

        self._load_quantized_modules(
            self,
            model,
            quant_config,
            quant_config.version,
            use_exllama=use_exllama,
            use_exllama_v2=use_exllama_v2,
            use_ipex=use_ipex,
        )

        model.tie_weights()

        load_checkpoint_and_dispatch(
            model,
            checkpoint=model_weights_path,
            device_map=device_map,
            max_memory=max_memory,
            no_split_module_classes=[self.layer_type],
            offload_folder=offload_folder,
            dtype=torch_dtype,
        )

        model.eval()
        return self(
            model,
            model_type,
            is_quantized=True,
            config=config,
            quant_config=quant_config,
            processor=None,
        )

device_map = {
    "model": "cuda", 
    "lm_head": "cuda", 
    "visual": "cpu",  
    "audio_tower": "cpu",
}
device = 'cuda'

model_path = "/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/Qwen2.5-Omni-7B-awq-W4A16-G128-256"

model = Qwen2_5_OmniAWQForConditionalGeneration.from_quantized(  
                                            model_path, 
                                            model_type="qwen2_5_omni_thinker",
                                            device_map=device_map, 
                                            torch_dtype=torch.float16,   
                                            # attn_implementation="flash_attention_2"
                                        )

# spk_path = model_path + '/spk_dict.pt' # use this line if you load model from local
spk_path = hf_hub_download(repo_id="Qwen/Qwen2.5-Omni-7B", filename='spk_dict.pt')

# model.model.load_speakers(spk_path)
# IMPORTANT: When loaded with a device_map/offloading, do not manually call
# `.to(...)` on submodules. Some weights may stay as meta placeholders and are
# materialized lazily by Accelerate hooks.


processor = Qwen2_5OmniProcessor.from_pretrained(model_path)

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
    inputs = inputs.to('cuda')
    

    output = model.generate(**inputs, use_audio_in_video=True)
    text = processor.batch_decode(output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return text

video_path = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2.5-Omni/draw.mp4"
system_prompt = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."

print("Running video inference...")
torch.cuda.reset_peak_memory_stats()

start = time.time()
response  = video_inference(video_path, prompt=None, sys_prompt=system_prompt)
end = time.time()
peak_memory = torch.cuda.max_memory_allocated()

print(response[0])
print(f"Total Inference Time: {end-start:.2f} s.")
print(f"Peak GPU Memory Used: {peak_memory / 1024 / 1024:.2f} MB")


audio_path = "../sample.wav"
prompt = "Transcribe the Vietnamese audio into text without any punctuation marks."

# audio = librosa.load(BytesIO(urlopen(audio_path).read()), sr=16000)[0]
# display(Audio(audio, rate=16000))

def inference(audio_path, prompt, sys_prompt):
    # audio_for_model = audio_to_base64(audio_obj)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [
                {"type": "audio", "audio": audio_path},
                {"type": "text", "text": prompt},
            ]
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # print("text:", text)
    # image_inputs, video_inputs = process_vision_info([messages])
    audios, images, videos = process_mm_info(messages, use_audio_in_video=True)
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=True)
    inputs = inputs.to('cuda').to(torch.float16)

    output = model.generate(**inputs, 
                use_audio_in_video=True, 
                # return_audio=False, 
                max_new_tokens=256, 
                do_sample=False)

    text = processor.batch_decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return text

## Use a local HuggingFace model to inference.
response = inference(audio_path, prompt=prompt, sys_prompt="You are a speech recognition model.")
print(response[0])
