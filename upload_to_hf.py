from huggingface_hub import HfApi, create_repo, upload_folder

api = HfApi()

pre_fix = "/home/chieu.nguyen/Documents/speech_quantization/qwen_audio_models/"

repo_local_map = {
    # "chieunq/Qwen2.5-Omni-7B-GPTQ-W4A16-vi": pre_fix + "Qwen2.5-Omni-7B-awq-W4A16-G128-256-vi",
    # "chieunq/Qwen2.5-Omni-7B-AWQ-vi": pre_fix + "Qwen2.5-Omni-7B-awq-W4A16-G128-256-vi",
    # "chieunq/Qwen2.5-Omni-7B-AWQ-en": pre_fix + "Qwen2.5-Omni-7B-awq-W4A16-G128-256",
    "chieunq/Qwen2.5-Omni-7B-GPTQ-W8A8": pre_fix + "Qwen2.5-Omni-7B-gptq-FP8_DYNAMIC-G128-256-en",
}


for repo_id, local_path in repo_local_map.items():
    create_repo(repo_id, exist_ok=True)
    upload_folder(folder_path=local_path, repo_id=repo_id, repo_type="model")