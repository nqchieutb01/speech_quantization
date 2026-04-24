from huggingface_hub import snapshot_download

path = snapshot_download(
    repo_id="openslr/librispeech_asr",
    repo_type="dataset",
    allow_patterns="clean/test/*",
    local_dir="./librispeech_asr_clean_test",
)
print(path)