#!/usr/bin/env python3
"""Copy Qwen2.5-Omni `spk_dict.pt` into a local model dir if missing.

`GPTQModel.load()` uses `Qwen2_5OmniForConditionalGeneration`, whose
`from_pretrained` requires `spk_dict.pt` beside the checkpoint. Quantized
exports often omit it; this script fetches it from the base HF repo.
"""

import argparse
import os

from huggingface_hub import hf_hub_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=str,
        help="Local directory containing config / weights (e.g. .../Qwen2.5-Omni-7B-W4A16-G128-256)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="Qwen/Qwen2.5-Omni-7B",
        help="HF repo that hosts spk_dict.pt (default: Qwen/Qwen2.5-Omni-7B)",
    )
    args = parser.parse_args()

    model_dir = os.path.abspath(args.model_dir)
    target = os.path.join(model_dir, "spk_dict.pt")
    if os.path.isfile(target):
        print(f"Already present: {target}")
        return 0

    os.makedirs(model_dir, exist_ok=True)
    path = hf_hub_download(
        repo_id=args.repo_id,
        filename="spk_dict.pt",
        local_dir=model_dir,
    )
    print(f"Wrote: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
