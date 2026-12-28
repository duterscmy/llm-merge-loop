#!/usr/bin/env python
"""Push the 4096 RL checkpoints needed on Arrhenius to PRIVATE Hugging Face repos (bf16 weights, config, tokenizer and
the model's own code only; no fp32 weights or optimizer state). Needs a token in $HF_HOME/token.

  P=/rds/project/rds-ANp1r5rmWwQ/rc-cao1
  apptainer exec --cleanenv -B /rds --env PYTHONPATH=$P/pyuser-ouro/transformers-4.54.1,HF_HOME=$P/cache/hf \
      $P/containers/verl-0.7.1-rocm7.0.2-vllm0.20.2.sif python scripts/arrhenius/hf_push_models.py
"""

from pathlib import Path

from huggingface_hub import HfApi

R = Path("/rds/project/rds-ANp1r5rmWwQ/rc-cao1/ouro/rl-4096")
MODELS = {  # repo name: (checkpoint, description)
    "ouro-1.4b-thinking-rl4096-fixed2-step200": (R / "fixed2/step-200", "budget RL, fixed 2 loops, budget 4096 serial loops"),
    "ouro-1.4b-thinking-rl4096-softgate-step175": (R / "softgate/step-175",
                                                    "budget RL with the soft exit gate (q 0.2857, tau 0.25), budget 4096"),
    "ouro-1.4b-thinking-rl4096-fixed2-b3400-step200": (R / "fixed2-b3400/step-200",
                                                        "budget RL, fixed 2 loops, truncated at 3400 loops, prompt states 4096"),
}
KEEP = {".json", ".py", ".txt", ".safetensors"}


def main():
    api = HfApi()
    user = api.whoami()["name"]
    for name, (folder, what) in MODELS.items():
        repo = f"{user}/{name}"
        api.create_repo(repo, private=True, exist_ok=True)
        files = [f for f in folder.iterdir() if f.suffix in KEEP and f.name != "fp32.safetensors"]
        card = (f"---\nbase_model: ByteDance/Ouro-1.4B-Thinking\nlibrary_name: transformers\n---\n\n"
                f"Private research checkpoint: {what}. Load with trust_remote_code=True and transformers 4.54.1.\n")
        for f in files:
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f.name, repo_id=repo)
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=repo)
        print("pushed", repo, sorted(f.name for f in files), flush=True)


if __name__ == "__main__":
    main()
