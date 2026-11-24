# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "trl==1.18.1",
#     "transformers==5.23.0",
#     "torch==2.14.0",  # torchvision 0.29 is built for torch 2.14
#     "datasets==5.2.0",
#     "trackio==0.45.1",
#     "flash-linear-attention==0.6.0",  # fast kernels for Qwen3.5's gated DeltaNet layers (else a slow PyTorch fallback)
#     "torchvision==0.29.2",  # Qwen3.5 ships a vision processor, loaded and saved with the model
#     "pillow==13.0.0",
# ]
# ///

"""
Unit 6 (optional): SFT on a black-box agent's traces. Trains Qwen3.5-2B on traces of the OpenCode
agent solving data-analysis tasks, captured by OpenEnv with Qwen3.5-397B-A17B as the teacher.
Each row is a whole agent conversation, with OpenCode's real system prompt and tools, and the loss
goes on the assistant turns only. Adapted from TRL's examples/sft_agent_traces/sft.py.

hf jobs uv run \
  --flavor h200 \
  --timeout 1h \
  -s HF_TOKEN \
  scripts/unit6/sft_harness_traces.py \
  --push-to <you>/qwen3.5-2b-opencode-sft

The traces come from SmolDataEnvs training tasks whose Kaggle datasets are not in the eval split, and
the script checks it before training, so the course evaluation never scores a dataset the model has
seen. The token is only used to push the model: every saved file is scanned for secrets first, and
only the files vLLM needs and a model card are uploaded.
"""

import argparse
import json
import os
import re
import shutil

from datasets import load_dataset
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template

SMOLDATAENVS = "FineEnvs/SmolDataEnvs"
SMOLDATAENVS_REVISION = "6c439f075cf550793b1bfd7b887a41e51f3b23ab"  # the revision the course environment uses
SECRET_PATTERN = re.compile(
    rb"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)
UPLOAD_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "README.md"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT on a harness agent's traces.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--dataset", type=str, default="training-agents-course/smoldataenvs-opencode-traces")
    parser.add_argument("--dataset-config", type=str, default="500", help="500, 1k or full.")
    parser.add_argument("--max-length", type=int, default=16384, help="Longer traces are dropped, not cut.")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--output-dir", type=str, default="/tmp/opencode-sft")
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit6-sft-harness-traces", help="Name of this run in Trackio.")
    parser.add_argument("--dry-run", action="store_true", help="Load, check and filter the traces, then stop (no GPU needed).")
    return parser.parse_args()


def check_no_eval_datasets(task_names: list[str]) -> None:
    """Stop if any trace comes from a Kaggle dataset of SmolDataEnvs' eval split, the split the course evaluates on."""
    train = load_dataset(SMOLDATAENVS, split="train", revision=SMOLDATAENVS_REVISION)
    evals = load_dataset(SMOLDATAENVS, split="eval", revision=SMOLDATAENVS_REVISION)
    dataset_of = dict(zip(train["task_id"], train["kaggle_dataset"]))
    unknown = [t for t in task_names if t not in dataset_of]
    leaked = [t for t in task_names if dataset_of.get(t) in set(evals["kaggle_dataset"])]
    if unknown or leaked:
        raise SystemExit(f"[sft] {len(unknown)} traces from unknown tasks, {len(leaked)} from eval datasets: stopping")
    print(f"[sft] all {len(task_names)} traces come from training tasks with no eval dataset", flush=True)


def make_servable(output_dir: str, base_model: str) -> None:
    """Copy the base model's tokenizer and processor files and add a top-level rope_theta, so vLLM serves the checkpoint as trained."""
    from huggingface_hub import hf_hub_download

    for name in (
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
        "preprocessor_config.json", "video_preprocessor_config.json",
    ):
        try:
            shutil.copyfile(hf_hub_download(base_model, name), os.path.join(output_dir, name))
        except Exception:
            continue
    path = os.path.join(output_dir, "config.json")
    config = json.load(open(path))
    rope = config.get("rope_parameters") or (config.get("text_config") or {}).get("rope_parameters") or {}
    if "rope_theta" not in config and "rope_theta" in rope:
        config["rope_theta"] = rope["rope_theta"]
        json.dump(config, open(path, "w"), indent=2)


def write_model_card(final_dir: str, repo_id: str, base_model: str, method: str, script: str, flags: list[str]) -> None:
    """Write a minimal README.md model card next to the weights. It's scanned for secrets and pushed with them."""
    card = "\n".join([
        "---",
        f"base_model: {base_model}",
        "library_name: transformers",
        "tags:",
        "- training-agents-course",
        "- trl",
        f"- {method.lower()}",
        "- openenv",
        "---",
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        f"{base_model} trained with {method} in the Training Agents course, with `{script}`.",
        "",
        "Flags:",
        "",
        "```",
        " ".join([script, *flags]),
        "```",
        "",
        "Evaluate it next to the base model with `scripts/unit5/evaluate_data.py`.",
        "",
    ])
    with open(os.path.join(final_dir, "README.md"), "w") as f:
        f.write(card)


def push_private(final_dir: str, repo_id: str, scan_root: str) -> None:
    """Push to a private repo, only if no saved file matches a secret pattern or holds this job's token (never printed)."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").encode()
    hits = []
    for dirpath, _, filenames in os.walk(scan_root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            data = open(path, "rb").read()
            if SECRET_PATTERN.search(data) or (len(token) > 8 and token in data):
                hits.append(path)
    if hits:
        raise SystemExit(f"[push] possible secret in {len(hits)} saved file(s), e.g. {hits[:3]}: not pushing")
    print(f"[push] secret scan of {scan_root} is clean", flush=True)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise SystemExit(f"[push] {repo_id} is public: not pushing")
    # Only what vLLM needs and the model card: training_args.bin is a pickle with a hub_token field and stays in the job.
    commit = api.upload_folder(folder_path=final_dir, repo_id=repo_id, repo_type="model", allow_patterns=UPLOAD_PATTERNS)
    print(f"[push] pushed to {repo_id} (private), commit {commit.oid[:12]}", flush=True)


def main() -> None:
    args = parse_args()
    dataset = load_dataset(args.dataset, args.dataset_config, split="train")
    check_no_eval_datasets(dataset["task_name"])
    dataset = dataset.select_columns(["messages", "tools"])

    # Count each trace's tokens with the template SFTTrainer will use, and drop the ones that don't fit.
    # Cutting them instead would remove the final answer, the part that matters most.
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    template = get_training_chat_template(tokenizer, require_prefix_preservation=False)

    def n_tokens(row):
        ids = tokenizer.apply_chat_template(
            row["messages"], tools=row["tools"], chat_template=template, tokenize=True, return_dict=False
        )
        return {"n_tokens": len(ids)}

    before = len(dataset)
    dataset = dataset.map(n_tokens).filter(lambda row: row["n_tokens"] <= args.max_length).remove_columns("n_tokens")
    print(f"[sft] {len(dataset)}/{before} traces fit in {args.max_length} tokens", flush=True)
    if args.dry_run:
        print("[sft] dry run: stopping before training", flush=True)
        return

    trainer = SFTTrainer(
        model=args.model,
        train_dataset=dataset,
        args=SFTConfig(
            output_dir=args.output_dir,
            assistant_only_loss=True,
            max_length=args.max_length,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # a float is a fraction of the total steps (transformers v5)
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            gradient_checkpointing=True,
            bf16=True,
            logging_steps=1,
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            project="training-agents-course",
            run_name=args.run_name,
            hub_private_repo=True,  # keeps the Trackio Space private too
            save_strategy="no",
        ),
    )
    trainer.train()
    final = os.path.join(args.output_dir, "final")
    trainer.save_model(final)
    make_servable(final, args.model)
    print(f"[sft] saved to {final}", flush=True)
    if args.push_to:
        flags = [
            f"--dataset {args.dataset}", f"--dataset-config {args.dataset_config}",
            f"--max-length {args.max_length}", f"--epochs {args.epochs}", f"--learning-rate {args.learning_rate}",
        ]
        write_model_card(final, args.push_to, args.model, "SFT", "scripts/unit6/sft_harness_traces.py", flags)
        push_private(final, args.push_to, scan_root=args.output_dir)


if __name__ == "__main__":
    main()
