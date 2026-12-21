# /// script
# dependencies = [
#     "trl[vllm]==1.19.0",
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "trackio==0.46.0",
# ]
# ///

"""
Unit 3: on-policy distillation on one turn of the agent.

Same setup as Unit 4, with a different signal. The student sees the agent's task prompt and the
run_python tool and writes its first turn. Instead of a reward for the whole answer, a teacher
model scores every token the student wrote: the loss pulls the student's next-token distribution
towards the teacher's, on the student's own generations. The tool is never run
(`max_tool_calling_iterations=0`), so training stops at the first turn.

The teacher runs in the same process at every step, so it has to fit next to the student: Qwen3-8B
here, which shares Qwen3-1.7B's tokenizer.

hf jobs uv run \
  --flavor a100-large \
  --timeout 1h \
  -s HF_TOKEN \
  scripts/unit3/train_distill.py \
  --push-to <you>/qwen3-1.7b-distill \
  --trackio-space-id <you>/training-agents-course-trackio
"""

import argparse
import os

# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

from datasets import concatenate_datasets, load_dataset
from trl import DistillationConfig, DistillationTrainer

TASK_TEMPLATE = """You are an expert Python programmer solving a task inside a live Python session.

Rules:
1. Use the tool `run_python` to write and test your code. Variables and functions persist between calls.
2. Define exactly the function the task asks for. The example test shows the expected signature.
3. Hidden tests will run in this same session after you finish, so your final function must be defined and correct.

Task: {task}

Example test: {example_test}
"""


def run_python(code: str) -> str:
    """
    Run Python code in the live session. Variables and functions persist across calls.

    Args:
        code: The Python code to execute.
    """
    # Never called: with max_tool_calling_iterations=0 training stops at the first turn. The
    # function only provides the tool's name, description and arguments for the prompt.
    raise RuntimeError("run_python is not executed during first-turn distillation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy distillation on the first turn of the coding agent.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit3-distill", help="Name of this run in Trackio.")
    return parser.parse_args()


def make_servable_by_vllm(repo_id: str, base_model: str) -> None:
    """Patch a pushed checkpoint so vLLM serves it reliably.

    Copies the base model's tokenizer files (training doesn't change them) and a top-level
    `rope_theta` next to `rope_parameters` in the config.
    """
    import json

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            path = hf_hub_download(base_model, name)
        except Exception:
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id)
    config = json.load(open(hf_hub_download(repo_id, "config.json")))
    rope = config.get("rope_parameters") or {}
    if "rope_theta" not in config and "rope_theta" in rope:
        config["rope_theta"] = rope["rope_theta"]
        api.upload_file(
            path_or_fileobj=json.dumps(config, indent=2).encode(), path_in_repo="config.json", repo_id=repo_id
        )


def main() -> None:
    args = parse_args()

    # Same training problems as Units 2, 4 and 5: MBPP `full` train + validation.
    dataset = concatenate_datasets(
        [load_dataset("google-research-datasets/mbpp", "full", split=s) for s in ("train", "validation")]
    )
    dataset = dataset.map(
        lambda row: {
            "prompt": [
                {"role": "user", "content": TASK_TEMPLATE.format(task=row["text"], example_test=row["test_list"][0])}
            ]
        },
        remove_columns=dataset.column_names,
    )

    trainer = DistillationTrainer(
        model=args.model,
        teacher_model=args.teacher,
        train_dataset=dataset,
        tools=[run_python],
        args=DistillationConfig(
            output_dir=args.model.split("/")[-1].lower() + "-distill",
            model_init_kwargs={"dtype": "bfloat16"},
            teacher_model_init_kwargs={"dtype": "bfloat16"},
            max_tool_calling_iterations=0,
            chat_template_kwargs={"enable_thinking": False},
            use_vllm=True,
            vllm_gpu_memory_utilization=0.25,
            gradient_accumulation_steps=4,
            learning_rate=args.learning_rate,
            max_steps=args.max_steps,
            logging_steps=5,
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            project="training-agents-course",
            run_name=args.run_name,
            save_strategy="no",
            push_to_hub=args.push_to is not None,
            hub_model_id=args.push_to,
            hub_private_repo=True,
        ),
    )
    trainer.train()
    if args.push_to:
        trainer.push_to_hub(tags=["training-agents-course"])
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[distill] pushed to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
