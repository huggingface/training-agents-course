# /// script
# dependencies = [
#     "trl[vllm]==1.18.0",
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "trackio==0.45.1",
#     "openenv==0.15.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/coding_env",
# ]
# ///

"""
Unit 4: GRPO with a reward function, on one turn of the agent.

The prompt is the same task prompt and run_python tool the course evaluates with. The model
writes its first turn, which should be a run_python call with the function. The reward pulls
the code out of that tool call, runs it in a fresh session of the course's coding environment
(the same restricted interpreter the evaluation uses), runs each of the problem's tests as a
separate step and returns the fraction that pass (0 if there's no tool call). The environment only scores the
finished answer. It takes no part in generation and there's no second turn, so each attempt gets one score.
Unit 5 trains on the full multi-turn episode instead.

Training problems come from MBPP's `full` train and validation splits, which don't overlap
with the `sanitized` test split the course evaluates on.

hf jobs uv run \
  --flavor a100-large \
  --timeout 90m \
  -s HF_TOKEN \
  scripts/unit4/train_grpo.py \
  --push-to <you>/qwen3-1.7b-grpo \
  --trackio-space-id <you>/training-agents-course-trackio
"""

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time

# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from coding_env import CodeAction, CodingEnv
from trl import GRPOConfig, GRPOTrainer

ENV_URL = "http://127.0.0.1:8001"
# Rewards are scored this many at a time, one environment session each.
SCORING_THREADS = 16

TASK_TEMPLATE = """You are an expert Python programmer solving a task inside a live Python session.

Rules:
1. Use the tool `run_python` to write and test your code. Variables and functions persist between calls.
2. Define exactly the function the task asks for. The example test shows the expected signature.
3. Hidden tests will run in this same session after you finish, so your final function must be defined and correct.

Task: {task}

Example test: {example_test}
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run Python code in the live session. Variables and functions persist across calls.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The Python code to execute."}},
                "required": ["code"],
            },
        },
    }
]


def env_without_secrets() -> dict[str, str]:
    """This process's environment minus anything that looks like a credential.

    Model-written code must never see the job's tokens: anything it can read can end up in a
    trace, a log or a dataset.
    """
    return {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|KEY|SECRET|PASSWORD", k, re.I)}


# The official coding_env app authorizes smolagents' base modules (math, re, itertools,
# collections...) and json. Some MBPP tasks also need heapq, bisect, operator and cmath, so the
# server runs this app: the same environment with those four modules authorized, and the
# session limit read from MAX_CONCURRENT_ENVS.
CODING_ENV_APP = """
import functools
import os

from coding_env.models import CodeAction, CodeObservation, CodeState
from coding_env.server.python_codeact_env import PythonCodeActEnv
from coding_env.server.python_executor import set_non_dumpable
from openenv.core.env_server import create_app

set_non_dumpable()
app = create_app(
    functools.partial(PythonCodeActEnv, additional_imports=["heapq", "bisect", "operator", "cmath"]),
    CodeAction,
    CodeObservation,
    env_name="coding_env",
    state_cls=CodeState,
    max_concurrent_envs=int(os.environ["MAX_CONCURRENT_ENVS"]),
)
"""


def start_local_env(max_sessions: int, port: int = 8001) -> tuple[str, subprocess.Popen]:
    """Start the coding environment server inside this job, so the run doesn't depend on a shared Space.

    The `coding_env` package pinned above ships the server code too. Each WebSocket session runs
    its code in its own worker process, so nothing one session defines or changes reaches another.
    Each of the 4 uvicorn workers has its own session limit, and connections don't spread evenly
    across them, so each one gets room for all `max_sessions`.
    """
    import tempfile
    import urllib.request

    app_dir = tempfile.mkdtemp(prefix="coding_env_app_")
    with open(os.path.join(app_dir, "course_coding_env.py"), "w") as f:
        f.write(CODING_ENV_APP)
    cmd = [
        sys.executable, "-m", "uvicorn", "course_coding_env:app", "--app-dir", app_dir,
        "--host", "127.0.0.1", "--port", str(port), "--workers", "4",
    ]
    # The server runs model-written code, so it gets no tokens.
    env = {**env_without_secrets(), "MAX_CONCURRENT_ENVS": str(max_sessions)}
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        time.sleep(1)
        try:
            urllib.request.urlopen(f"{url}/health", timeout=2)
            print(f"[env] local coding environment running at {url}", flush=True)
            return url, server
        except Exception:
            continue
    raise RuntimeError("the local coding environment server never came up")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO on the first turn of the coding agent.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit4-grpo", help="Name of this run in Trackio.")
    return parser.parse_args()


def first_tool_call_code(completion: str) -> str | None:
    # Some models (Qwen3.5) write tool calls as XML: <function=run_python><parameter=code>...</parameter></function>.
    xml = re.search(
        r"<tool_call>\s*<function=([\w.-]+)>\s*<parameter=code>\n?(.*?)\n?</parameter>\s*</function>\s*</tool_call>",
        completion,
        re.DOTALL,
    )
    if xml:
        return xml.group(2) if xml.group(1) == "run_python" else None
    # Qwen3 writes them as JSON inside <tool_call> tags.
    match = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", completion, re.DOTALL)
    if not match:
        return None
    try:
        call = json.loads(match.group(1))
        return call["arguments"]["code"] if call.get("name") == "run_python" else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def score_in_env(code: str, tests: list[str], setup: str) -> float:
    """Run the code and then each test as separate steps in a fresh coding environment session.

    Model-written code never runs in this process: the environment server executes it with the
    restricted interpreter the evaluation uses, and the server has no tokens in its environment.
    Each test is its own step, so nothing in the model's code can skip it.
    """
    try:
        with CodingEnv(base_url=ENV_URL, message_timeout_s=60).sync() as env:
            env.reset()
            env.step(CodeAction(code=code))
            if setup:
                env.step(CodeAction(code=setup))
            passed = sum(env.step(CodeAction(code=test)).observation.exit_code == 0 for test in tests)
        return passed / len(tests)
    except Exception:
        return 0.0  # a lost session or a timeout scores 0


def tests_reward(completions, test_list, test_setup_code, **kwargs):
    """Fraction of the problem's tests that pass against the code in the first tool call."""
    jobs = []
    for completion, tests, setup in zip(completions, test_list, test_setup_code):
        code = first_tool_call_code(completion)
        jobs.append(None if code is None else (code, tests, setup))
    with concurrent.futures.ThreadPoolExecutor(max_workers=SCORING_THREADS) as pool:
        futures = [pool.submit(score_in_env, *job) if job else None for job in jobs]
        return [f.result() if f else 0.0 for f in futures]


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
    # The coding environment runs the model's code for the reward, inside this job and without tokens.
    _, _env_server = start_local_env(max_sessions=SCORING_THREADS)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def to_prompt(row):
        messages = [{"role": "user", "content": TASK_TEMPLATE.format(task=row["text"], example_test=row["test_list"][0])}]
        # The prompt is rendered exactly as the agent sees it at evaluation time: same template,
        # same tool, thinking off.
        prompt = tokenizer.apply_chat_template(
            messages, tools=TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        return {"prompt": prompt}

    dataset = concatenate_datasets(
        [load_dataset("google-research-datasets/mbpp", "full", split=s) for s in ("train", "validation")]
    ).map(to_prompt)

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=tests_reward,
        train_dataset=dataset,
        args=GRPOConfig(
            output_dir=args.model.split("/")[-1].lower() + "-grpo",
            use_vllm=True,
            num_generations=args.num_generations,
            per_device_train_batch_size=16,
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
        print(f"[grpo] pushed to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
