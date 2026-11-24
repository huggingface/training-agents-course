# /// script
# dependencies = [
#     "trl[vllm,kernels]==1.18.0",
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "trackio==0.45.1",
#     "kernels==0.18.3",
#     "openenv==0.15.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/coding_env",
# ]
# ///

"""
Unit 6: the Unit 5 agent, trained asynchronously.

Same environment, prompt, tool and limits as Unit 5, but with `AsyncGRPOTrainer`: a vLLM server
on one GPU generates rollouts all the time while the trainer on the other GPU updates the model,
and new weights are sent to vLLM every step. Long multi-turn episodes no longer leave the trainer
idle while it waits for them.

This script starts everything inside one two-GPU job: the coding environment server, vLLM on GPU 1
and the trainer on GPU 0.

hf jobs uv run \
  --flavor h200x2 \
  --timeout 2h \
  -s HF_TOKEN \
  scripts/unit6/train_async_grpo_env.py \
  --push-to <you>/qwen3-1.7b-async-grpo-env \
  --trackio-space-id <you>/training-agents-course-trackio

Budget: one pass over the 464 training problems with 4 attempts each, the same rollouts Unit 5
trains on. The async trainer packs each optimizer step by tokens, not by a fixed number of samples,
so its step count differs from Unit 5's 58. Compare the runs by problems seen and by wall clock.
"""

import os

# The trainer uses GPU 0; vLLM gets GPU 1 (set on its own process below).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

import argparse
import functools
import re
import subprocess
import sys
import time
import urllib.request

import openenv.core.env_client as _env_client
from coding_env import CodeAction, CodingEnv
from datasets import concatenate_datasets, load_dataset
from trl import AsyncGRPOConfig, AsyncGRPOTrainer

# Generation runs flat out in the background, so keepalive pings can go unanswered and the
# websockets library would close healthy connections. Disable client-side pings.
_env_client.ws_connect = functools.partial(_env_client.ws_connect, ping_interval=None)

# Rollouts in flight at once, each holding one live session on the local environment server.
MAX_CONCURRENT_ROLLOUTS = 128

TASK_TEMPLATE = """You are an expert Python programmer solving a task inside a live Python session.

Rules:
1. Use the tool `run_python` to write and test your code. Variables and functions persist between calls.
2. Define exactly the function the task asks for. The example test shows the expected signature.
3. Hidden tests will run in this same session after you finish, so your final function must be defined and correct.

Task: {task}

Example test: {example_test}
"""


def env_without_secrets() -> dict[str, str]:
    """This process's environment minus anything that looks like a credential.

    Model-written code must never see the job's tokens: anything it can read can end up in a
    trace, a log or a dataset.
    """
    return {k: v for k, v in os.environ.items() if not re.search(r"TOKEN|KEY|SECRET|PASSWORD", k, re.I)}


def wait_for(url: str, what: str, attempts: int = 120, delay: float = 5) -> None:
    for _ in range(attempts):
        time.sleep(delay)
        try:
            urllib.request.urlopen(url, timeout=5)
            print(f"[setup] {what} is up", flush=True)
            return
        except Exception:
            continue
    raise RuntimeError(f"{what} never came up")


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


def start_local_env(max_sessions: int, port: int = 8001) -> subprocess.Popen:
    """Start the coding environment server inside this job, with no tokens in its environment.

    Each session runs its code in its own worker process. Each of the 4 uvicorn workers has its own
    session limit, and connections don't spread evenly across them, so each one gets room for all
    `max_sessions`.
    """
    import tempfile

    app_dir = tempfile.mkdtemp(prefix="coding_env_app_")
    with open(os.path.join(app_dir, "course_coding_env.py"), "w") as f:
        f.write(CODING_ENV_APP)
    cmd = [
        sys.executable, "-m", "uvicorn", "course_coding_env:app", "--app-dir", app_dir,
        "--host", "127.0.0.1", "--port", str(port), "--workers", "4",
    ]
    env = {**env_without_secrets(), "MAX_CONCURRENT_ENVS": str(max_sessions)}
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    wait_for(f"http://127.0.0.1:{port}/health", "coding environment", attempts=60, delay=1)
    return server


def start_vllm(model: str, port: int = 8000) -> subprocess.Popen:
    """Serve the policy on GPU 1. The trainer pushes new weights to it over NCCL every step."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "VLLM_SERVER_DEV_MODE": "1"}
    cmd = [
        "vllm", "serve", model, "--port", str(port),
        # Six turns of growing prompt + tool output + max_completion_length must fit, or vLLM answers 400.
        "--max-model-len", "16384",
        "--logprobs-mode", "processed_logprobs", "--weight-transfer-config", '{"backend":"nccl"}',
        # Several API processes, so the logprobs the trainer requests don't slow generation down.
        "--api-server-count", "8",
    ]
    server = subprocess.Popen(cmd, env=env, stdout=open("vllm_server.log", "w"), stderr=subprocess.STDOUT)
    try:
        wait_for(f"http://127.0.0.1:{port}/health", "vLLM")
    except RuntimeError:
        print("".join(open("vllm_server.log").readlines()[-30:]), flush=True)
        raise
    return server


class MBPPEnv:
    """The Unit 5 coding environment. Module-level so the async rollout worker can pickle it."""

    def __init__(self):
        self.client = None
        self._lost = False

    def _close_session(self):
        try:
            self.client.close()
        except Exception:
            pass
        self.client = None

    def reset(self, tests=None, test_imports=None, **kwargs) -> None:
        url = os.environ["CODING_ENV_URL"]
        if self.client is None:
            self.client = CodingEnv(base_url=url, message_timeout_s=300).sync()
        try:
            self.client.reset()
        except Exception:
            self._close_session()
            self.client = CodingEnv(base_url=url, message_timeout_s=300).sync()
            self.client.reset()
        self._lost = False
        self._tests = tests or []
        self._test_imports = test_imports or []
        return None

    def run_python(self, code: str) -> str:
        """
        Run Python code in the live session. Variables and functions persist across calls.

        Args:
            code: The Python code to execute.

        Returns:
            The stdout and stderr produced by the code.
        """
        try:
            result = self.client.step(CodeAction(code=code))
        except Exception as e:
            self._lost = True
            return f"(tool error: {type(e).__name__})"
        output = (result.observation.stdout or "") + (result.observation.stderr or "")
        if not output.strip():
            output = f"(no output, exit_code={result.observation.exit_code})"
        return output[:1000]

    def get_reward(self) -> float:
        try:
            if self._lost or not self._tests:
                return 0.0
            for imp in self._test_imports:
                self.client.step(CodeAction(code=imp))
            passed = sum(self.client.step(CodeAction(code=t)).observation.exit_code == 0 for t in self._tests)
            return passed / len(self._tests)
        except Exception:
            return 0.0
        finally:
            self._close_session()


def make_servable_by_vllm(repo_id: str, base_model: str) -> None:
    """Patch a pushed checkpoint so vLLM serves it correctly (see unit2/train_sft.py)."""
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async GRPO with the coding environment.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--num-epochs", type=float, default=1, help="Passes over the training problems, 1 like Unit 5.")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit6-async-grpo-env", help="Name of this run in Trackio.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    env_server = start_local_env(max_sessions=MAX_CONCURRENT_ROLLOUTS)
    os.environ["CODING_ENV_URL"] = "http://127.0.0.1:8001"
    vllm_server = start_vllm(args.model)

    # Same training problems as Units 2-5: MBPP `full` train + validation.
    mbpp = concatenate_datasets(
        [load_dataset("google-research-datasets/mbpp", "full", split=s) for s in ("train", "validation")]
    )
    dataset = mbpp.map(
        lambda x: {
            "prompt": [{"role": "user", "content": TASK_TEMPLATE.format(task=x["text"], example_test=x["test_list"][0])}],
            "tests": x["test_list"],
            "test_imports": [x["test_setup_code"]] if x["test_setup_code"] else [],
        },
        remove_columns=mbpp.column_names,
    )

    trainer = AsyncGRPOTrainer(
        model=args.model,
        train_dataset=dataset,
        environment_factory=MBPPEnv,
        args=AsyncGRPOConfig(
            output_dir=args.model.split("/")[-1].lower() + "-async-grpo-env",
            num_generations=4,
            gradient_accumulation_steps=4,
            max_completion_length=4096,
            # Each rollout holds one live session on the local environment server (4 workers).
            max_concurrent_rollouts=MAX_CONCURRENT_ROLLOUTS,
            # Same limits as the course evaluation harness: at most six rounds of code run per episode (TRL then allows one last model turn).
            max_tool_calling_iterations=6,
            chat_template_kwargs={"enable_thinking": False},
            learning_rate=args.learning_rate,
            num_train_epochs=args.num_epochs,
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            project="training-agents-course",
            run_name=args.run_name,
            hub_private_repo=True,  # keeps the Trackio Space private too
            save_strategy="no",
        ),
    )
    start = time.time()
    trainer.train()
    print(f"[train] {trainer.state.global_step} steps in {(time.time() - start) / 60:.1f} min", flush=True)
    trainer.end()

    if args.push_to:
        trainer.model.push_to_hub(args.push_to, private=True)
        trainer.processing_class.push_to_hub(args.push_to, private=True)
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[train] pushed to {args.push_to} (private)", flush=True)
    vllm_server.terminate()
    env_server.terminate()


if __name__ == "__main__":
    main()
