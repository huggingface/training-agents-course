# /// script
# dependencies = [
#     # TODO(trl release): replace with trl==<version>
#     "trl[vllm] @ git+https://github.com/huggingface/trl@99d1d07c42cad111e2f0c2979ca24e6631e65876",
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "trackio==0.45.1",
#     "openenv==0.15.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/coding_env",
# ]
# ///

"""
Unit 3: on-policy distillation on the whole episode of the agent.

Same student, teacher, data and settings as `train_distill.py`, but the student now works through
whole episodes in the course's coding environment. It gets the agent's task prompt and the
run_python tool, calls the tool, reads what the session prints, fixes its code and calls it again,
as in the evaluation. Each episode runs in its own session of the environment (TRL's
`environment_factory`), so nothing one episode defines reaches another. The teacher then scores
every token the student wrote, in every turn, with the whole episode so far as context. The tool
results are context only: they're masked out of the loss, since the student didn't write them.

The teacher runs in the same process at every step, so it has to fit next to the student: Qwen3-8B
here, which shares Qwen3-1.7B's tokenizer.

hf jobs uv run \
  --flavor a100-large \
  --timeout 3h \
  -s HF_TOKEN \
  scripts/unit3/train_distill_env.py \
  --push-to <you>/qwen3-1.7b-distill-env \
  --trackio-space-id <you>/training-agents-course-trackio
"""

import argparse
import os
import re
import subprocess
import sys
import time

# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")

from coding_env import CodeAction, CodingEnv
from datasets import concatenate_datasets, load_dataset
from trl import DistillationConfig, DistillationTrainer

ENV_URL = "http://127.0.0.1:8001"
# One live session per episode: 8 prompts per device x 4 accumulation steps.
MAX_SESSIONS = 32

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


class MBPPEnv:
    """One episode of the agent: a fresh session of the coding environment, with run_python as its tool.

    The same environment as Units 5 and 6, and the same tool output as the evaluation harness
    (scripts/unit1/evaluate.py): stdout and stderr, a note when there's none, cut at 1,000 characters.
    TRL creates one instance per episode in a batch and resets it between episodes.
    """

    def __init__(self):
        self.client = None
        self._lost = False

    def _close_session(self):
        try:
            self.client.close()
        except Exception:
            pass
        self.client = None

    def _open_session(self):
        # No keepalive pings: the trainer can hold the session for a while between two turns
        # (the whole batch generates before any tool runs), and an unanswered ping would close it.
        self.client = CodingEnv(base_url=ENV_URL, message_timeout_s=300, websocket_ping_interval_s=None).sync()

    def reset(self, tests=None, test_imports=None, **kwargs) -> None:
        if self.client is None:
            self._open_session()
        try:
            self.client.reset()
        except Exception:
            self._close_session()
            self._open_session()
            self.client.reset()
        self._lost = False
        self._tests = tests or []
        self._test_imports = test_imports or []
        return None

    # No return annotation or Returns section: they would add a "return" field to the tool schema
    # in the prompt, and the evaluation's schema (TOOLS in scripts/unit1/evaluate.py) has none.
    def run_python(self, code: str):
        """
        Run Python code in the live session. Variables and functions persist across calls.

        Args:
            code: The Python code to execute.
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
        """The hidden tests on the session the student leaves behind. Logged only, never in the loss."""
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-policy distillation on whole episodes of the coding agent.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit3-distill-env", help="Name of this run in Trackio.")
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


def build_config(args: argparse.Namespace) -> DistillationConfig:
    return DistillationConfig(
        output_dir=args.model.split("/")[-1].lower() + "-distill-env",
        model_init_kwargs={"dtype": "bfloat16"},
        teacher_model_init_kwargs={"dtype": "bfloat16"},
        # Same limits as the course evaluation harness: at most six rounds of code run per episode
        # (TRL then allows one last model turn).
        max_tool_calling_iterations=6,
        # The budget of the whole episode, model turns and tool results together.
        max_completion_length=4096,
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
    )


def main() -> None:
    args = parse_args()
    # The coding environment runs the student's code, inside this job and without tokens.
    _, _env_server = start_local_env(max_sessions=MAX_SESSIONS)

    # Same training problems as Units 2, 4 and 5: MBPP `full` train + validation. The tests go to
    # the environment's reset, which keeps them for get_reward.
    dataset = concatenate_datasets(
        [load_dataset("google-research-datasets/mbpp", "full", split=s) for s in ("train", "validation")]
    )
    dataset = dataset.map(
        lambda row: {
            "prompt": [
                {"role": "user", "content": TASK_TEMPLATE.format(task=row["text"], example_test=row["test_list"][0])}
            ],
            "tests": row["test_list"],
            "test_imports": [row["test_setup_code"]] if row["test_setup_code"] else [],
        },
        remove_columns=dataset.column_names,
    )

    trainer = DistillationTrainer(
        model=args.model,
        teacher_model=args.teacher,
        train_dataset=dataset,
        environment_factory=MBPPEnv,
        args=build_config(args),
    )
    trainer.train()
    if args.push_to:
        trainer.push_to_hub(tags=["training-agents-course"])
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[distill] pushed to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
