# /// script
# dependencies = [
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "openai==3.51.0",
#     "datasets==5.2.0",
#     "openenv==0.14.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.14.0#subdirectory=envs/coding_env",
# ]
# ///

"""
Unit 2: collect agent traces from a stronger teacher model to use for supervised fine-tuning.

The teacher solves MBPP training problems with the same run_python harness the course evaluates
with (same prompt, same tool, same turn limit). Each problem is attempted several times, and only
the trajectories whose final function passes every hidden test are kept. The result is a dataset
with `messages` and `tools` columns, the format TRL's SFTTrainer expects for tool calling.

Training problems come from MBPP's `full` train and validation splits, which don't overlap with
the `sanitized` test split the course evaluates on.

hf jobs uv run \
  --flavor h200 \
  --timeout 1h \
  -s HF_TOKEN \
  scripts/unit2/generate_traces.py \
  --teacher Qwen/Qwen3-32B \
  --samples-per-problem 4 \
  --push-to <you>/mbpp-teacher-traces
"""

import argparse
import re
import concurrent.futures
import json
import os
import subprocess
import sys
import time

from datasets import Dataset, concatenate_datasets, load_dataset
from openai import OpenAI

from coding_env import CodeAction, CodingEnv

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
    parser = argparse.ArgumentParser(description="Collect teacher traces on MBPP training problems.")
    parser.add_argument("--teacher", type=str, required=True)
    parser.add_argument("--env-url", type=str, default="local", help="Coding environment URL, or `local` to start one inside the job (default).")
    parser.add_argument("--samples-per-problem", type=int, default=4)
    parser.add_argument("--num-problems", type=int, default=None, help="Limit the number of problems (smoke tests).")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub dataset to push the traces to.")
    parser.add_argument(
        "--first-turn-only",
        action="store_true",
        help="Keep only the task and the teacher's first turn of every attempt, solved or not (a control for Unit 3).",
    )
    return parser.parse_args()


def load_problems(num_problems: int | None) -> list[dict]:
    full = concatenate_datasets(
        [load_dataset("google-research-datasets/mbpp", "full", split=s) for s in ("train", "validation")]
    )
    problems = [
        {
            "task_id": row["task_id"],
            "prompt": row["text"],
            "test_list": row["test_list"],
            "setup": row["test_setup_code"],
        }
        for row in full
    ]
    return problems[:num_problems] if num_problems else problems


def run_one(client: OpenAI, teacher: str, problem: dict, args: argparse.Namespace) -> dict:
    env = CodingEnv(base_url=args.env_url, message_timeout_s=300).sync()
    messages = [
        {
            "role": "user",
            "content": TASK_TEMPLATE.format(task=problem["prompt"], example_test=problem["test_list"][0]),
        }
    ]
    try:
        env.reset()
        for _ in range(args.max_turns):
            response = client.chat.completions.create(
                model=teacher,
                messages=messages,
                tools=TOOLS,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            message = response.choices[0].message
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                break
            for call in message.tool_calls:
                try:
                    code = json.loads(call.function.arguments)["code"]
                    result = env.step(CodeAction(code=code))
                    output = (result.observation.stdout or "") + (result.observation.stderr or "")
                    if not output.strip():
                        output = f"(no output, exit_code={result.observation.exit_code})"
                except Exception as e:
                    output = f"(tool error: {type(e).__name__})"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output[:1000]})
        if problem["setup"]:
            env.step(CodeAction(code=problem["setup"]))
        passed = sum(env.step(CodeAction(code=t)).observation.exit_code == 0 for t in problem["test_list"])
        reward = passed / len(problem["test_list"])
    finally:
        try:
            env.close()
        except Exception:
            pass
    return {"task_id": problem["task_id"], "messages": messages, "reward": reward}


def to_sft_messages(messages: list[dict]) -> list[dict]:
    """Keep only the fields the chat template needs, with tool-call arguments as dicts."""
    out = []
    for m in messages:
        if m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": c["function"]["name"],
                            "arguments": json.loads(c["function"]["arguments"]),
                        },
                    }
                    for c in m["tool_calls"]
                ]
            out.append(msg)
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def redact(messages: list[dict]) -> list[dict]:
    """Replace anything that looks like a credential before the traces leave the job."""
    text = json.dumps(messages)
    for key, value in os.environ.items():
        if re.search(r"TOKEN|KEY|SECRET|PASSWORD", key, re.I) and len(value) >= 8:
            text = text.replace(value, "<REDACTED>")
    return json.loads(SECRET_PATTERN.sub("<REDACTED>", text))


def main() -> None:
    args = parse_args()
    if args.env_url == "local":
        args.env_url, _env_server = start_local_env(max_sessions=args.concurrency)
    problems = load_problems(args.num_problems)
    jobs = [p for p in problems for _ in range(args.samples_per_problem)]

    # FlashInfer's sampler and DeepGEMM need CUDA tooling the default HF Jobs image doesn't ship.
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0"}
    cmd = ["vllm", "serve", args.teacher, "--port", "8000", "--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
    server_log = open("vllm_server.log", "w")
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, env=env)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    try:
        for _ in range(120):
            time.sleep(10)
            if server.poll() is not None:
                break
            try:
                client.models.list()
                break
            except Exception:
                continue
        try:
            client.models.list()
        except Exception:
            with open("vllm_server.log") as f:
                lines = f.readlines()
            print("".join(l for l in lines if "ERROR" in l or "Error" in l)[-6000:], flush=True)
            raise RuntimeError(f"vLLM server for {args.teacher} never came up")

        print(f"[traces] {args.teacher}: {len(problems)} problems x {args.samples_per_problem} samples", flush=True)
        start = time.time()
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [pool.submit(run_one, client, args.teacher, p, args) for p in jobs]
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    results.append(future.result())
                except Exception as e:
                    print(f"[traces] attempt failed: {type(e).__name__}: {e}", flush=True)
                if i % 100 == 0:
                    solved = sum(r["reward"] == 1.0 for r in results)
                    print(f"[traces] {i}/{len(jobs)} attempts, {solved} fully solved", flush=True)
    finally:
        server.terminate()
        server.wait(timeout=60)

    if args.first_turn_only:
        # Off-policy counterpart of Unit 3's first-turn distillation: the teacher's first turn, unfiltered.
        kept = [{**r, "messages": r["messages"][:2]} for r in results if len(r["messages"]) >= 2]
    else:
        kept = [r for r in results if r["reward"] == 1.0]
    if args.first_turn_only:
        print(f"[traces] keeping the first turn of all {len(kept)} attempts, solved or not", flush=True)
    tool_turns = [sum(m["role"] == "tool" for m in r["messages"]) for r in kept]
    print(
        f"[traces] done in {(time.time() - start) / 60:.1f} min: {len(kept)}/{len(results)} attempts fully solved, "
        f"{len({r['task_id'] for r in kept})}/{len(problems)} problems with at least one, "
        f"{sum(tool_turns) / max(len(kept), 1):.1f} tool calls per kept trace",
        flush=True,
    )

    dataset = Dataset.from_list(
        [
            {"task_id": r["task_id"], "messages": redact(to_sft_messages(r["messages"])), "tools": TOOLS}
            for r in kept
        ]
    )
    if args.push_to:
        # Last check before anything leaves the job: never push agent output that still looks like a secret.
        if any(SECRET_PATTERN.search(json.dumps(row["messages"])) for row in dataset):
            raise RuntimeError("possible secret in the traces, not pushing")
        dataset.push_to_hub(args.push_to, private=True)
        print(f"[traces] pushed {len(dataset)} traces to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
