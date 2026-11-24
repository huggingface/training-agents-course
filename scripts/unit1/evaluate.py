# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "openai==3.51.0",
#     "datasets==5.2.0",
#     "openenv==0.15.0",
#     "openenv-coding_env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/coding_env",
# ]
# ///

"""
Unit 1 hands-on: measure the baseline of the course's coding agent.

Runs each model on the MBPP sanitized test split (never used for training) with the
run_python tool loop of the coding environment, then runs the hidden tests in the same
session and reports the mean fraction of tests passed. Each model is served with vLLM in
turn, so the comparison is one number per model. With several models, the `[compare]` lines
at the end compare every two of them problem by problem (paired differences, with a 95%
bootstrap interval over problems).
"""

import argparse
import re
import concurrent.futures
import json
import os
import random
import statistics
import subprocess
import sys
import time
from itertools import combinations

from datasets import load_dataset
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

TURN_STATS = []  # (completion_tokens, truncated) per model turn, to compare thinking on and off
SAMPLES = []  # (score, messages) of the first runs, printed with --print-samples
RECOVERY = []  # (a tool call returned an error, score) per run, to measure recovery from mistakes
BOOTSTRAP_DRAWS = 5000

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run Python code in the live session. Variables and functions persist across calls.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "The Python code to execute."}
                },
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
    parser = argparse.ArgumentParser(description="Held-out MBPP eval with the coding env.")
    parser.add_argument("--models", nargs="+", required=True, help="Model ids to evaluate in turn.")
    parser.add_argument("--env-url", type=str, default="local", help="Coding environment URL, or `local` to start one inside the job (default).")
    parser.add_argument(
        "--problem-set",
        choices=["sanitized-test", "heldout"],
        default="sanitized-test",
        help="`sanitized-test`: the 257 problems the course uses. `heldout`: the 243 MBPP `full` test "
        "problems that aren't in it, which the course never shows (used to re-run certificate submissions).",
    )
    parser.add_argument("--num-problems", type=int, default=257)
    parser.add_argument("--num-samples", type=int, default=1, help="Runs per problem, averaged. More runs, less noise.")
    parser.add_argument("--stride", type=int, default=1, help="Take every n-th problem (sorted by task_id).")
    parser.add_argument("--print-samples", type=int, default=0, help="Print this many full trajectories per model.")
    parser.add_argument("--hf-overrides", type=str, default=None, help="JSON passed to vllm serve --hf-overrides.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Same as training rollouts.")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--enable-thinking", action="store_true", help="Let Qwen3 reason before each turn.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max new tokens per model turn.")
    parser.add_argument(
        "--tool-call-parser",
        type=str,
        default="hermes",
        help="vLLM tool-call parser for the model's format: hermes for Qwen3, qwen3_coder for Qwen3.5.",
    )
    parser.add_argument("--max-model-len", type=int, default=None, help="vLLM context length (lower it for models with a long default).")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer to serve the models with, e.g. the base model's for a fine-tuned checkpoint.",
    )
    return parser.parse_args()


def solve_with_retries(client: OpenAI, model: str, problem: dict, args: argparse.Namespace, attempts: int = 3) -> float:
    """Run solve_one again from a fresh session when the connection to the environment drops.

    A lost connection is a problem of the infrastructure, not of the model, so it shouldn't count as a failed problem.
    Only after the last attempt does the error reach the caller, which then scores the problem 0.
    """
    for attempt in range(1, attempts + 1):
        try:
            return solve_one(client, model, problem, args)
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"[eval] retrying a problem after {type(e).__name__} ({attempt}/{attempts - 1})", flush=True)


def solve_one(client: OpenAI, model: str, problem: dict, args: argparse.Namespace) -> float:
    env = CodingEnv(base_url=args.env_url, message_timeout_s=300).sync()
    try:
        env.reset()
        messages = [
            {
                "role": "user",
                "content": TASK_TEMPLATE.format(task=problem["prompt"], example_test=problem["test_list"][0]),
            }
        ]
        for _ in range(args.max_turns):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": args.enable_thinking}},
            )
            message = response.choices[0].message
            TURN_STATS.append((response.usage.completion_tokens, response.choices[0].finish_reason == "length"))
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
        for imp in problem["test_imports"]:
            env.step(CodeAction(code=imp))
        passed = 0
        for test in problem["test_list"]:
            result = env.step(CodeAction(code=test))
            passed += int(result.observation.exit_code == 0)
        score = passed / len(problem["test_list"])
        hit_error = any(m.get("role") == "tool" and ("Error" in m["content"] or "Traceback" in m["content"]) for m in messages)
        RECOVERY.append((hit_error, score))
        if len(SAMPLES) < args.print_samples:
            SAMPLES.append((score, messages))
        return score
    finally:
        try:
            env.close()
        except Exception:
            pass


def _server_ready(client: OpenAI) -> bool:
    try:
        client.models.list()
        return True
    except Exception:
        return False


def evaluate_model(model: str, problems: list, args: argparse.Namespace) -> list[float]:
    cmd = ["vllm", "serve", model, "--port", "8000", "--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser]
    if args.max_model_len:
        cmd += ["--max-model-len", str(args.max_model_len)]
    if args.enable_thinking:
        cmd += ["--reasoning-parser", "qwen3"]
    # Checkpoints saved with transformers v5 write a tokenizer config that older versions
    # (the one vLLM installs) can't read. Training doesn't change the tokenizer, so the base
    # model's tokenizer works for them.
    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]
    if args.hf_overrides:
        cmd += ["--hf-overrides", args.hf_overrides]
    server_log = open("vllm_server.log", "w")
    # FlashInfer's sampler and DeepGEMM (used on H100/H200) need extra CUDA tooling that the
    # default HF Jobs image doesn't ship. vLLM's defaults without them work everywhere.
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0"}
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, env=env)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    try:
        for _ in range(120):
            time.sleep(10)
            if server.poll() is not None:  # the server process died, stop waiting
                break
            try:
                client.models.list()
                break
            except Exception:
                continue
        if server.poll() is not None or not _server_ready(client):
            with open("vllm_server.log") as f:
                lines = f.readlines()
            print("".join(l for l in lines if "ERROR" in l or "Error" in l)[-6000:], flush=True)
            print("".join(lines[-15:]), flush=True)
            raise RuntimeError(f"vLLM server for {model} never came up")
        print(f"[eval] {model}: server up, evaluating {len(problems)} problems", flush=True)
        scores = [0.0] * len(problems)  # in the order of `problems`, so models can be compared problem by problem
        finished = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {
                pool.submit(solve_with_retries, client, model, p, args): i
                for i, p in enumerate(problems)
            }
            for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    scores[futures[future]] = future.result()
                except Exception as e:
                    print(f"[eval] problem failed: {type(e).__name__}: {e}", flush=True)
                finished.append(scores[futures[future]])
                if i % 25 == 0:
                    print(f"[eval] {model}: {i}/{len(problems)}, running mean {statistics.mean(finished):.4f}", flush=True)
        return scores
    finally:
        server.terminate()
        server.wait(timeout=60)
        time.sleep(10)


def load_problems(problem_set: str):
    """The MBPP problems to evaluate on, with the fields of the `sanitized` config.

    `heldout` is the MBPP `full` test split minus the sanitized test problems: 243 problems
    (task_ids 11-510) that the course neither evaluates on nor trains on (training uses the
    `full` train and validation splits, task_ids 511-974). Their descriptions weren't
    hand-cleaned like the sanitized ones, so scores are lower; compare against the base model
    on the same set, never against sanitized-test numbers.
    """
    sanitized = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    if problem_set == "sanitized-test":
        return sanitized
    seen = set(sanitized["task_id"])
    full = load_dataset("google-research-datasets/mbpp", "full", split="test")
    full = full.filter(lambda p: p["task_id"] not in seen)
    return full.map(
        lambda p: {
            "prompt": p["text"],
            "test_imports": [p["test_setup_code"]] if p["test_setup_code"].strip() else [],
        },
        remove_columns=["text", "test_setup_code", "challenge_test_list"],
    )


def bootstrap_ci(values: list[float], rng: random.Random, draws: int = BOOTSTRAP_DRAWS):
    """95% interval of the mean, resampling tasks (all samples of a task stay together)."""
    k = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=k)) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1], means


def per_problem(problems: list, scores: list[float]) -> dict[int, float]:
    """Mean score of each problem over its samples."""
    by = {}
    for p, score in zip(problems, scores):
        by.setdefault(p["task_id"], []).append(score)
    return {t: statistics.mean(s) for t, s in by.items()}


def compare(results: dict[str, dict[int, float]], seed: int = 0) -> None:
    """Every two models on the same problems: the mean of the per-problem differences, with its 95% interval."""
    rng = random.Random(seed)
    print("\n[compare] paired differences (same problems, same job), later model minus earlier", flush=True)
    for a, b in combinations(results, 2):
        ta, tb = results[a], results[b]
        common = sorted(set(ta) & set(tb))
        diffs = [tb[t] - ta[t] for t in common]
        lo, hi, draws = bootstrap_ci(diffs, rng)
        p_above = sum(d > 0 for d in draws) / len(draws)
        better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        print(
            f"[compare] {b} - {a}: {statistics.mean(diffs):+.4f} [{lo:+.4f}, {hi:+.4f}], share of draws above 0 {p_above:.3f}, "
            f"problems better/worse/tied {better}/{worse}/{len(common) - better - worse}",
            flush=True,
        )


def main() -> None:
    args = parse_args()
    if args.env_url == "local":
        args.env_url, _env_server = start_local_env(max_sessions=args.concurrency)
    test = load_problems(args.problem_set)
    print(f"[eval] problem set: {args.problem_set} ({len(test)} problems)", flush=True)
    test = test.sort("task_id").select(range(0, len(test), args.stride))
    problems = [test[i] for i in range(min(args.num_problems, len(test)))] * args.num_samples

    results = {}
    by_problem = {}
    for model in args.models:
        TURN_STATS.clear()
        SAMPLES.clear()
        RECOVERY.clear()
        start = time.time()
        scores = evaluate_model(model, problems, args)
        print(f"[eval] {model}: evaluated in {(time.time() - start) / 60:.1f} min", flush=True)
        if TURN_STATS:
            tokens = statistics.mean(t for t, _ in TURN_STATS)
            truncated = sum(c for _, c in TURN_STATS)
            print(f"[eval] {model}: {len(TURN_STATS)} model turns, {tokens:.0f} tokens per turn on average, {truncated} cut at --max-tokens", flush=True)
        with_error = [score for hit, score in RECOVERY if hit]
        if with_error:
            recovered = sum(score == 1.0 for score in with_error)
            print(
                f"[eval] {model}: {len(with_error)}/{len(RECOVERY)} runs hit a tool error, "
                f"{recovered} of them still passed every test ({recovered / len(with_error):.1%})",
                flush=True,
            )
        for score, messages in SAMPLES:
            print(f"\n[sample] {model} score={score:.2f}", flush=True)
            for m in messages:
                print(re.sub(r"hf_[A-Za-z0-9]{30,}", "<REDACTED>", json.dumps(m))[:1500], flush=True)
        results[model] = statistics.mean(scores)
        by_problem[model] = per_problem(problems, scores)
        print(f"[eval] RESULT {model}: mean fraction of hidden tests passed = {results[model]:.4f}", flush=True)

    print("\n[eval] FINAL COMPARISON", flush=True)
    for model, score in results.items():
        print(f"  {model}: {score:.4f}", flush=True)
    if len(by_problem) > 1:
        compare(by_problem)


if __name__ == "__main__":
    main()
