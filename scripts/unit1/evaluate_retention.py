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
#     "openai==3.63.0",
#     "datasets==5.2.0",
# ]
# ///

"""
Unit 1, optional: check that training the coding agent didn't cost it an ability it wasn't trained on.

Runs each model on grade-school math word problems (GSM8K, the first `--num-problems` problems of
the `test` split, 500 by default), a task the course never trains on. There are no tools: the
problem goes in one chat message, with the model's chat template and thinking turned off as in
the course's evaluation, and the answer counts as correct when its final number equals the
reference answer. Each model is served with vLLM in turn. With several models, the `[compare]`
lines at the end compare every two of them problem by problem (paired differences, with a 95%
bootstrap interval over problems), as in evaluate.py.
"""

import argparse
import concurrent.futures
import os
import random
import re
import statistics
import subprocess
import time
from itertools import combinations

from datasets import load_dataset
from openai import OpenAI

PROMPT_TEMPLATE = """Solve this math problem. Reason step by step, then give the final answer on the last line as "Answer: <number>".

{question}"""

TURN_STATS = []  # (completion_tokens, truncated) per answer
BOOTSTRAP_DRAWS = 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GSM8K retention check, paired against the base model.")
    parser.add_argument("--models", nargs="+", required=True, help="Model ids or mounted paths to evaluate in turn. Put the base model first.")
    parser.add_argument("--num-problems", type=int, default=500, help="The first N problems of the GSM8K test split (1,319 in all).")
    parser.add_argument("--num-samples", type=int, default=3, help="Runs per problem, averaged. More runs, less noise.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Same as the course's evaluation.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max new tokens per answer.")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--print-samples", type=int, default=0, help="Print this many full answers per model.")
    parser.add_argument("--max-model-len", type=int, default=4096, help="vLLM context length.")
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Tokenizer to serve the models with, e.g. the base model's for a fine-tuned checkpoint.",
    )
    return parser.parse_args()


def to_number(text: str) -> float | None:
    """'1,234.50' -> 1234.5, or None if it isn't a number."""
    try:
        return float(text.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def final_number(answer: str) -> float | None:
    """The number after the last `Answer:`, or else the last number in the text."""
    tagged = re.findall(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", answer)
    numbers = tagged or re.findall(r"-?[\d,]*\.?\d+", answer)
    return to_number(numbers[-1]) if numbers else None


def solve_one(client: OpenAI, model: str, problem: dict, args: argparse.Namespace) -> tuple[float, str]:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT_TEMPLATE.format(question=problem["question"])}],
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    TURN_STATS.append((response.usage.completion_tokens, response.choices[0].finish_reason == "length"))
    answer = response.choices[0].message.content or ""
    predicted = final_number(answer)
    correct = predicted is not None and abs(predicted - problem["reference"]) < 1e-6
    return float(correct), answer


def _server_ready(client: OpenAI) -> bool:
    try:
        client.models.list()
        return True
    except Exception:
        return False


def evaluate_model(model: str, problems: list, args: argparse.Namespace) -> list[float]:
    cmd = ["vllm", "serve", model, "--port", "8000", "--max-model-len", str(args.max_model_len)]
    # Checkpoints saved with transformers v5 write a tokenizer config that older versions
    # (the one vLLM installs) can't read. Training doesn't change the tokenizer, so the base
    # model's tokenizer works for them.
    if args.tokenizer:
        cmd += ["--tokenizer", args.tokenizer]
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
        print(f"[eval] {model}: server up, evaluating {len(problems)} runs", flush=True)
        scores = [0.0] * len(problems)  # in the order of `problems`, so models can be compared problem by problem
        samples = []
        finished = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(solve_one, client, model, p, args): i for i, p in enumerate(problems)}
            for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
                i = futures[future]
                try:
                    scores[i], answer = future.result()
                    if len(samples) < args.print_samples:
                        samples.append((scores[i], problems[i], answer))
                except Exception as e:
                    print(f"[eval] problem failed: {type(e).__name__}: {e}", flush=True)
                finished.append(scores[i])
                if n % 250 == 0:
                    print(f"[eval] {model}: {n}/{len(problems)}, running mean {statistics.mean(finished):.4f}", flush=True)
        if TURN_STATS:
            tokens = statistics.mean(t for t, _ in TURN_STATS)
            truncated = sum(c for _, c in TURN_STATS)
            print(f"[eval] {model}: {tokens:.0f} tokens per answer on average, {truncated} of {len(TURN_STATS)} cut at --max-tokens", flush=True)
        for score, problem, answer in samples:
            print(f"\n[sample] {model} correct={score:.0f} reference={problem['reference']:g}\n{answer[-1500:]}", flush=True)
        return scores
    finally:
        server.terminate()
        server.wait(timeout=60)
        time.sleep(10)


def load_problems(num_problems: int) -> list[dict]:
    """The first `num_problems` GSM8K test problems, with the reference answer as a number."""
    test = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for i in range(min(num_problems, len(test))):
        reference = to_number(test[i]["answer"].split("####")[-1].strip())
        problems.append({"task_id": i, "question": test[i]["question"], "reference": reference})
    return problems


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
    test = load_problems(args.num_problems)
    print(f"[eval] problem set: GSM8K test, first {len(test)} problems", flush=True)
    problems = test * args.num_samples

    results = {}
    by_problem = {}
    for model in args.models:
        TURN_STATS.clear()
        start = time.time()
        scores = evaluate_model(model, problems, args)
        print(f"[eval] {model}: evaluated in {(time.time() - start) / 60:.1f} min", flush=True)
        results[model] = statistics.mean(scores)
        by_problem[model] = per_problem(problems, scores)
        print(f"[eval] RESULT {model}: GSM8K accuracy = {results[model]:.4f}", flush=True)

    print("\n[eval] FINAL COMPARISON", flush=True)
    for model, score in results.items():
        print(f"  {model}: {score:.4f}", flush=True)
    if len(by_problem) > 1:
        compare(by_problem)


if __name__ == "__main__":
    main()
