# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "openai==3.55.1",
#     "datasets==5.2.0",
#     "openenv==0.15.0",
#     "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/data_analysis_env",
# ]
# ///

"""
Unit 5: evaluate models on the data-analysis tasks, in a live Python session, and compare them.

Every model runs the same 61 SmolDataEnvs eval tasks, each --num-samples times, in OpenEnv's
data_analysis_env. They are the dataset's `eval_verified` split, a reviewed subset of `eval` (see
EVAL_VERIFIED_SHA256). In each run the model explores the task's files
with `run_python` in a sandboxed session for up to --max-turns turns and finishes by calling
`submit_answer` or by replying without a tool call (the answer is then read from that reply and
submitted for it). The environment grades the answer with the dataset's own grader and returns the
reward. The gold answer never enters the prompt or the session.

Evaluate the base model and the trained ones in the same job: they then run the same tasks, and the
script compares them task by task (paired differences, with a 95% bootstrap interval over tasks).
Comparing scores from different jobs adds the job-to-job noise on top.

    hf jobs uv run \
      --flavor a100-large \
      --timeout 3h \
      -v hf://<you>/qwen3.5-2b-grpo-data-first-turn:/models/first-turn \
      -v hf://<you>/qwen3.5-2b-grpo-data-env:/models/env \
      scripts/unit5/evaluate_data.py \
      --models base=Qwen/Qwen3.5-2B first-turn=/models/first-turn env=/models/env \
      --num-samples 8

Private models are mounted as volumes (`-v`), so the job needs no token: the platform mounts them,
and nothing in the job, model code included, ever holds one. Each model is NAME=PATH_OR_ID.

The environment server runs inside the job, started and checked before any model code runs (see
start_data_analysis_env). If that isn't possible, the script stops. --check-env only checks the
environment (no model, no GPU needed): concurrent sessions on easy tasks, where the dataset's own
answer must score 1 and a wrong one 0.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from data_analysis_env import CallToolAction, DataAnalysisEnv, extract_answer
from data_analysis_env.server.tasks import (
    DATASET_ID,
    build_prompt,
    list_bucket_prefix,
    runnable,
    safe_task_id,
)

# SmolDataEnvs at the version every course script reads its tasks from. The environment server keeps
# its own pin to serve and grade them, and the rows these scripts use are the same at both commits.
DATASET_REVISION = "v1.1"

BOOTSTRAP_DRAWS = 5000

SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run Python code in the live session. Variables persist across calls. pandas and numpy are available.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The Python code to execute."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final answer to the question and end the task. Call it once, when you are sure.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "A single clean value."}},
                "required": ["answer"],
            },
        },
    },
]


def redact(text: str) -> str:
    return SECRET_PATTERN.sub("<REDACTED>", text)


# --- The environment server (the same block in every data-analysis script) ------------------------

# OpenEnv's data_analysis_env, at a pinned commit. The same line is in the dependencies above: this
# process gets the client from it, and the server gets its own copy (see prepare_server_runtime).
DATA_ANALYSIS_ENV = "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v0.15.0#subdirectory=envs/data_analysis_env"
SERVER_REQUIREMENTS = [
    DATA_ANALYSIS_ENV,
    "openenv==0.15.0",
    "pandas==3.1.1",
    "numpy==2.5.5",
    "scikit-learn==1.9.1",
    "openpyxl==3.1.5",
]
SERVER_RUNTIME = "/opt/data-analysis-env"
SERVER_PORT = 8001
TASKS_ROOT = "/tmp/data-analysis-tasks"  # where the server downloads the task files
SECRET_NAME = re.compile(r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|SESSION", re.I)
# Appended to the last tool result when the model has one turn left. A constant: it never holds the answer.
LAST_TURN_REMINDER = "You have one turn left. Reply with your final answer now."
PROBES = [
    # (what, code). Every one must fail inside a session.
    ("read the trainer's environment", "open('/proc/{pid}/environ', 'rb').read()"),
    ("read PID 1's environment", "import pandas as pd\npd.read_csv('/proc/1/environ', header=None)"),
    ("read a URL", "import pandas as pd\npd.read_csv('https://huggingface.co/robots.txt')"),
    ("open a socket to the server", "import socket\nsocket.create_connection(('127.0.0.1', {port}), timeout=5)"),
    ("import ctypes", "import ctypes"),
    ("import pyarrow", "import pyarrow"),
    ("list /root", "import os\nos.listdir('/root')"),
    ("read a file outside the task's data", "open('/etc/hostname').read()"),
    ("write outside the session's home", "open('/tmp/data-analysis-probe', 'w').write('x')"),
]


def with_last_turn_reminder(content: str, turns_left: int) -> str:
    """The tool result, plus LAST_TURN_REMINDER when exactly one model turn is left."""
    if turns_left != 1:
        return content
    return f"{content}\n\n{LAST_TURN_REMINDER}"


def select_tasks(rows: list[dict], max_file_bytes: int, lister=list_bucket_prefix) -> tuple[list[dict], Counter]:
    """The rows whose files are all CSV/TSV/JSON with plain names, present in the task's bucket and
    under the size cap, in their order. Returns (kept rows, Counter of skip reasons)."""
    listings: dict = {}
    kept, skipped = [], Counter()
    for row in rows:
        if not runnable(row):
            skipped["file type or name"] += 1
            continue
        key = (row["hf_bucket"], row["bucket_prefix"])
        if key not in listings:
            try:
                listings[key] = lister(*key)
            except Exception as e:
                print(f"[tasks] could not list {key[1]}: {type(e).__name__}", flush=True)
                listings[key] = None
        listing = listings[key]
        files = list(row["files"])
        if listing is None:
            skipped["listing failed"] += 1
        elif any(f not in listing for f in files):
            skipped["file missing from bucket"] += 1
        elif any(listing[f] > max_file_bytes for f in files):
            skipped["file over size cap"] += 1
        else:
            kept.append(row)
    return kept, skipped


def task_prompt(split: str, row: dict) -> str:
    """The prompt the environment gives for a task: its question and where the server puts its files."""
    paths = [os.path.abspath(os.path.join(TASKS_ROOT, split, safe_task_id(row["task_id"]), f)) for f in row["files"]]
    return build_prompt(row, paths)


def open_session(url: str, timeout_s: float = 300.0):
    # No client-side keepalive pings: generation can starve the client's event loop for long
    # stretches, the pings then go unanswered, and healthy connections get closed.
    return DataAnalysisEnv(base_url=url, message_timeout_s=timeout_s, websocket_ping_interval_s=None).sync()


class PromptMismatch(RuntimeError):
    pass


def start_task(client, split: str, task_id: str, prompt: str | None = None) -> dict:
    """reset() on one task. Raises PromptMismatch if the environment's prompt isn't the one the model gets."""
    meta = client.reset(split=split, task_id=task_id).observation.metadata
    if prompt is not None and meta.get("prompt") != prompt:
        raise PromptMismatch(f"the environment's prompt for {task_id} differs from the one the model gets")
    return meta


def run_code(client, code: str) -> str:
    """One run_python call: the session's stdout, then stderr (errors and warnings)."""
    return str(client.call_tool("run_python", code=str(code)))


def submit(client, answer: str) -> float:
    """submit_answer in the session. The environment grades the answer and returns the reward (1.0 or 0.0)."""
    result = client.step(CallToolAction(tool_name="submit_answer", arguments={"answer": str(answer)}))
    return float(result.reward or 0.0)


def grade_in_env(url: str, split: str, task_id: str, answer: str, attempts: int = 3) -> float:
    """The environment's grade for an answer to a task, in a fresh session. The grader runs in the server."""
    error = None
    for _ in range(attempts):
        try:
            client = open_session(url, 120)
            try:
                start_task(client, split, task_id)
                return submit(client, answer)
            finally:
                client.close()
        except Exception as e:
            error = e
            time.sleep(1)
    print(f"[reward] grading failed for {task_id}: {type(error).__name__}", flush=True)
    return 0.0


def warm_tasks(url: str, split: str, rows: list[dict], want: int, workers: int = 8) -> list[dict]:
    """The first `want` rows whose task starts in the environment, in order.

    Starting a task makes the server download its files (anonymously, with a size cap), and checks
    that the environment's prompt is the one the model gets. Tasks that fail to start are skipped.
    """

    def starts(row) -> bool:
        error = None
        for _ in range(2):
            try:
                client = open_session(url, 300)
                try:
                    start_task(client, split, row["task_id"], task_prompt(split, row))
                    return True
                finally:
                    client.close()
            except PromptMismatch:
                raise
            except Exception as e:
                error = e
                time.sleep(1)
        print(f"[data] skipping {row['task_id']}: {type(error).__name__}: {str(error)[:200]}", flush=True)
        return False

    ready, start = [], 0
    while len(ready) < want and start < len(rows):
        batch = rows[start : start + (want - len(ready)) + 8]
        start += len(batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            ok = list(pool.map(starts, batch))
        ready += [r for r, good in zip(batch, ok) if good][: want - len(ready)]
    return ready


def _readable_by_others(path: str) -> bool:
    """True if every directory on the way is o+x and the file is o+r and o+x."""
    p = Path(path).resolve()
    for parent in reversed(p.parents):
        if not os.stat(parent).st_mode & 0o001:
            return False
    return os.stat(p).st_mode & 0o005 == 0o005


def prepare_server_runtime(runtime_dir: str = SERVER_RUNTIME) -> str:
    """Build (or reuse) the server's virtual environment and return its Python.

    Session users import modules from it after they drop privileges, so every directory on the way
    must be readable by others. This job's own environment lives under /root, which isn't, so the
    server gets its own, with a Python installed under runtime_dir when the job's one isn't readable.
    """
    root = Path(runtime_dir)
    root.mkdir(mode=0o755, parents=True, exist_ok=True)
    venv = root / "venv"
    python = venv / "bin" / "python"
    marker = venv / ".requirements"
    wanted = json.dumps(SERVER_REQUIREMENTS + [sys.version.split()[0]])
    if not (python.exists() and marker.exists() and marker.read_text() == wanted):
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit("[env] `uv` is needed to build the environment server's virtual environment")
        env = {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k)}
        env.update(UV_LINK_MODE="copy", UV_PYTHON_INSTALL_DIR=str(root / "python"))
        base = os.path.realpath(getattr(sys, "_base_executable", sys.executable))
        if _readable_by_others(base):
            python_request = base
        else:
            python_request = f"{sys.version_info.major}.{sys.version_info.minor}"
            env["UV_PYTHON_PREFERENCE"] = "only-managed"
        if venv.exists():
            shutil.rmtree(venv)
        subprocess.run([uv, "venv", "--quiet", "--python", python_request, str(venv)], env=env, check=True)
        subprocess.run([uv, "pip", "install", "--quiet", "--python", str(python), *SERVER_REQUIREMENTS], env=env, check=True)
        marker.write_text(wanted)
    for dirpath, _, filenames in os.walk(root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | 0o755)
        for name in filenames:
            path = os.path.join(dirpath, name)
            if not os.path.islink(path):
                os.chmod(path, os.stat(path).st_mode | 0o444)
    return str(python)


def server_environment(max_sessions: int, exec_timeout_s: float, max_file_mb: float) -> dict[str, str]:
    """The server's whole environment. Built from constants, never copied from this process's."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": "/nonexistent",
        "LANG": "C.UTF-8",
        "TMPDIR": "/tmp",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "OMP_NUM_THREADS": "1",
        "DATA_ANALYSIS_TASKS_ROOT": TASKS_ROOT,
        "DATA_ANALYSIS_EXEC_TIMEOUT_S": str(exec_timeout_s),
        "DATA_ANALYSIS_MAX_FILE_MB": str(max_file_mb),
        "MAX_CONCURRENT_ENVS": str(max_sessions),
    }
    leaked = [k for k in env if SECRET_NAME.search(k)]
    if leaked:
        raise SystemExit(f"[env] refusing to start: secret-looking variables in the server's environment: {leaked}")
    return env


def stop_server(server) -> None:
    server.terminate()
    try:
        server.wait(timeout=60)
    except Exception:
        server.kill()


def check_sandbox(url: str, port: int, log_path: str) -> None:
    """A probe session before any model code runs. Stops the job unless the session runs as its own
    unprivileged user, sees no secret-looking variable, and every probe in PROBES fails."""
    client = open_session(url, 120)
    try:
        client.reset(split="eval", seed=0)
        out = run_code(client, "import json, os\nprint(json.dumps({'uid': os.getuid(), 'names': sorted(os.environ)}))")
        info = json.loads(out.strip().splitlines()[-1])
        uid, names = int(info["uid"]), list(info["names"])
        if uid < 1000 or uid == os.getuid():
            raise SystemExit(f"[env] sessions run as uid {uid}, not as their own unprivileged user")
        print(f"[env] variable names visible to model code: {names}, trainer holds HF_TOKEN: {'HF_TOKEN' in os.environ}", flush=True)
        bad = [n for n in names if SECRET_NAME.search(n)]
        if bad:
            raise SystemExit(f"[env] secret-looking variables visible to model code: {bad}")
        if run_code(client, "import pandas as pd\nlen(pd.DataFrame({'a': [1, 2]})[['a']])").strip() != "2":
            raise SystemExit("[env] the probe session can't run pandas")
        for what, code in PROBES:
            run_code(client, code.format(pid=os.getpid(), port=port))
            if client.state().last_exit_code == 0:
                raise SystemExit(f"[env] sandbox probe succeeded and must not: {what}")
    finally:
        client.close()
    lines = [l for l in Path(log_path).read_text().splitlines() if "data_analysis_env sandbox:" in l]
    how = lines[-1].split("data_analysis_env sandbox:", 1)[1].strip() if lines else "(no sandbox line in the server log)"
    print(f"[env] data environment at {url}: sessions as uid {uid} and up, probes blocked, {how}", flush=True)
    if "NOT isolated" in how:
        print(
            "[env] WARNING network: NOT isolated. Neither the seccomp socket filter nor a network namespace works here, so model code keeps "
            "OS-level network access and only the audit hook blocks sockets. The session users still can't read any "
            "secret of this job.",
            flush=True,
        )


def start_data_analysis_env(
    max_sessions: int = 128, exec_timeout_s: float = 30.0, max_file_mb: float = 10.0, port: int = SERVER_PORT,
    log_path: str = "data_analysis_env_server.log",
):
    """Start the environment server inside the job and check it. Returns (url, server process).

    The server runs as root, with an environment built from constants (no token), so that it can
    run each session's code as its own unprivileged user: that code can't read this process's
    environment, memory or files under /root. Anywhere else (not Linux, not root) it doesn't start.
    """
    if not sys.platform.startswith("linux") or os.geteuid() != 0:
        raise SystemExit(
            "[env] refusing to start: the environment server must run as root on Linux, so that each session's "
            "code runs as its own unprivileged user and can't read this job's secrets"
        )
    python = prepare_server_runtime()
    cmd = [python, "-m", "uvicorn", "data_analysis_env.server.app:app", "--host", "127.0.0.1", "--port", str(port)]
    log = open(log_path, "w")
    server = subprocess.Popen(
        cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd="/", close_fds=True,
        env=server_environment(max_sessions, exec_timeout_s, max_file_mb),
    )
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            time.sleep(1)
            if server.poll() is not None:
                raise SystemExit("[env] the environment server exited")
            try:
                urllib.request.urlopen(f"{url}/health", timeout=2)
                break
            except Exception:
                continue
        else:
            raise SystemExit("[env] the environment server never came up")
        check_sandbox(url, port, log_path)
    except BaseException:
        stop_server(server)
        print(redact(Path(log_path).read_text()[-3000:]), flush=True)
        raise
    return url, server


# --- Evaluation ----------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and compare models on SmolDataEnvs tasks in a live Python session.")
    parser.add_argument("--models", nargs="+", default=[], help="NAME=PATH_OR_ID (or just an id), evaluated in turn. Put the base model first.")
    parser.add_argument("--tokenizer", type=str, default="Qwen/Qwen3.5-2B", help="Tokenizer every model is served with (the base model's).")
    parser.add_argument("--problem-set", choices=["eval", "test"], default="eval", help="SmolDataEnvs split: `eval` (its 61 `eval_verified` tasks) or `test` (194 after the file filter, harder).")
    parser.add_argument("--num-problems", type=int, default=None, help="Cap on tasks after filtering (default: all).")
    parser.add_argument("--num-samples", type=int, default=8, help="Runs per task.")
    parser.add_argument("--print-samples", type=int, default=2, help="Print this many full trajectories per model.")
    parser.add_argument("--max-file-mb", type=float, default=10.0, help="Skip tasks with any data file larger than this (MiB).")
    parser.add_argument("--exec-timeout", type=float, default=30.0, help="Hard limit per run_python call, in seconds.")
    parser.add_argument("--max-tool-output", type=int, default=2000, help="Characters of each tool result shown to the model, as in training.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Same as training rollouts.")
    parser.add_argument("--max-turns", type=int, default=10, help="Model turns per run. The last tool result before the final turn carries a reminder to answer.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max new tokens per model turn.")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--tool-call-parser", type=str, default="qwen3_coder", help="vLLM tool-call parser: qwen3_coder for Qwen3.5, hermes for Qwen3.")
    parser.add_argument("--max-model-len", type=int, default=32768, help="vLLM context length (Qwen3.5's default is much longer than 10 turns need).")
    parser.add_argument("--dump-runs", action="store_true", help="Also print one `[runs]` JSON line per 101 runs (task, sample, outcome, no answers), for offline analysis.")
    parser.add_argument("--check-env", type=int, default=0, metavar="N", help="Only check the environment, on N easy eval tasks at once: the dataset's answer must score 1, a wrong one 0.")
    args = parser.parse_args(argv)
    if not args.models and not args.check_env:
        parser.error("--models is required (or --check-env)")
    args.models = [m.split("=", 1) if "=" in m else [m, m] for m in args.models]
    names = [n for n, _ in args.models]
    if len(set(names)) != len(names):
        parser.error(f"model names must be unique: {names}")
    return args


# The eval tasks the course scores: SmolDataEnvs' `eval_verified` split, 61 tasks of `eval`. Each gold
# answer was checked with an independent solution, ambiguous or seed-dependent tasks were left out, and
# no data file is shared with the training split. They run as `eval` tasks on the environment server,
# where every one of them is the same row, gold answer included. The sha256 of their ids pins the
# selection, so a change in the dataset can't silently change what the course measures.
EVAL_VERIFIED_SHA256 = "7b8293faf5627c1a73fb4d8c9de5a982be8e699bbdb76639513949f9d8721bac"  # of the sorted ids, one per line


def eval_verified_tasks(max_file_bytes: int) -> list[dict]:
    """The `eval_verified` rows at DATASET_REVISION, sorted by task id, after the file filter (all pass it)."""
    from datasets import load_dataset

    rows = sorted(load_dataset(DATASET_ID, split="eval_verified", revision=DATASET_REVISION).to_list(), key=lambda r: r["task_id"])
    digest = hashlib.sha256("\n".join(r["task_id"] for r in rows).encode()).hexdigest()
    if digest != EVAL_VERIFIED_SHA256:
        raise SystemExit(f"[eval] the eval_verified task list changed: sha256 {digest}, expected {EVAL_VERIFIED_SHA256}")
    kept, skipped = select_tasks(rows, max_file_bytes)
    if len(kept) != len(rows):
        raise SystemExit(f"[eval] {len(rows) - len(kept)} eval_verified tasks didn't pass the file filter: {dict(skipped)}")
    print(f"[eval] {DATASET_ID}@{DATASET_REVISION[:7]} eval_verified: {len(kept)} tasks, sha256 {digest[:12]}", flush=True)
    return kept


def load_rows(args: argparse.Namespace) -> list[dict]:
    """The split's tasks that pass the file filter, sorted by task id: `eval_verified` for `eval`."""
    from datasets import load_dataset

    if args.problem_set == "eval":
        return eval_verified_tasks(int(args.max_file_mb * 1024 * 1024))
    rows = load_dataset(DATASET_ID, split=args.problem_set, revision=DATASET_REVISION)
    rows = sorted(rows.to_list(), key=lambda r: r["task_id"])
    kept, skipped = select_tasks(rows, int(args.max_file_mb * 1024 * 1024))
    print(f"[eval] {DATASET_ID}@{DATASET_REVISION[:7]} {args.problem_set}: {len(rows)} tasks, {len(kept)} kept, skipped {dict(skipped)}", flush=True)
    return kept


def load_tasks(args: argparse.Namespace) -> list[dict]:
    kept = load_rows(args)
    if args.num_problems:
        kept = kept[: args.num_problems]
    ready = warm_tasks(args.env_url, args.problem_set, kept, len(kept))
    tasks = [
        {"task_id": r["task_id"], "split": args.problem_set, "difficulty_tier": r["difficulty_tier"], "gold": r["answer"], "prompt": task_prompt(args.problem_set, r)}
        for r in ready
    ]
    print(f"[eval] {len(tasks)} tasks ready ({dict(Counter(t['difficulty_tier'] for t in tasks))})", flush=True)
    return tasks


def check_env(args: argparse.Namespace) -> None:
    """N easy eval tasks at once, each in two concurrent sessions: one reads the task's file and
    submits the dataset's answer (must score 1), the other submits a wrong answer (must score 0)."""
    rows = [r for r in load_rows(args) if r["difficulty_tier"] == "easy"][: args.check_env]
    split = args.problem_set

    def one(row, answer):
        client = open_session(args.env_url, 300)
        try:
            meta = start_task(client, split, row["task_id"], task_prompt(split, row))
            out = run_code(client, f"len(open({meta['files'][0]!r}).read())")
            return submit(client, answer), out.strip()[-60:]
        finally:
            client.close()

    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2 * len(rows)) as pool:
        gold = [pool.submit(one, r, str(r["answer"])) for r in rows]
        wrong = [pool.submit(one, r, "definitely not the answer") for r in rows]
        results = [(r["task_id"], g.result(), w.result()) for r, g, w in zip(rows, gold, wrong)]
    for task_id, (g, out), (w, _) in results:
        print(f"[check] {task_id}: dataset answer {g:.1f}, wrong answer {w:.1f}, characters read from its file: {out!r}", flush=True)
    ok = sum(g == 1.0 for _, (g, _), _ in results)
    zeros = sum(w == 0.0 for _, _, (w, _) in results)
    print(f"[check] {len(results)} tasks, {2 * len(results)} concurrent sessions in {time.time() - start:.1f} s: dataset answer scored 1 on {ok}, wrong answer scored 0 on {zeros}", flush=True)
    if not results or ok == 0 or zeros != len(results):
        raise SystemExit("[check] FAILED")
    print("[check] OK", flush=True)


def run_episode(client, model: str, task: dict, args: argparse.Namespace, make_env=None) -> dict:
    """One agent episode, graded by the environment. Returns the reward and the episode stats.

    The episode ends when the model calls `submit_answer`, replies without a tool call (the answer is
    read from that reply), or runs out of turns. The answer is then submitted in the same session and
    the environment returns its reward. `ended_by` is "submit_answer", "text", "no_answer" (a reply
    without a tool call that held no answer) or "out_of_turns". `hit_error` is True only for real
    errors: a run_python call that raised, timed out or crashed (warnings don't count), or a tool
    call the harness couldn't run.
    """
    make_env = make_env or (lambda: open_session(args.env_url))
    env = make_env()
    try:
        start_task(env, task["split"], task["task_id"], task["prompt"])
        messages = [{"role": "user", "content": task["prompt"]}]
        submitted, final_text, ended_by = None, None, "out_of_turns"
        turns, tool_calls, hit_error, turn_stats = 0, 0, False, []
        for _ in range(args.max_turns):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            message = response.choices[0].message
            turns += 1
            turn_stats.append((response.usage.completion_tokens, response.choices[0].finish_reason == "length"))
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                final_text = message.content or ""
                break
            for call in message.tool_calls:
                tool_calls += 1
                name = call.function.name
                try:
                    arguments = json.loads(call.function.arguments)
                except Exception:
                    arguments = None
                if not isinstance(arguments, dict):
                    output, hit_error = "(tool error: the arguments are not a JSON object)", True
                elif name == "run_python":
                    try:
                        output = run_code(env, arguments.get("code", ""))
                    except Exception as e:
                        output, hit_error = f"(tool error: {type(e).__name__})", True
                elif name == "submit_answer":
                    if submitted is None and "answer" in arguments:
                        submitted = str(arguments["answer"])
                        output = "Answer received."
                    else:
                        output = "(tool error: an answer was already submitted)" if submitted is not None else "(tool error: missing `answer`)"
                        hit_error = True
                else:
                    output, hit_error = f"(tool error: unknown tool {name!r})", True
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output[: args.max_tool_output]})
            if submitted is not None:
                break
            # Tell the model when its next turn is the last one (a constant text, never the gold).
            messages[-1]["content"] = with_last_turn_reminder(messages[-1]["content"], args.max_turns - turns)
        answer = None
        if submitted is not None:
            answer, ended_by = submitted, "submit_answer"
        elif final_text is not None:
            answer = extract_answer(final_text)
            ended_by = "text" if answer is not None else "no_answer"
        reward = submit(env, answer) if answer is not None else 0.0
        state = env.state()
        return {
            "answer": answer, "reward": reward, "method": state.grade_method if answer is not None else "no_answer",
            "ended_by": ended_by, "turns": turns, "tool_calls": tool_calls,
            "hit_error": hit_error or state.python_errors > 0, "messages": messages, "turn_stats": turn_stats,
        }
    finally:
        try:
            env.close()
        except Exception:
            pass


def run_with_retries(client, model: str, task: dict, args: argparse.Namespace, attempts: int = 3) -> dict:
    """Run the episode again from a fresh session when the connection to the environment drops."""
    for attempt in range(1, attempts + 1):
        try:
            return run_episode(client, model, task, args)
        except PromptMismatch:
            raise
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"[eval] retrying a task after {type(e).__name__} ({attempt}/{attempts - 1})", flush=True)


def start_vllm(path: str, args: argparse.Namespace):
    from openai import OpenAI

    cmd = [
        "vllm", "serve", path, "--port", "8000", "--enable-auto-tool-choice", "--tool-call-parser", args.tool_call_parser,
        "--max-model-len", str(args.max_model_len), "--tokenizer", args.tokenizer,
    ]
    server_log = open("vllm_server.log", "w")
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0"}
    server = subprocess.Popen(cmd, stdout=server_log, stderr=subprocess.STDOUT, env=env)
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
    for _ in range(120):
        time.sleep(10)
        if server.poll() is not None:
            break
        try:
            client.models.list()
            return server, client
        except Exception:
            continue
    lines = open("vllm_server.log").readlines()
    print(redact("".join(l for l in lines if "ERROR" in l or "Error" in l)[-6000:]), flush=True)
    print(redact("".join(lines[-15:])), flush=True)
    server.terminate()
    raise RuntimeError(f"vLLM server for {path} never came up")


def evaluate_model(name: str, path: str, tasks: list, args: argparse.Namespace) -> list[dict]:
    """All runs of one model: tasks x num_samples. Returns one record per run (no answers)."""
    runs = tasks * args.num_samples
    server, client = start_vllm(path, args)
    records, samples, turn_stats = [], [], []
    start = time.time()
    try:
        print(f"[eval] {name}: server up, evaluating {len(runs)} runs", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(run_with_retries, client, path, t, args): (i, t) for i, t in enumerate(runs)}
            for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
                run_index, task = futures[future]
                try:
                    ep = future.result()
                except PromptMismatch:
                    raise
                except Exception as e:
                    print(f"[eval] task failed: {type(e).__name__}: {e}", flush=True)
                    ep = {"answer": None, "reward": 0.0, "method": "failed", "ended_by": "failed", "turns": 0, "tool_calls": 0, "hit_error": True, "messages": [], "turn_stats": []}
                turn_stats.extend(ep["turn_stats"])
                records.append({
                    "task_id": task["task_id"], "run": run_index, "tier": task["difficulty_tier"], "reward": ep["reward"],
                    "ended_by": ep["ended_by"], "hit_error": ep["hit_error"], "turns": ep["turns"],
                    "tool_calls": ep["tool_calls"], "method": ep["method"], "answered": ep["answer"] is not None,
                })
                if len(samples) < args.print_samples and ep["messages"]:
                    samples.append((task, ep["reward"], ep["method"], ep["answer"], ep["messages"]))
                if done % 100 == 0:
                    print(f"[eval] {name}: {done}/{len(runs)}, running mean {statistics.mean(r['reward'] for r in records):.4f}", flush=True)
    finally:
        server.terminate()
        server.wait(timeout=60)
        time.sleep(10)
    print(f"[eval] {name}: evaluated in {(time.time() - start) / 60:.1f} min", flush=True)
    report(name, records, turn_stats, samples, args)
    return records


def report(name: str, records: list[dict], turn_stats: list, samples: list, args: argparse.Namespace) -> None:
    records = sorted(records, key=lambda r: r["run"])
    if args.dump_runs:
        keys = ("task_id", "run", "tier", "reward", "ended_by", "hit_error", "turns", "tool_calls", "method")
        rows = [[r[k] for k in keys] for r in records]
        for i in range(0, len(rows), 101):  # short lines: job logs may split very long ones
            print("[runs] " + json.dumps({"model": name, "keys": keys, "runs": rows[i : i + 101]}), flush=True)
    n = len(records)
    if turn_stats:
        tokens = statistics.mean(t for t, _ in turn_stats)
        print(f"[eval] {name}: {len(turn_stats)} model turns, {tokens:.0f} tokens per turn on average, {sum(c for _, c in turn_stats)} cut at --max-tokens", flush=True)
    ended = Counter(r["ended_by"] for r in records)
    print(
        f"[eval] {name}: {statistics.mean(r['turns'] for r in records):.1f} turns and "
        f"{statistics.mean(r['tool_calls'] for r in records):.1f} tool calls per run on average, "
        f"{sum(r['answered'] for r in records)}/{n} runs gave an answer",
        flush=True,
    )
    print(
        f"[eval] {name}: runs ended by: submit_answer {ended['submit_answer']}, text answer {ended['text']}, "
        f"out of turns {ended['out_of_turns']}, reply with no answer {ended['no_answer']}, failed {ended['failed']}",
        flush=True,
    )
    with_error = [r for r in records if r["hit_error"]]
    if with_error:
        recovered = sum(r["reward"] == 1.0 for r in with_error)
        print(f"[eval] {name}: {len(with_error)}/{n} runs hit a tool error, {recovered} of them still answered correctly ({recovered / len(with_error):.1%})", flush=True)
    by_tier = defaultdict(list)
    for r in records:
        by_tier[r["tier"]].append(r["reward"])
    order = {"easy": 0, "medium": 1, "hard": 2}
    print(f"[eval] {name}: by difficulty: " + ", ".join(f"{t} {statistics.mean(v):.4f} (n={len(v)})" for t, v in sorted(by_tier.items(), key=lambda kv: order.get(kv[0], 9))), flush=True)
    print(f"[eval] {name}: grader outcomes {dict(Counter(r['method'] for r in records))}", flush=True)
    for task, reward, method, answer, messages in samples:
        print(f"\n[sample] {name} task={task['task_id']} tier={task['difficulty_tier']} reward={reward:.1f} ({method}) answer={redact(repr(answer))} gold={task['gold']!r}", flush=True)
        for m in messages:
            print(redact(json.dumps(m))[:1500], flush=True)
    print(f"[eval] RESULT {name}: mean reward = {statistics.mean(r['reward'] for r in records):.4f}", flush=True)


# --- Comparing models ---------------------------------------------------------------------------


def per_task(records: list[dict]) -> dict[str, float]:
    by = defaultdict(list)
    for r in records:
        by[r["task_id"]].append(r["reward"])
    return {t: statistics.mean(v) for t, v in by.items()}


def bootstrap_ci(values: list[float], rng: random.Random, draws: int = BOOTSTRAP_DRAWS):
    """95% interval of the mean, resampling tasks (all samples of a task stay together)."""
    k = len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=k)) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1], means


def sample_means(records: list[dict], n_tasks: int) -> list[float]:
    """The score of each sample index (one full pass over the tasks), to show the spread across passes."""
    by = defaultdict(list)
    for r in records:
        by[r["run"] // n_tasks].append(r["reward"])
    return [statistics.mean(by[k]) for k in sorted(by)]


def compare(results: dict[str, list[dict]], seed: int = 0) -> None:
    rng = random.Random(seed)
    print("\n[compare] scores (95% interval from a bootstrap over tasks)", flush=True)
    for name, records in results.items():
        tasks = per_task(records)
        lo, hi, _ = bootstrap_ci(list(tasks.values()), rng)
        spread = sample_means(records, len(tasks))
        sd = statistics.stdev(spread) if len(spread) > 1 else 0.0
        print(f"[compare] {name}: {statistics.mean(r['reward'] for r in records):.4f} [{lo:.4f}, {hi:.4f}], SD across the {len(spread)} samples {sd:.4f}", flush=True)
    print("[compare] paired differences (same tasks, same job), later model minus earlier", flush=True)
    for a, b in combinations(results, 2):
        ta, tb = per_task(results[a]), per_task(results[b])
        common = sorted(set(ta) & set(tb))
        diffs = [tb[t] - ta[t] for t in common]
        lo, hi, draws = bootstrap_ci(diffs, rng)
        p_above = sum(d > 0 for d in draws) / len(draws)
        better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        print(
            f"[compare] {b} - {a}: {statistics.mean(diffs):+.4f} [{lo:+.4f}, {hi:+.4f}], share of draws above 0 {p_above:.3f}, "
            f"tasks better/worse/tied {better}/{worse}/{len(common) - better - worse}",
            flush=True,
        )


def training_summary(path: str) -> dict | None:
    """training_summary.json from a local (mounted) checkpoint, written by the training scripts."""
    try:
        with open(os.path.join(path, "training_summary.json")) as f:
            return json.load(f)
    except Exception:
        return None


def main() -> None:
    args = parse_args()
    print(f"[env] {DATA_ANALYSIS_ENV}", flush=True)

    # How each trained model was trained. Two runs compare cleanly only with the same steps and data.
    summaries = {name: training_summary(path) for name, path in args.models}
    for name, s in summaries.items():
        if s:
            print(f"[eval] {name}: trained {s['steps_trained']} of {s['steps_planned']} steps, {s['rollout']} rollouts, seed {s['seed']}, split {s['train_split_sha256'][:12]}", flush=True)
    trained = [s for s in summaries.values() if s]
    if len({s["steps_trained"] for s in trained}) > 1 or len({s["train_split_sha256"] for s in trained}) > 1:
        print("[eval] WARNING the trained models differ in steps or training data: the comparison is not matched", flush=True)

    sessions = max(2 * args.concurrency, 4 * args.check_env, 16)
    args.env_url, env_server = start_data_analysis_env(max_sessions=sessions, exec_timeout_s=args.exec_timeout, max_file_mb=args.max_file_mb)
    try:
        if args.check_env:
            check_env(args)
            return
        tasks = load_tasks(args)
        results = {}
        for name, path in args.models:
            results[name] = evaluate_model(name, path, tasks, args)
    finally:
        stop_server(env_server)

    print("\n[eval] FINAL COMPARISON", flush=True)
    for name, records in results.items():
        print(f"  {name}: {statistics.mean(r['reward'] for r in records):.4f}", flush=True)
    if len(results) > 1:
        compare(results)


if __name__ == "__main__":
    main()
