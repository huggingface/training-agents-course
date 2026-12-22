# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "trl[vllm,kernels]==1.20.0",
#     "vllm==0.35.0",
#     "transformers==5.25.1",
#     "torch==2.14.0",
#     "datasets==5.2.0",
#     "trackio==0.47.0",
#     "kernels==0.19.3",
#     "openenv==1.1.0",
#     "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v1.1.0#subdirectory=envs/data_analysis_env",
#     "flash-linear-attention==0.6.2",  # fast kernels for Qwen3.5's gated DeltaNet layers (else a slow PyTorch fallback)
# ]
# ///

"""
Unit 6: the Unit 5 data-analysis agent, trained asynchronously.

Same environment, prompt, tools and turn limit as Unit 5, but with `AsyncGRPOTrainer`: a vLLM server
on one GPU generates episodes all the time while the trainer on the other GPU updates the model, and
new weights are sent to vLLM after every step. Long, uneven episodes no longer leave the trainer idle
while it waits for the slowest one.

Each episode is a question about real data files (SmolDataEnvs), in OpenEnv's data_analysis_env. The
model explores them with `run_python` in a sandboxed Python session for up to 10 turns and finishes
with `submit_answer` or a reply without a tool call. The answer is read from the episode the way the
course evaluation reads it and submitted to the environment, which grades it with the dataset's own
grader and returns the reward.

One two-GPU job starts everything: the environment server, vLLM on GPU 1 and the trainer on GPU 0.

hf jobs uv run \
  --flavor h200x2 \
  --timeout 2h \
  -s HF_TOKEN \
  scripts/unit6/train_async_grpo_data.py \
  --push-to <you>/qwen3.5-2b-async-grpo-data

Security: model-written code runs in the environment server's sessions, each as its own unprivileged
user, and the server's environment is built from constants, so that code can't read this job's token
(a probe session checks it before training and the script stops otherwise). The token stays in the
trainer, which uses it only to push the model, and every file is scanned for secrets before the push.
Episodes are never logged to Trackio.
"""

import os

# The trainer uses GPU 0. vLLM gets GPU 1 (set on its own process below).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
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

MAX_FILE_BYTES = 10 * 1024 * 1024  # tasks with a bigger data file are skipped
MAX_TOOL_OUTPUT = 2000  # characters of each tool result the model sees, as in evaluate_data.py
MAX_TURNS = 10  # model turns per episode, as in evaluate_data.py
PER_DATASET = 6  # training tasks per Kaggle dataset, so a few big datasets don't dominate
SPLIT_SEED = 0
# sha256 of the training task ids, in order, that build_train_split() gives (the same split as Unit 5).
# A different value means the source data changed and the run isn't comparable with the course's numbers.
TRAIN_SPLIT_SHA256 = "421a05c350629fd29d7f856859134a7aa5b5c354063f534fca32b3269da32413"
# The environment server's URL, set by main() and inherited by the rollout worker's process.
ENV_URL_VARIABLE = "DATA_ANALYSIS_ENV_URL"

# The two tools as evaluate_data.py declares them. TRL builds the tools from DataEnv's methods
# and docstrings, and check_tools() stops the run if those differ from this.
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

SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)


def redact(text: str) -> str:
    return SECRET_PATTERN.sub("<REDACTED>", text)


# --- The environment server (the same block in every data-analysis script) ------------------------

# OpenEnv's data_analysis_env, at a pinned commit. The same line is in the dependencies above: this
# process gets the client from it, and the server gets its own copy (see prepare_server_runtime).
DATA_ANALYSIS_ENV = "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v1.1.0#subdirectory=envs/data_analysis_env"
SERVER_REQUIREMENTS = [
    DATA_ANALYSIS_ENV,
    "openenv==1.1.0",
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


# --- Tasks ---------------------------------------------------------------------------------------


def _list_with_retries(bucket: str, prefix: str):
    for attempt in range(3):
        try:
            return list_bucket_prefix(bucket, prefix)
        except Exception as e:
            if attempt == 2:
                print(f"[data] could not list {prefix}: {type(e).__name__}", flush=True)
                return None
            time.sleep(2)


def build_train_split() -> list[dict]:
    """The training tasks, in a fixed order, as in Unit 5: SmolDataEnvs `train` minus anything close to the eval set.

    Keeps the rows whose files are all CSV/TSV/JSON under 10 MiB (the same filter as the eval), drops
    every row whose Kaggle dataset appears in the `eval` split (so no eval data is ever trained on),
    keeps at most PER_DATASET rows per dataset (round-robin over hard, medium, easy), and shuffles
    once with a fixed seed.
    """
    from datasets import load_dataset

    train = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION).to_list()
    evals = load_dataset(DATASET_ID, split="eval", revision=DATASET_REVISION).to_list()
    eval_datasets = {r["kaggle_dataset"] for r in evals}
    eval_prefixes = {r["bucket_prefix"] for r in evals}
    rows = [r for r in train if r["kaggle_dataset"] not in eval_datasets and r["bucket_prefix"] not in eval_prefixes]

    keys = sorted({(r["hf_bucket"], r["bucket_prefix"]) for r in rows})
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        listed = dict(zip(keys, pool.map(lambda k: _list_with_retries(*k), keys)))

    def lister(bucket, prefix):
        if listed[(bucket, prefix)] is None:
            raise RuntimeError("listing failed")
        return listed[(bucket, prefix)]

    kept, _ = select_tasks(sorted(rows, key=lambda r: r["task_id"]), MAX_FILE_BYTES, lister=lister)
    tiers = ("hard", "medium", "easy")
    by_dataset = defaultdict(lambda: defaultdict(list))
    for r in kept:
        by_dataset[r["kaggle_dataset"]][r["difficulty_tier"]].append(r)
    chosen = []
    for ds in sorted(by_dataset):
        pools = by_dataset[ds]
        picked = []
        while len(picked) < PER_DATASET and any(pools[t] for t in tiers):
            for t in tiers:
                if pools[t] and len(picked) < PER_DATASET:
                    picked.append(pools[t].pop(0))
        chosen.extend(picked)
    random.Random(SPLIT_SEED).shuffle(chosen)
    return chosen


def split_sha256(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(r["task_id"] for r in rows).encode()).hexdigest()


def to_row(row: dict, split: str) -> dict:
    """A training row: the environment's prompt, plus what reset() and the reward need to start the task.
    The gold answer is not a column: it stays in the environment server."""
    return {
        "task_id": row["task_id"],
        "split": split,
        "difficulty_tier": row["difficulty_tier"],
        "prompt": [{"role": "user", "content": task_prompt(split, row)}],
    }


# --- The environment -----------------------------------------------------------------------------


class DataEnv:
    """One sandboxed Python session per episode, with the tools `run_python` and `submit_answer`.

    Module-level, because the async rollout worker runs in its own process and imports this script
    again. reset() starts the row's task and checks that the environment's prompt is the row's. The
    answer is graded by the reward function, in the environment.
    """

    def __init__(self):
        self.client = None
        self.calls = 0
        self.submitted = False
        self.lost = False

    def _close_session(self):
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
        self.client = None

    def reset(self, **row) -> None:
        self.calls, self.submitted, self.lost = 0, False, False
        self._close_session()
        try:
            self.client = open_session(os.environ[ENV_URL_VARIABLE])
            start_task(self.client, row["split"], row["task_id"], row["prompt"][-1]["content"])
        except PromptMismatch:
            raise
        except Exception as e:
            print(f"[env] reset failed for {row.get('task_id')}: {type(e).__name__}", flush=True)
            self._close_session()
            self.lost = True
        return None

    def run_python(self, code: str) -> str:
        """
        Run Python code in the live session. Variables persist across calls. pandas and numpy are available.

        Args:
            code: The Python code to execute.

        Returns:
            The stdout and stderr produced by the code.
        """
        self.calls += 1
        if self.submitted:
            return self._remind("(tool error: an answer was already submitted, the task is over)")
        if self.lost or self.client is None:
            return self._remind("(tool error: the session is gone)")
        try:
            output = run_code(self.client, code)
        except Exception as e:
            self.lost = True
            self._close_session()
            return self._remind(f"(tool error: {type(e).__name__})")
        return self._remind(output)

    def submit_answer(self, answer: str) -> str:
        """
        Submit the final answer to the question and end the task. Call it once, when you are sure.

        Args:
            answer: A single clean value.

        Returns:
            Whether the answer was received.
        """
        self.calls += 1
        if self.submitted:
            return "(tool error: an answer was already submitted)"
        self.submitted = True
        self._close_session()  # the task is over, so free the sandbox worker now
        return "Answer received."

    def _remind(self, output: str) -> str:
        # The evaluation adds a reminder to the tool result before the last model turn. The trainer
        # doesn't say where a turn ends, so this counts tool calls (almost always one per turn).
        return with_last_turn_reminder(output[:MAX_TOOL_OUTPUT], MAX_TURNS - self.calls)


def check_tools() -> None:
    """Stop if the tools the model sees in training differ from the ones it sees in evaluation."""
    from transformers.utils import get_json_schema

    for tool, method in zip(TOOLS, (DataEnv.run_python, DataEnv.submit_answer)):
        schema = get_json_schema(method)["function"]
        mine = {k: schema.get(k) for k in ("name", "description", "parameters")}
        if mine != tool["function"]:
            raise SystemExit(f"[env] the {tool['function']['name']} tool differs from the evaluation's: {mine}")


# --- The reward ----------------------------------------------------------------------------------


def _tool_calls(message: dict) -> list[tuple[str, dict]]:
    calls = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = None
        calls.append((fn.get("name"), args if isinstance(args, dict) else {}))
    return calls


def episode_answer(completion: list[dict]) -> tuple[str | None, str]:
    """The answer of one episode and how it ended, read from its messages as the evaluation reads them.

    The first `submit_answer` wins, even one in the last turn, which the trainer doesn't run. Otherwise a
    final reply without a tool call is the answer. An episode that still wanted a tool after its last turn
    ran out of turns.
    """
    for message in completion:
        if message.get("role") == "assistant":
            for name, args in _tool_calls(message):
                if name == "submit_answer" and "answer" in args:
                    return str(args["answer"]), "submit_answer"
    last = completion[-1] if completion else {}
    if last.get("role") == "assistant" and not _tool_calls(last):
        content = last.get("content") or ""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        answer = extract_answer(content)
        return answer, ("text" if answer is not None else "no_answer")
    return None, "out_of_turns"


_STATS = Counter()
_STATS_LOCK = threading.Lock()
STATS_EVERY = 160  # episodes between two [episodes] log lines


def correct_answer(completions, split, task_id, **kwargs) -> list[float]:
    """1 if the episode's answer is correct, else 0. The environment grades it, in a fresh session on the
    same task, so nothing is graded in this process (which the trainer runs as a daemon)."""
    url = os.environ[ENV_URL_VARIABLE]
    answers = [episode_answer(c) for c in completions]

    def score(i: int) -> float:
        answer = answers[i][0]
        return grade_in_env(url, split[i], task_id[i], answer) if answer is not None else 0.0

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        rewards = list(pool.map(score, range(len(completions))))
    endings = Counter()
    for completion, (_, ended_by), reward in zip(completions, answers, rewards):
        endings[ended_by] += 1
        endings["tool_calls"] += sum(len(_tool_calls(m)) for m in completion if m.get("role") == "assistant")
        endings["correct"] += reward
    with _STATS_LOCK:
        _STATS.update(endings)
        _STATS["episodes"] += len(completions)
        if _STATS["episodes"] >= STATS_EVERY:
            n = _STATS["episodes"]
            print(
                f"[episodes] last {n}: reward {_STATS['correct'] / n:.3f}, ended by submit_answer {_STATS['submit_answer'] / n:.2f}, "
                f"text answer {_STATS['text'] / n:.2f}, no answer {_STATS['no_answer'] / n:.2f}, "
                f"out of turns {_STATS['out_of_turns'] / n:.2f}, {_STATS['tool_calls'] / n:.1f} tool calls per episode",
                flush=True,
            )
            _STATS.clear()
    return rewards


# --- Servers -------------------------------------------------------------------------------------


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


def start_vllm(model: str, max_model_len: int, port: int = 8000) -> subprocess.Popen:
    """Serve the policy on GPU 1. The trainer pushes new weights to it over NCCL after every step."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1", "VLLM_SERVER_DEV_MODE": "1"}
    cmd = [
        "vllm", "serve", model, "--port", str(port),
        # Ten turns of growing prompt, tool output and up to max_completion_length new tokens must fit,
        # or vLLM rejects the request and the run stops. Training rows stay at --token-budget.
        "--max-model-len", str(max_model_len),
        "--logprobs-mode", "processed_logprobs", "--weight-transfer-config", '{"backend":"nccl"}',
        # Several API processes, so the log-probabilities the trainer asks for don't slow generation down.
        "--api-server-count", "8",
        # Leave a few GB free on the GPU: receiving the new weights after each step needs room on top of
        # the weights and the KV cache, or vLLM runs out of memory at the first sync.
        "--gpu-memory-utilization", "0.85",
    ]
    server = subprocess.Popen(cmd, env=env, stdout=open("vllm_server.log", "w"), stderr=subprocess.STDOUT)
    try:
        wait_for(f"http://127.0.0.1:{port}/health", "vLLM")
    except RuntimeError:
        print(redact("".join(open("vllm_server.log").readlines()[-30:])), flush=True)
        raise
    return server


# --- After training ------------------------------------------------------------------------------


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


UPLOAD_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "README.md"]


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
    """Push the checkpoint to a private repo, only if nothing saved in the job looks like a secret.

    Scans every file under scan_root for token patterns and for this job's token value (never printed),
    refuses a repo that is public, and uploads only the files vLLM needs and the model card (no training_args.bin).
    """
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").encode()
    pattern = re.compile(SECRET_PATTERN.pattern.encode())
    hits = []
    for dirpath, _, filenames in os.walk(scan_root):
        for name in filenames:
            path = os.path.join(dirpath, name)
            data = open(path, "rb").read()
            if pattern.search(data) or (len(token) > 8 and token in data):
                hits.append(path)
    if hits:
        raise SystemExit(f"[push] possible secret in {len(hits)} saved file(s), e.g. {hits[:3]}: not pushing")
    print(f"[push] secret scan of {scan_root} is clean", flush=True)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise SystemExit(f"[push] {repo_id} is public: not pushing")
    commit = api.upload_folder(folder_path=final_dir, repo_id=repo_id, repo_type="model", allow_patterns=UPLOAD_PATTERNS)
    print(f"[push] pushed to {repo_id} (private), commit {commit.oid[:12]}", flush=True)


def time_budget_callback(minutes: float):
    """Stop training cleanly after `minutes`, so the model is still saved and pushed before the job's timeout."""
    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.start = time.time()

        def on_step_end(self, args, state, control, **kwargs):
            if time.time() - self.start > minutes * 60:
                print(f"[train] time budget of {minutes:.0f} min reached at step {state.global_step}, stopping", flush=True)
                control.should_training_stop = True

    return TimeBudget()


# --- Main ----------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async GRPO with the data-analysis environment.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--num-tasks", type=int, default=160, help="Training tasks, each seen once, as in Unit 5.")
    parser.add_argument("--num-generations", type=int, default=8, help="Episodes per task (the GRPO group), as in Unit 5.")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-concurrent-rollouts", type=int, default=64, help="Episodes running at once, each with its own sandboxed session.")
    parser.add_argument("--max-staleness", type=int, default=4)
    parser.add_argument("--token-budget", type=int, default=32768, help="Tokens per training row. An episode longer than this is dropped.")
    parser.add_argument("--max-model-len", type=int, default=65536, help="vLLM context length. It bounds a whole episode.")
    parser.add_argument("--time-budget-min", type=float, default=90, help="Stop training after this many minutes.")
    parser.add_argument("--output-dir", type=str, default="/tmp/async-grpo-data")
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model (needs HF_TOKEN, which only this process gets).")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private). Off if not set.")
    parser.add_argument("--run-name", type=str, default="unit6-async-grpo-data", help="Name of this run in Trackio.")
    parser.add_argument("--dry-run", action="store_true", help="Build the split, then stop before the servers and the trainer (no GPU needed).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[env] {DATA_ANALYSIS_ENV}", flush=True)

    from datasets import Dataset

    split = build_train_split()
    split_hash = split_sha256(split)
    same = "same as the course's" if split_hash == TRAIN_SPLIT_SHA256 else "WARNING: differs from the course's, the source data changed"
    print(f"[data] training split: {len(split)} tasks, sha256 {split_hash[:12]} ({same})", flush=True)
    if args.dry_run:
        print("[train] dry run: stopping before the servers and the trainer", flush=True)
        return

    from trl import AsyncGRPOConfig, AsyncGRPOTrainer

    check_tools()
    # Every concurrent rollout holds a session, the reward opens its own, and pooled environments keep
    # theirs until their next reset.
    url, env_server = start_data_analysis_env(max_sessions=4 * args.max_concurrent_rollouts + 64, max_file_mb=MAX_FILE_BYTES / 2**20)
    os.environ[ENV_URL_VARIABLE] = url  # inherited by the rollout worker's process
    vllm_server = None
    try:
        rows = warm_tasks(url, "train", split, args.num_tasks)
        print(f"[data] {len(rows)} training tasks ready, {dict(Counter(r['difficulty_tier'] for r in rows))}", flush=True)
        train = Dataset.from_list([to_row(r, "train") for r in rows])
        print(f"[train] budget: {len(train)} tasks seen once x {args.num_generations} episodes of up to {MAX_TURNS} turns", flush=True)
        vllm_server = start_vllm(args.model, args.max_model_len)
        trainer = AsyncGRPOTrainer(
            model=args.model,
            reward_funcs=correct_answer,
            train_dataset=train,
            environment_factory=DataEnv,
            callbacks=[time_budget_callback(args.time_budget_min)],
            args=AsyncGRPOConfig(
                output_dir=args.output_dir,
                num_generations=args.num_generations,
                num_train_epochs=1,
                gradient_accumulation_steps=4,  # rows per optimizer step, each packed up to token_budget
                token_budget=args.token_budget,
                max_completion_length=2048,  # per model turn, as the evaluation's --max-tokens
                # 9 rounds of tool calls, then one last model turn: 10 model turns, as in the evaluation.
                max_tool_calling_iterations=MAX_TURNS - 1,
                max_concurrent_rollouts=args.max_concurrent_rollouts,
                max_staleness=args.max_staleness,
                chat_template_kwargs={"enable_thinking": False},
                learning_rate=args.learning_rate,
                log_completions=False,  # episodes hold task data and model code: they stay in the job
                report_to="trackio" if args.trackio_space_id else "none",
                trackio_space_id=args.trackio_space_id,
                project="training-agents-course",
                run_name=args.run_name,
                hub_private_repo=True,  # keeps the Trackio Space private too
                save_strategy="no",
                seed=42,
            ),
        )
        start = time.time()
        trainer.train()
        print(f"[train] {trainer.state.global_step} steps in {(time.time() - start) / 60:.1f} min", flush=True)
        trainer.end()

        final = os.path.join(args.output_dir, "final")
        trainer.save_model(final)
        make_servable(final, args.model)
        print(f"[train] saved to {final}", flush=True)
        if args.push_to:
            flags = [
                f"--num-tasks {args.num_tasks}", f"--num-generations {args.num_generations}",
                f"--learning-rate {args.learning_rate}", f"--max-staleness {args.max_staleness}",
                f"--token-budget {args.token_budget}",
            ]
            write_model_card(final, args.push_to, args.model, "GRPO", "scripts/unit6/train_async_grpo_data.py", flags)
            push_private(final, args.push_to, scan_root=args.output_dir)
    finally:
        if vllm_server is not None:
            vllm_server.terminate()
        stop_server(env_server)


if __name__ == "__main__":
    main()
