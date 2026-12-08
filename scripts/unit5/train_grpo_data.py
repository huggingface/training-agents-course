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
# requires-python = ">=3.12"
# dependencies = [
#     "trl[vllm]==1.19.0",
#     "vllm==0.29.0",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "trackio==0.46.0",
#     "openenv==0.16.0",
#     "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v0.16.0#subdirectory=envs/data_analysis_env",
#     "flash-linear-attention==0.6.0",  # Triton kernels for Qwen3.5's Gated DeltaNet layers (else a slow PyTorch fallback)
# ]
# ///

"""
Unit 5: GRPO in a data-analysis environment, over whole episodes.

The model answers questions about real data files (SmolDataEnvs tasks: CSV, TSV and JSON files from
Kaggle) in OpenEnv's data_analysis_env. Each rollout is a full episode: the model explores the files
with `run_python` in a live, sandboxed Python session for up to 10 turns and finishes with
`submit_answer` or with a reply without a tool call (the answer is then read from that reply). The
answer is submitted to the environment, which grades it with the dataset's own grader, and that
grade is the reward.

With --first-turn the same script trains the Unit 4 way instead: the model writes only its first
turn, and the reward grades what that one turn produces. Same tasks, same order, same number of
steps, problems and samples, so the rollout is the only difference between the two runs.

    hf jobs uv run \
      --flavor a100-large \
      --timeout 6h \
      -s HF_TOKEN \
      scripts/unit5/train_grpo_data.py \
      --push-to <you>/qwen3.5-2b-grpo-data-env

    Add --first-turn (and push to another repo) for the Unit 4-style run, about 25 minutes.

Where model code runs. Model-written code is real Python with pandas, so it can do anything its
process can, and the job holds HF_TOKEN (for --push-to). The environment server runs inside the job
with an environment built from constants (no token), and runs each session's code as its own
unprivileged user, so that code can't read this process's environment, memory or files. Before
training, a probe session checks it: no secret-looking variables, and reading this process's
environment, opening a socket, reading a URL, importing ctypes or writing a file must all fail. If
any check fails, the script stops. Gold answers stay in the environment server, never in the session
or in this process. Everything saved in the job is scanned for secrets before anything is pushed.
"""

import os

# The HF Jobs image has no nvcc (FlashInfer's sampler) and no DeepGEMM build.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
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
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

from data_analysis_env import CallToolAction, DataAnalysisEnv, extract_answer
from data_analysis_env.answers import _ANSWER_LINE, _clean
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
# sha256 of the training task ids, in order, that build_train_split() gives. A different value means
# the source data changed and the run isn't comparable with the course's numbers (it still trains).
TRAIN_SPLIT_SHA256 = "421a05c350629fd29d7f856859134a7aa5b5c354063f534fca32b3269da32413"
ROW_FIELDS = ("task_id", "split", "difficulty_tier")

SECRET_PATTERN = re.compile(
    r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY"
)

# The two tools, with the same descriptions as in evaluate_data.py.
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
DATA_ANALYSIS_ENV = "openenv-data-analysis-env @ git+https://github.com/openenv/OpenEnv@v0.16.0#subdirectory=envs/data_analysis_env"
SERVER_REQUIREMENTS = [
    DATA_ANALYSIS_ENV,
    "openenv==0.16.0",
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
    """The training tasks, in a fixed order: SmolDataEnvs `train` minus anything close to the eval set.

    Keeps the rows whose files are all CSV/TSV/JSON under 10 MiB (the same filter as the eval), drops
    every row whose Kaggle dataset appears in the `eval` split (so no eval data is ever trained on),
    keeps at most PER_DATASET rows per dataset (round-robin over hard, medium, easy), and shuffles
    once with a fixed seed. Every run reads the result in the same order.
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
    """A dataset row for training: the conversational prompt plus what reset() needs to start the task.

    The prompt is the environment's own (its question and file paths), and reset() checks it. The gold
    answer is not a column: it stays in the environment server.
    """
    out = {"task_id": row["task_id"], "split": split, "difficulty_tier": row["difficulty_tier"]}
    out["prompt"] = [{"role": "user", "content": task_prompt(split, row)}]
    return out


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


def load_eval_rows(env_url: str, num_tasks: int) -> list[dict]:
    """In-loop eval: `num_tasks` of the 61 `eval_verified` tasks evaluate_data.py runs, spread evenly."""
    clean = eval_verified_tasks(MAX_FILE_BYTES)
    picked = [clean[i * len(clean) // num_tasks] for i in range(min(num_tasks, len(clean)))]
    ready = warm_tasks(env_url, "eval", picked, len(picked))
    print(f"[data] in-loop eval: {len(ready)} of the {len(clean)} eval_verified tasks, {dict(Counter(r['difficulty_tier'] for r in ready))}", flush=True)
    return ready


# --- The environment, for GRPO over whole episodes --------------------------------------------------


class DataEnv:
    """TRL `environment_factory` environment: one sandboxed Python session per rollout.

    reset(**row) starts the row's task in a fresh session on the job's environment server and checks
    that the environment's prompt is the one in the row. The model's tools are the public methods
    `run_python` and `submit_answer`. The answer is read as evaluate_data.py reads it:
    `submit_answer` wins, otherwise the final reply without a tool call (handed over by
    `record_final_reply`, which TRL runs just before get_reward). get_reward() submits it in the same
    session and returns the environment's reward. The gold answer never leaves the environment server.
    """

    env_url: str = f"http://127.0.0.1:{SERVER_PORT}"
    max_turns: int = MAX_TURNS
    client_factory = None  # tests swap the client

    def __init__(self):
        self.client = None
        self.task: dict | None = None
        self._reset_episode()

    def _reset_episode(self):
        self.submitted: str | None = None
        self.final_text: str | None = None
        self.calls = 0
        self.errors = 0
        self.lost = False
        self.ended_by: str | None = None

    def _new_client(self):
        factory = type(self).client_factory or (lambda: open_session(self.env_url))
        return factory()

    def _close_session(self):
        # Closing the session when the episode is scored stops its worker process, so workers don't pile up.
        try:
            if self.client is not None:
                self.client.close()
        except Exception:
            pass
        self.client = None

    def reset(self, **row) -> None:
        self._reset_episode()
        self._close_session()
        self.task = {k: row.get(k) for k in ROW_FIELDS}
        try:
            self.client = self._new_client()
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
        if self.submitted is not None:
            self.errors += 1
            return self._remind("(tool error: an answer was already submitted, the task is over)")
        if self.lost or self.client is None:
            self.errors += 1
            return self._remind("(tool error: the session is gone)")
        try:
            output = run_code(self.client, code)
        except Exception as e:
            # A dropped connection loses the session state: the episode scores 0 instead of crashing the run.
            self.lost, self.errors = True, self.errors + 1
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
        if self.submitted is not None:
            self.errors += 1
            return "(tool error: an answer was already submitted)"
        self.submitted = str(answer)
        return "Answer received."

    def _remind(self, output: str) -> str:
        # evaluate_data.py adds a fixed reminder to the tool result before the last model turn. TRL
        # doesn't tell the environment where a turn ends, so this counts tool calls (almost always one per turn).
        return with_last_turn_reminder(output[:MAX_TOOL_OUTPUT], self.max_turns - self.calls)

    def answer(self) -> str | None:
        """The episode's answer, and how it ended, as evaluate_data.py reads it."""
        if self.submitted is not None:
            self.ended_by = "submit_answer"
            return self.submitted
        if self.final_text is not None:
            answer = extract_answer(self.final_text)
            self.ended_by = "text" if answer is not None else "no_answer"
            return answer
        self.ended_by = "out_of_turns"
        return None

    def count_python_errors(self) -> None:
        """Add the run_python calls that raised, timed out or crashed, as the session counted them."""
        try:
            if self.client is not None and not self.lost:
                self.errors += self.client.state().python_errors
        except Exception:
            pass

    def get_reward(self) -> float:
        try:
            answer = self.answer()
            if answer is None or self.lost or self.client is None:
                return 0.0
            return submit(self.client, answer)
        except Exception as e:
            print(f"[env] grading failed: {type(e).__name__}", flush=True)
            return 0.0
        finally:
            self._close_session()


def _calls_of(message: dict) -> list[tuple[str, dict]]:
    out = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = None
        out.append((fn.get("name"), args if isinstance(args, dict) else {}))
    return out


def record_final_reply(completions, environments=None, log_metric=None, **kwargs):
    """Weight-0 reward function that hands each episode's ending to its DataEnv before get_reward runs.

    TRL calls the reward functions in order, these first, then the environment's get_reward, so this
    sees the finished episode first. A final assistant message without tool calls is the text answer,
    as in evaluate_data.py. A `submit_answer` in the very last turn, which TRL doesn't execute
    once max_tool_calling_iterations is reached but evaluate_data.py does, counts as the
    submission. It also logs how episodes ended (episode/ended_*), tool calls and runs with a tool error.
    """
    environments = environments or []
    endings = Counter()
    for completion, env in zip(completions, environments):
        if not isinstance(env, DataEnv):
            continue
        env.final_text = None
        last = completion[-1] if completion else None
        if last and last.get("role") == "assistant":
            calls = _calls_of(last)
            if not calls:
                content = last.get("content")
                if isinstance(content, list):
                    content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
                env.final_text = content or ""
            elif env.submitted is None:
                for name, args in calls:
                    if name == "submit_answer" and "answer" in args:
                        env.submitted = str(args["answer"])
                        break
        if env.submitted is not None:
            endings["submit"] += 1
        elif env.final_text is not None:
            endings["text" if extract_answer(env.final_text) is not None else "no_answer"] += 1
        else:
            endings["out_of_turns"] += 1
        env.count_python_errors()
        endings["tool_calls"] += env.calls
        endings["errors"] += env.errors > 0
    n = max(1, len(completions))
    if log_metric is not None:
        for key in ("submit", "text", "no_answer", "out_of_turns"):
            log_metric(f"episode/ended_{key}", endings[key] / n)
        log_metric("episode/tool_calls", endings["tool_calls"] / n)
        log_metric("episode/runs_with_tool_error", endings["errors"] / n)
    return [0.0] * len(completions)


# --- The first-turn reward (--first-turn, the Unit 4 way) ------------------------------------------

_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_XML_FUNCTION = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?</parameter>", re.S)


def parse_tool_calls(completion: str) -> list[tuple[str, dict]]:
    """Tool calls in one raw turn: Qwen3.5's XML (<function=..><parameter=..>) or Qwen3's JSON."""
    calls = []
    for block in _TOOL_CALL.findall(completion or ""):
        fn = _XML_FUNCTION.search(block)
        if fn:
            calls.append((fn.group(1), {k: v for k, v in _XML_PARAM.findall(fn.group(2))}))
            continue
        try:
            call = json.loads(block.strip())
            args = call.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            calls.append((call.get("name"), args if isinstance(args, dict) else {}))
        except Exception:
            calls.append((None, {}))
    return calls


def program_answer(stdout: str) -> str | None:
    """The answer a one-shot program printed: an explicit "Answer:" line or \\boxed{}, else its last line."""
    text = (stdout or "").strip()
    if not text:
        return None
    if "\\boxed{" in text or _ANSWER_LINE.search(text):
        return extract_answer(text)
    return _clean(text.splitlines()[-1]) or None


def first_turn_plan(completion: str) -> tuple[str, str | None]:
    """What one turn amounts to: ("submit", answer), ("program", code), ("text", answer) or ("none", None).

    A `submit_answer` anywhere in the turn wins (as in evaluate_data.py). Else the first
    `run_python` call's code is run and what it prints is the answer. Else a reply without a tool call
    is read the way evaluate_data.py reads a final reply.
    """
    calls = parse_tool_calls(completion)
    for name, args in calls:
        if name == "submit_answer" and "answer" in args:
            return "submit", str(args["answer"])
    for name, args in calls:
        if name == "run_python" and "code" in args:
            return "program", args["code"]
    if calls:
        return "none", None
    answer = extract_answer(completion)
    return ("text", answer) if answer is not None else ("none", None)


# The session reports warnings after what the code printed, one `Category: message` line each.
_WARNING_LINE = re.compile(r"^[A-Za-z_][\w.]*Warning: ")


def printed_output(output: str) -> str:
    """What a program printed: its run_python output without the warning lines at the end."""
    lines = output.rstrip("\n").splitlines()
    while lines and _WARNING_LINE.match(lines[-1]):
        lines.pop()
    return "\n".join(lines)


def run_program(code: str, env_url: str, split: str, task_id: str, client_factory=None) -> float:
    """Run one program in a fresh session on its task and submit what it prints. Returns the environment's reward."""
    factory = client_factory or (lambda: open_session(env_url, 120))
    for _ in range(2):
        try:
            client = factory()
            try:
                start_task(client, split, task_id)
                output = run_code(client, code)
                if client.state().last_exit_code != 0 or output.startswith("(no output"):
                    return 0.0
                answer = program_answer(printed_output(output))
                return submit(client, answer) if answer is not None else 0.0
            finally:
                client.close()
        except Exception:
            time.sleep(1)
    return 0.0


def make_first_turn_reward(env_url: str, client_factory=None, workers: int = 16):
    def first_turn_reward(completions, task_id, split, log_metric=None, **kwargs):
        """1 if the first turn's answer (submitted, printed by its program, or replied) grades correct, else 0."""
        plans = [first_turn_plan(c if isinstance(c, str) else c[-1]["content"]) for c in completions]

        def score(i: int) -> float:
            kind, value = plans[i]
            if kind == "program":
                return run_program(value, env_url, split[i], task_id[i], client_factory)
            if kind in ("submit", "text"):
                return grade_in_env(env_url, split[i], task_id[i], value)
            return 0.0

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            rewards = list(pool.map(score, range(len(plans))))
        if log_metric is not None:
            kinds = Counter(kind for kind, _ in plans)
            n = max(1, len(plans))
            for k in ("program", "submit", "text", "none"):
                log_metric(f"first_turn/{k}", kinds[k] / n)
        return rewards

    return first_turn_reward


# --- After training -------------------------------------------------------------------------------


def make_servable(output_dir: str, base_model: str) -> None:
    """Make the saved checkpoint servable by vLLM: the base model's tokenizer and processor files, and a
    top-level `rope_theta` next to `rope_parameters`. Training changes neither, and the tokenizer
    config the trainer saves doesn't load in vLLM."""
    import shutil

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


SECRET_BYTES = re.compile(SECRET_PATTERN.pattern.encode())
UPLOAD_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "README.md"]


def scan_for_secrets(*roots: str) -> list[str]:
    """Files under roots that match a secret pattern or contain this process's token value (never printed)."""
    token = os.environ.get("HF_TOKEN", "").encode()
    hits = []
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for name in filenames:
                path = os.path.join(dirpath, name)
                with open(path, "rb") as f:
                    data = f.read()
                if SECRET_BYTES.search(data) or (len(token) > 8 and token in data):
                    hits.append(path)
    return hits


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


def push_private(final_dir: str, repo_id: str, scan_roots: list[str]) -> None:
    """Upload the checkpoint to a private model repo, after scanning everything saved in the job.

    Stops if any saved file matches a secret pattern or holds the token, or if the repo exists and is
    public. Uploads only what vLLM needs plus training_summary.json and the model card (no training_args.bin, no rollouts).
    """
    from huggingface_hub import HfApi

    hits = scan_for_secrets(*scan_roots)
    if hits:
        raise RuntimeError(f"possible secret in {len(hits)} saved file(s), e.g. {hits[:3]}: not pushing")
    print(f"[push] secret scan clean: {', '.join(scan_roots)}", flush=True)
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.model_info(repo_id).private:
        raise RuntimeError(f"{repo_id} exists and is public: not pushing")
    commit = api.upload_folder(
        folder_path=final_dir, repo_id=repo_id, repo_type="model", allow_patterns=UPLOAD_PATTERNS,
        commit_message="Unit 5 GRPO checkpoint",
    )
    print(f"[push] pushed to {repo_id} (private), commit {commit.oid[:12]}", flush=True)


def time_budget_callback(minutes: float, state: dict):
    """Stop training after `minutes`, a safety net below the job timeout so the model is still saved.

    A stop is reported in the log and in training_summary.json: two runs only compare cleanly when
    they trained the same number of steps.
    """
    from transformers import TrainerCallback

    class TimeBudget(TrainerCallback):
        def on_train_begin(self, args, st, control, **kw):
            self.start = time.time()

        def on_step_end(self, args, st, control, **kw):
            if time.time() - self.start > minutes * 60:
                print(f"[train] WARNING time budget of {minutes:.0f} min reached at step {st.global_step} of {st.max_steps}, stopping", flush=True)
                state["stopped_by_time_budget"] = True
                control.should_training_stop = True

    return TimeBudget()


# --- Main ---------------------------------------------------------------------------------------


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRPO on SmolDataEnvs data-analysis tasks, over whole episodes or (--first-turn) the first turn only.")
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--first-turn", action="store_true", help="Train on the first turn only (the Unit 4 way) instead of whole episodes.")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--prompts-per-step", type=int, default=4, help="Problems per step. Each step sees new problems.")
    p.add_argument("--num-generations", type=int, default=8, help="Samples (episodes or first turns) per problem.")
    p.add_argument("--per-device-train-batch-size", type=int, default=None, help="Default 2 for episodes (up to 8k tokens each), 8 for first turns.")
    p.add_argument("--learning-rate", type=float, default=1e-6)
    p.add_argument("--lr-scheduler-type", default="constant", help="'constant' keeps the lr alive on a short run.")
    p.add_argument("--max-completion-length", type=int, default=None, help="Default 8192 for episodes (every model turn and tool result after the prompt), 1024 for one turn.")
    p.add_argument("--eval-tasks", type=int, default=32, help="Held-out tasks scored during training (of the 61 evaluate_data.py runs).")
    p.add_argument("--num-generations-eval", type=int, default=2)
    p.add_argument("--eval-steps", type=int, default=20, help="Score the held-out tasks every N steps (and before step 1).")
    p.add_argument("--per-device-eval-batch-size", type=int, default=None, help="Default 8 for episodes (also the log-prob batch, keep it small), 32 for first turns.")
    p.add_argument("--time-budget-min", type=float, default=300, help="Stop (and still save) after this many minutes of training. Keep it below the job timeout.")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed. The tasks and their order don't change with it.")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--push-to", default=None, help="Private model repo for the trained model (needs HF_TOKEN, which only this process gets).")
    p.add_argument("--trackio-space-id", default=None, help="Trackio Space for the curves (created private). Off if not set.")
    p.add_argument("--run-name", default=None)
    args = p.parse_args(argv)
    ft = args.first_turn
    args.per_device_train_batch_size = args.per_device_train_batch_size or (8 if ft else 2)
    args.max_completion_length = args.max_completion_length or (1024 if ft else 8192)
    args.per_device_eval_batch_size = args.per_device_eval_batch_size or (32 if ft else 8)
    args.output_dir = args.output_dir or ("/tmp/grpo-first-turn" if ft else "/tmp/grpo-env")
    args.run_name = args.run_name or ("unit5-grpo-first-turn" if ft else "unit5-grpo-env")
    if (args.prompts_per_step * args.num_generations) % args.per_device_train_batch_size:
        p.error("prompts per step x num generations must be a multiple of --per-device-train-batch-size")
    return args


def main() -> None:
    args = parse_args()
    print(f"[env] {DATA_ANALYSIS_ENV}", flush=True)

    from datasets import Dataset

    from trl import GRPOConfig, GRPOTrainer

    # Training rollouts plus in-loop eval episodes, each with its own session, and some headroom.
    sessions = 2 * max(args.prompts_per_step * args.num_generations, args.eval_tasks * args.num_generations_eval) + 32
    env_url, env_server = start_data_analysis_env(max_sessions=sessions, max_file_mb=MAX_FILE_BYTES / 2**20)
    DataEnv.env_url = env_url
    try:
        split = build_train_split()
        split_hash = split_sha256(split)
        same = "same as the course's" if split_hash == TRAIN_SPLIT_SHA256 else "WARNING: differs from the course's, the source data changed"
        print(f"[data] training split: {len(split)} tasks, sha256 {split_hash[:12]} ({same})", flush=True)
        num_train = args.max_steps * args.prompts_per_step
        train_rows = warm_tasks(env_url, "train", split, num_train)
        print(f"[data] train: {len(train_rows)} tasks ready, {dict(Counter(r['difficulty_tier'] for r in train_rows))}", flush=True)
        eval_rows = load_eval_rows(env_url, args.eval_tasks)

        if args.first_turn:
            # The prompt as the agent sees it on turn 1: the same two tools in the template, thinking off.
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model)

            def make_row(row, split_name):
                out = to_row(row, split_name)
                out["prompt"] = tokenizer.apply_chat_template(
                    out["prompt"], tools=TOOLS, add_generation_prompt=True, enable_thinking=False, tokenize=False
                )
                return out
        else:
            make_row = to_row
        train = Dataset.from_list([make_row(r, "train") for r in train_rows])
        evals = Dataset.from_list([make_row(r, "eval") for r in eval_rows])
        steps = len(train) // args.prompts_per_step
        what = "first turns" if args.first_turn else f"episodes of up to {MAX_TURNS} turns"
        print(
            f"[train] budget: {steps} steps x {args.prompts_per_step} problems x {args.num_generations} samples = "
            f"{len(train)} problems seen once, {len(train) * args.num_generations} {what}",
            flush=True,
        )
        if steps < args.max_steps:
            print(f"[train] WARNING only {len(train)} tasks could be started: {steps} steps instead of {args.max_steps}", flush=True)

        state = {"stopped_by_time_budget": False}
        rollouts_per_step = args.prompts_per_step * args.num_generations
        common = dict(
            output_dir=args.output_dir,
            use_vllm=True,
            vllm_mode="colocate",
            # The Trackio Space is created private (hub_private_repo). Rollouts hold model-written code and
            # tool output: saved in the job they're scanned before any push, sent to Trackio they wouldn't
            # be, so they stay off when Trackio is on.
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            hub_private_repo=True,
            project="training-agents-course",
            run_name=args.run_name,
            log_completions=args.trackio_space_id is None,
            num_completions_to_print=1,
            logging_steps=1,
            max_steps=steps,
            num_generations=args.num_generations,
            learning_rate=args.learning_rate,
            lr_scheduler_type=args.lr_scheduler_type,
            beta=0.0,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=rollouts_per_step // args.per_device_train_batch_size,
            max_completion_length=args.max_completion_length,
            eval_strategy="steps",
            eval_steps=args.eval_steps,
            eval_on_start=True,
            per_device_eval_batch_size=args.per_device_eval_batch_size,
            num_generations_eval=args.num_generations_eval,
            save_strategy="no",
            seed=args.seed,
            # The split is already shuffled: every run sees the same problems in the same order.
            shuffle_dataset=False,
        )
        if args.first_turn:
            trainer = GRPOTrainer(
                model=args.model,
                reward_funcs=make_first_turn_reward(env_url),
                train_dataset=train,
                eval_dataset=evals,
                callbacks=[time_budget_callback(args.time_budget_min, state)],
                args=GRPOConfig(**common),
            )
        else:
            trainer = GRPOTrainer(
                model=args.model,
                reward_funcs=[record_final_reply],
                train_dataset=train,
                eval_dataset=evals,
                environment_factory=DataEnv,
                callbacks=[time_budget_callback(args.time_budget_min, state)],
                args=GRPOConfig(
                    **common,
                    vllm_max_model_length=args.max_completion_length + 2048,
                    # record_final_reply only hands the ending to the env. DataEnv.get_reward (weight 1) is the reward.
                    reward_weights=[0.0],
                    chat_template_kwargs={"enable_thinking": False},
                    # 9 rounds of tool calls, then one last model turn: 10 model turns, as evaluate_data.py --max-turns 10.
                    max_tool_calling_iterations=MAX_TURNS - 1,
                ),
            )
        start = time.time()
        trainer.train()
        minutes = (time.time() - start) / 60
        print(f"[train] trained {trainer.state.global_step} of {steps} steps in {minutes:.1f} min", flush=True)
        final = os.path.join(args.output_dir, "final")
        trainer.save_model(final)
        make_servable(final, args.model)
        summary = {
            "base_model": args.model,
            "rollout": "first_turn" if args.first_turn else "episode",
            "steps_planned": steps,
            "steps_trained": trainer.state.global_step,
            "stopped_by_time_budget": state["stopped_by_time_budget"],
            "problems_seen": trainer.state.global_step * args.prompts_per_step,
            "num_generations": args.num_generations,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "train_split_sha256": split_hash,
            "environment": DATA_ANALYSIS_ENV,
            "train_minutes": round(minutes, 1),
        }
        with open(os.path.join(final, "training_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[train] saved to {final}: {json.dumps(summary)}", flush=True)
        if args.push_to:
            flags = ["--first-turn"] if args.first_turn else []
            flags += [
                f"--max-steps {args.max_steps}", f"--prompts-per-step {args.prompts_per_step}",
                f"--num-generations {args.num_generations}", f"--learning-rate {args.learning_rate}", f"--seed {args.seed}",
            ]
            write_model_card(final, args.push_to, args.model, "GRPO", "scripts/unit5/train_grpo_data.py", flags)
            push_private(final, args.push_to, scan_roots=[args.output_dir])
    finally:
        stop_server(env_server)


if __name__ == "__main__":
    main()
