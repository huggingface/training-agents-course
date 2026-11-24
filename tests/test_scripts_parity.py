"""The course scripts are self-contained (HF Jobs runs a single file), so the agent's prompt,
tool and limits are copied into each one. These tests check that the copies stay identical:
training on a different prompt or with different limits than the evaluation harness quietly
changes what the trained model is measured on.

Run with: python -m pytest tests/
"""

import ast
import re
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
HARNESS = SCRIPTS / "unit1" / "evaluate.py"
USERS_OF_THE_PROMPT = [
    SCRIPTS / "unit2" / "generate_traces.py",
    SCRIPTS / "unit4" / "train_grpo.py",
    SCRIPTS / "unit6" / "train_async_grpo_env.py",
]
USERS_OF_THE_TOOL_SCHEMA = [
    SCRIPTS / "unit2" / "generate_traces.py",
    SCRIPTS / "unit4" / "train_grpo.py",
]


def module_constant(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def argparse_default(path: Path, flag: str):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            if node.args[0].value == flag:
                for kw in node.keywords:
                    if kw.arg == "default":
                        return ast.literal_eval(kw.value)
    raise AssertionError(f"{flag} not found in {path}")


def existing(paths):
    """Scripts arrive unit by unit, so skip the ones not in this checkout yet."""
    return [p for p in paths if p.exists()]


@pytest.fixture(autouse=True)
def needs_harness():
    if not HARNESS.exists():
        pytest.skip("no Unit 1 harness in this checkout")


def test_task_prompt_is_the_same_everywhere():
    expected = module_constant(HARNESS, "TASK_TEMPLATE")
    for path in existing(USERS_OF_THE_PROMPT):
        assert module_constant(path, "TASK_TEMPLATE") == expected, path.name


def test_tool_schema_is_the_same_everywhere():
    expected = module_constant(HARNESS, "TOOLS")
    for path in existing(USERS_OF_THE_TOOL_SCHEMA):
        assert module_constant(path, "TOOLS") == expected, path.name


def test_turn_limit_matches_the_harness():
    max_turns = argparse_default(HARNESS, "--max-turns")
    for path in existing([SCRIPTS / "unit2" / "generate_traces.py"]):
        assert argparse_default(path, "--max-turns") == max_turns
    for path in existing([SCRIPTS / "unit6" / "train_async_grpo_env.py"]):
        assert f"max_tool_calling_iterations={max_turns}" in path.read_text(), path.name


def test_coding_env_server_is_the_same_everywhere():
    # Every script starts the same environment server, so the training reward runs model code
    # with the same authorized imports as the evaluation.
    expected = module_constant(HARNESS, "CODING_ENV_APP")
    pin = next(line for line in HARNESS.read_text().splitlines() if "openenv-coding_env @" in line)
    for path in existing(USERS_OF_THE_PROMPT):
        assert module_constant(path, "CODING_ENV_APP") == expected, path.name
        assert pin in path.read_text(), path.name


# The data-analysis scripts (Unit 5 onward) run OpenEnv's data_analysis_env, installed from a pinned
# commit, and have their own harness, scripts/unit5/evaluate_data.py.
DATA_HARNESS = SCRIPTS / "unit5" / "evaluate_data.py"
DATA_TRAINERS = [SCRIPTS / "unit5" / "train_grpo_data.py", SCRIPTS / "unit6" / "train_async_grpo_data.py"]
# The environment block every data-analysis script carries: how the server starts, is checked, and is used.
DATA_SHARED = [
    "DATA_ANALYSIS_ENV", "SERVER_REQUIREMENTS", "SERVER_RUNTIME", "SERVER_PORT", "TASKS_ROOT", "SECRET_NAME",
    "LAST_TURN_REMINDER", "PROBES", "with_last_turn_reminder", "select_tasks", "task_prompt", "open_session",
    "PromptMismatch", "start_task", "run_code", "submit", "grade_in_env", "warm_tasks", "_readable_by_others",
    "prepare_server_runtime", "server_environment", "stop_server", "check_sandbox", "start_data_analysis_env",
]


def module_node_source(path: Path, name: str) -> str:
    """The source of a top-level function, class or assignment, normalized by the AST."""
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.unparse(node)
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.unparse(node)
    raise AssertionError(f"{name} not found in {path}")


def test_data_scripts_match_their_harness():
    if not DATA_HARNESS.exists():
        pytest.skip("no data-analysis harness in this checkout")
    tools = module_constant(DATA_HARNESS, "TOOLS")
    for path in existing(DATA_TRAINERS):
        assert module_constant(path, "TOOLS") == tools, path.name
        assert module_constant(path, "MAX_TURNS") == argparse_default(DATA_HARNESS, "--max-turns"), path.name
        assert module_constant(path, "MAX_TOOL_OUTPUT") == argparse_default(DATA_HARNESS, "--max-tool-output"), path.name
        assert "max_tool_calling_iterations=MAX_TURNS - 1" in path.read_text(), path.name


def test_data_env_block_is_the_same_everywhere():
    # Training and evaluation start the same server, at the same version, and talk to it the same way.
    if not DATA_HARNESS.exists():
        pytest.skip("no data-analysis harness in this checkout")
    pin = module_constant(DATA_HARNESS, "DATA_ANALYSIS_ENV")
    assert "@git+" not in pin and "/OpenEnv@" in pin and "#subdirectory=envs/data_analysis_env" in pin
    version = pin.split("/OpenEnv@")[1].split("#")[0]
    assert re.fullmatch(r"v\d+\.\d+\.\d+", version), "pin the environment to an OpenEnv release tag, like v0.15.0"
    for path in [DATA_HARNESS, *existing(DATA_TRAINERS)]:
        assert f'#     "{pin}",' in path.read_text(), f"{path.name}: the dependency must be the pinned environment"
        for name in DATA_SHARED:
            assert module_node_source(path, name) == module_node_source(DATA_HARNESS, name), f"{path.name}: {name}"


# Every script that scores the public eval split runs SmolDataEnvs' `eval_verified` split at the same
# dataset commit and checks the same hash of its task ids, so the numbers on the pages, the in-loop eval
# of training and the certificate's smoke runs all refer to one list. The training scripts read the
# train split at that commit too.
EVAL_VERIFIED_USERS = [
    SCRIPTS / "unit5" / "train_grpo_data.py",
    SCRIPTS.parent / "spaces" / "final-certificate" / "evaluate_final.py",
]
DATASET_REVISION_USERS = [*EVAL_VERIFIED_USERS, SCRIPTS / "unit6" / "train_async_grpo_data.py"]
RECOMPUTE = SCRIPTS.parent / "release" / "recompute_clean_eval.py"


def test_eval_verified_selection_is_the_same_everywhere():
    if not DATA_HARNESS.exists():
        pytest.skip("no data-analysis harness in this checkout")
    revision = module_constant(DATA_HARNESS, "DATASET_REVISION")
    assert re.fullmatch(r"v\d+\.\d+", revision), "pin the dataset to a version tag, like v1.1"
    for path in existing(DATASET_REVISION_USERS):
        assert module_constant(path, "DATASET_REVISION") == revision, path.name
    for path in existing(EVAL_VERIFIED_USERS):
        for name in ("EVAL_VERIFIED_SHA256", "eval_verified_tasks"):
            assert module_node_source(path, name) == module_node_source(DATA_HARNESS, name), f"{path.name}: {name}"


def test_recompute_uses_the_eval_verified_ids():
    # release/recompute_clean_eval.py keeps an offline copy of the ids: it must hash to the scripts' value.
    if not (DATA_HARNESS.exists() and RECOMPUTE.exists()):
        pytest.skip("no data-analysis harness in this checkout")
    import hashlib

    ids = module_constant(RECOMPUTE, "EVAL_VERIFIED_TASK_IDS")
    assert len(ids) == len(set(ids)) == 61
    expected = module_constant(DATA_HARNESS, "EVAL_VERIFIED_SHA256")
    assert module_constant(RECOMPUTE, "EVAL_VERIFIED_SHA256") == expected
    assert hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() == expected


# The Unit 5 and 6 scripts push with their own helper instead of trainer.push_to_hub(), so each writes
# the same minimal model card and uploads it with the weights, after the secret scan.
CARD_WRITERS = [*DATA_TRAINERS, SCRIPTS / "unit6" / "sft_harness_traces.py"]


def test_model_card_is_the_same_everywhere(tmp_path):
    paths = existing(CARD_WRITERS)
    if not paths:
        pytest.skip("no Unit 5 or 6 training scripts in this checkout")
    source = module_node_source(paths[0], "write_model_card")
    for path in paths:
        assert module_node_source(path, "write_model_card") == source, path.name
        assert "README.md" in module_constant(path, "UPLOAD_PATTERNS"), path.name
        text = path.read_text()
        assert text.index("write_model_card(final,") < text.index("push_private(final,"), f"{path.name}: write the card before the scan"
    namespace = {"os": __import__("os")}
    exec(source, namespace)
    namespace["write_model_card"](str(tmp_path), "you/my-model", "Qwen/Qwen3.5-2B", "GRPO", "scripts/unit5/train_grpo_data.py", ["--max-steps 40"])
    card = (tmp_path / "README.md").read_text()
    assert card.startswith("---\nbase_model: Qwen/Qwen3.5-2B\nlibrary_name: transformers\ntags:\n- training-agents-course\n- trl\n- grpo\n- openenv\n---\n")
    assert "scripts/unit5/train_grpo_data.py --max-steps 40" in card
    assert "scripts/unit5/evaluate_data.py" in card
