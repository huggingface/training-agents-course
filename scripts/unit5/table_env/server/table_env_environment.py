"""A small table environment: answer a question about a table you can only see through a filter."""

import random
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import TableAction, TableObservation
except ImportError:
    from models import TableAction, TableObservation

ROWS = [
    {"city": "Madrid", "fruit": "apples", "kg": 30},
    {"city": "Madrid", "fruit": "pears", "kg": 12},
    {"city": "Paris", "fruit": "apples", "kg": 25},
    {"city": "Paris", "fruit": "pears", "kg": 40},
    {"city": "Rome", "fruit": "apples", "kg": 18},
    {"city": "Rome", "fruit": "pears", "kg": 22},
]
TASKS = [  # (question, gold answer). The gold answer never leaves the server.
    ("How many kg of apples were sold in total?", "73"),
    ("Which city sold the most pears?", "Paris"),
    ("How many kg of fruit did Rome sell?", "40"),
]
MAX_STEPS = 10


class TableEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True  # each session gets its own instance and state

    def __init__(self):
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._question, self._gold = TASKS[0]

    def reset(self, seed=None, episode_id=None, task_id=None, **kwargs) -> TableObservation:
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        if task_id is None:
            task_id = random.Random(seed).randrange(len(TASKS))
        self._question, self._gold = TASKS[task_id]
        return TableObservation(question=self._question, result="Columns: city, fruit, kg", done=False, reward=0.0)

    def step(self, action: TableAction, **kwargs) -> TableObservation:
        self._state.step_count += 1
        if action.tool == "submit_answer":
            reward = 1.0 if action.value.strip().lower() == self._gold.lower() else 0.0
            return TableObservation(question=self._question, result="Answer received.", done=True, reward=reward)
        rows = [row for row in ROWS if str(row.get(action.column, "")).lower() == action.value.strip().lower()]
        result = "\n".join(str(row) for row in rows) or "No rows match."
        done = self._state.step_count >= MAX_STEPS  # out of steps without an answer: reward 0
        return TableObservation(question=self._question, result=result, done=done, reward=0.0)

    @property
    def state(self) -> State:
        return self._state
