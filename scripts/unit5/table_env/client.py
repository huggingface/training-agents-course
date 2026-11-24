"""Client for the table environment."""

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import TableAction, TableObservation


class TableEnv(EnvClient[TableAction, TableObservation, State]):
    def _step_payload(self, action: TableAction) -> dict:
        return {"tool": action.tool, "column": action.column, "value": action.value}

    def _parse_result(self, payload: dict) -> StepResult[TableObservation]:
        obs = payload.get("observation", {})
        observation = TableObservation(
            question=obs.get("question", ""),
            result=obs.get("result", ""),
            done=payload.get("done", False),
            reward=payload.get("reward"),
        )
        return StepResult(observation=observation, reward=payload.get("reward"), done=payload.get("done", False))

    def _parse_state(self, payload: dict) -> State:
        return State(episode_id=payload.get("episode_id"), step_count=payload.get("step_count", 0))
