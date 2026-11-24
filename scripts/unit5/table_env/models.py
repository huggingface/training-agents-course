"""Data models for the table environment."""

from typing import Literal

from openenv.core.env_server.types import Action, Observation
from pydantic import Field


class TableAction(Action):
    """One tool call: "filter" with a column and a value, or "submit_answer" with the answer as value."""

    tool: Literal["filter", "submit_answer"] = Field(..., description="The tool to call")
    column: str = Field(default="", description="Column to filter on")
    value: str = Field(default="", description="Value to match, or the answer")


class TableObservation(Observation):
    """What the agent sees: the question and the result of its last tool call."""

    question: str = Field(default="", description="The question to answer")
    result: str = Field(default="", description="Result of the last tool call")
