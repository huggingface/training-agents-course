---
title: Table Env
emoji: 🍎
colorFrom: gray
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Table Env

A small OpenEnv environment for the Training Agents course. The agent gets a question about a fruit sales table it can't see directly. It calls `filter` to read the rows where a column has a value and `submit_answer` to answer. The environment keeps the gold answer and returns a reward of 1.0 for a correct answer and 0.0 otherwise.

```python
from table_env import TableAction, TableEnv

with TableEnv(base_url="http://localhost:8000").sync() as env:
    result = env.reset(task_id=0)
    print(result.observation.question)
    result = env.step(TableAction(tool="filter", column="fruit", value="apples"))
    print(result.observation.result)
    result = env.step(TableAction(tool="submit_answer", value="73"))
    print(result.reward, result.done)
```

Run it locally with `uv run server`.
