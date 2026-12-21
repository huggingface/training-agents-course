[![Training Agents](brand/readme-banner-1280x400.png)](https://huggingface.co/learn/training-agents-course)

# Training Agents

The Training Agents course teaches how language models are post-trained (supervised fine-tuning, distillation and reinforcement learning), using a coding agent as the running example in Units 1 to 4. Later units train a data-analysis agent in an RL environment and cover training through agent harnesses.

Every exercise is a script that runs on [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs), so you don't need a GPU of your own. Doing all of them, with their evaluations, costs about $21 to $22.50.

- **Read the course:** [hf.co/learn/training-agents-course](https://huggingface.co/learn/training-agents-course)
- **Sign up:** follow the [course organization](https://huggingface.co/training-agents-course) on the Hub

Units 0 to 4 are out now, Units 5 to 7 are coming next week.

| Unit | Topic | Description |
| ---- | ----- | ----------- |
| 0 | Welcome | Onboarding and setup |
| 1 | Foundations | What it means to train an agent, traces, evaluation |
| 2 | SFT on agent traces | Learning from a stronger model's traces |
| 3 | Distillation | Learning from a teacher's tokens or probabilities |
| 4 | RL with GRPO | Learning from a score on the model's own answers |
| 5 | RL environments | Learning from acting in an environment, on data-analysis tasks |
| 6 | Harnesses and scale | Training through a real agent harness, async RL |
| 7 | Final project | Training the best data-analysis agent you can, for the Final certificate |

## Prerequisites

- Familiarity with LLMs. Fine-tuning experience helps but isn't required (see the [LLM Course](https://huggingface.co/learn/llm-course))
- Python and the command line
- A Hugging Face account ([hf.co/join](https://hf.co/join))

## Repository layout

- `units/en/`: course pages (`.mdx`) and `_toctree.yml`
- `scripts/unitN/`: the scripts each hands-on runs on HF Jobs, with pinned versions
- `tests/`: checks that the copies of shared code in the scripts stay identical
- `.github/workflows/`: documentation build with [doc-builder](https://github.com/huggingface/doc-builder), and the tests on every pull request

## Preview locally

```bash
pip install hf-doc-builder watchdog
doc-builder preview training-agents-course units/en --not_python_module
```

## Contributing

- Found a bug? Open an issue.
- Want to improve content? Submit a PR.
- Want to add a unit? Open an issue first to discuss it.

## Instructors

- [Sergio Paniego](https://huggingface.co/sergiopaniego), Hugging Face
- [Ben Burtenshaw](https://huggingface.co/burtenshaw), Hugging Face

## Citing the course

```bibtex
@misc{training-agents-course,
  author = {Paniego, Sergio and Burtenshaw, Ben},
  title = {Training Agents},
  year = {2026},
  howpublished = {\url{https://github.com/huggingface/training-agents-course}},
  note = {GitHub repository},
}
```
