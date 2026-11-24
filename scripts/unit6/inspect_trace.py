# /// script
# dependencies = [
#     "trl==1.18.1",
#     "transformers==5.23.0",
#     "datasets==5.2.0",
#     "jinja2==3.1.6",
# ]
# ///
"""
Unit 6: open one trace captured from the OpenCode agent, and see which of its tokens training learns
from. Runs on a laptop, with no GPU and no token:

uv run scripts/unit6/inspect_trace.py --row 0
"""
import argparse

from datasets import load_dataset
from transformers import AutoTokenizer
from trl.chat_template_utils import get_training_chat_template

parser = argparse.ArgumentParser()
parser.add_argument("--row", type=int, default=0, help="Which trace to open.")
args = parser.parse_args()

row = load_dataset("training-agents-course/smoldataenvs-opencode-traces", "500", split="train")[args.row]
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B")
template = get_training_chat_template(tokenizer, require_prefix_preservation=False)

print(len(row["messages"]), "messages:", [m["role"] for m in row["messages"]][:12], "...")
print(len(row["tools"]), "tools:", [t["function"]["name"] for t in row["tools"]])

out = tokenizer.apply_chat_template(
    row["messages"], tools=row["tools"], chat_template=template,
    tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
)
ids, mask = out["input_ids"], out["assistant_masks"]
print(f"{len(ids)} tokens, {sum(mask)} trained ({sum(mask) / len(ids):.1%})")
print("first trained text:", repr(tokenizer.decode([t for t, m in zip(ids, mask) if m][:80])))
