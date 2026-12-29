# inference_engine.py

import os
import torch
from pathlib import Path
from threading import Thread
from transformers import AutoTokenizer, TextIteratorStreamer
from optimum.intel.openvino import OVModelForCausalLM

# Model folder: set the PHI2_MODEL_DIR environment variable to override.
# Default is a "phi2_openvino" folder next to this script.
MODEL_DIR = os.environ.get(
    "PHI2_MODEL_DIR", str(Path(__file__).resolve().parent / "phi2_openvino")
)
TOKENIZER_DIR = MODEL_DIR

# ✅ Load model and tokenizer at the top level
print("🔁 Loading model...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
model = OVModelForCausalLM.from_pretrained(MODEL_DIR, device="CPU")
print("✅ Model loaded!")

# Same prompt format that tuning.py used for fine-tuning.
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

# Added to every question, because the model answers in 2-3 sentences otherwise.
DETAIL_REQUEST = (
    "Give a detailed answer for a student: first a short definition, then at "
    "least five key points with an explanation of each, then a simple example."
)

# Longest answer, in tokens (about 450 words).
MAX_NEW_TOKENS = 600

# After its answer the model may start a new "### Instruction" block (sometimes
# written "## Instruction"). Stop there.
STOP_TEXT = "\n##"


def generate_response(question):
    prompt = PROMPT_TEMPLATE.format(
        instruction=f"{question}\n\n{DETAIL_REQUEST}"
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        streamer=streamer,
        stop_strings=[STOP_TEXT],
        tokenizer=tokenizer,
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    yield from cut_at_stop(streamer)


def cut_at_stop(pieces, stop=STOP_TEXT):
    """Yield streamed text up to the stop text, which may be split across pieces."""
    pending = ""
    for piece in pieces:
        pending += piece
        if stop in pending:
            yield pending.split(stop, 1)[0].rstrip()
            return
        # Hold back an ending that could be the beginning of the stop text.
        keep = next((n for n in range(len(stop) - 1, 0, -1) if pending.endswith(stop[:n])), 0)
        ready = pending[: len(pending) - keep]
        pending = pending[len(pending) - keep :]
        if ready:
            yield ready
    if pending:
        yield pending
