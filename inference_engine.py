# inference_engine.py

import os
import re
import torch
from pathlib import Path
from threading import Event, Thread
from transformers import AutoTokenizer, StoppingCriteriaList, TextIteratorStreamer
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
    "Give a detailed answer for a student as a numbered list: first a short "
    "definition, then five key points with an explanation of each, then a "
    "simple example."
)

# The answer is started for the model, so it does not skip the list.
ANSWER_START = "1. **Definition:**"

# After this many characters (about 250 words) the answer ends with its current
# line, so it is not cut off in the middle of a sentence.
LONG_ENOUGH = 1500

# Longest answer, in tokens, if no line ends before that.
MAX_NEW_TOKENS = 500

# After its answer the model may make up a new "### Instruction" block or some
# exercises. Stop there, but keep normal headings in an answer.
NEW_BLOCK = re.compile(
    r"\n(#+[^\n]*\b(instructions?|response|input|questions?|exercises?|use ?cases?)\b"
    r"|[\w *-]{0,40}\bexercises?\b[ *]*:)",
    re.IGNORECASE,
)
# The end of the text so far, if it could still become a new block.
MAYBE_NEW_BLOCK = re.compile(r"\n(#[^\n]*|[\w *-]{0,50})$")


def generate_response(question):
    prompt = PROMPT_TEMPLATE.format(
        instruction=f"{question}\n\n{DETAIL_REQUEST}"
    ) + ANSWER_START
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    cancelled = Event()

    def is_cancelled(input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), cancelled.is_set(), dtype=torch.bool)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        streamer=streamer,
        stopping_criteria=StoppingCriteriaList([is_cancelled]),
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    try:
        yield ANSWER_START
        yield from end_with_line(cut_at_stop(streamer))
    finally:
        # Also runs when the caller stops early, so two answers never overlap.
        cancelled.set()
        thread.join()


def end_with_line(pieces, long_enough=LONG_ENOUGH):
    """Yield text and stop at the first line end once it is long enough."""
    length = 0
    for piece in pieces:
        if length >= long_enough and "\n" in piece:
            yield piece.split("\n", 1)[0]
            return
        length += len(piece)
        yield piece


def cut_at_stop(pieces):
    """Yield streamed text up to a new block, which may be split across pieces."""
    pending = ""
    for piece in pieces:
        pending += piece
        new_block = NEW_BLOCK.search(pending)
        if new_block:
            yield pending[: new_block.start()].rstrip()
            return
        maybe = MAYBE_NEW_BLOCK.search(pending)
        keep_from = maybe.start() if maybe else len(pending)
        if keep_from:
            yield pending[:keep_from]
            pending = pending[keep_from:]
    # Leave out a heading that was started but has no text.
    yield re.sub(r"\n#+ *$", "", pending)
