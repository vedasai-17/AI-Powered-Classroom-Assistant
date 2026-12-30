# inference_engine.py

import os
import re
import torch
from pathlib import Path
from threading import Event, Thread
from transformers import AutoTokenizer, StoppingCriteriaList, TextIteratorStreamer
from optimum.intel.openvino import OVModelForCausalLM

from current_facts import answer_current_fact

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

# Added to questions that need explaining, because the model answers in 2-3
# sentences otherwise.
DETAIL_REQUEST = (
    "Give a detailed answer for a student as a numbered list: first a short "
    "definition, then five key points with an explanation of each, then a "
    "simple example."
)

# The answer is started for the model, so it does not skip the list.
ANSWER_START = "1. **Definition:**"

# Questions with a short answer, such as "Who invented the telephone?".
FACT_QUESTION = re.compile(
    r"^\W*(?:(?:who|whom|whose|when|where|which|is|are|was|were|does|did)\b"
    r"|(?:in|on|at) (?:which|what)\b"
    r"|how (?:many|much|old|tall|far|long|big|high|deep|fast|heavy)\b"
    r"|what (?:year|date|day|colou?r)\b"
    r"|what(?:'s| is| was| are) (?:\d|the (?:\w+ )?(?:capital|name|currency|population|"
    r"formula|symbol|value|boiling point|melting point|speed|largest|smallest|biggest|"
    r"longest|highest|tallest|president|prime minister)\b))",
    re.IGNORECASE,
)
WANTS_DETAIL = re.compile(
    r"\b(?:explain|describe|detail|details|why|discuss|elaborate|difference|compare)\b",
    re.IGNORECASE,
)
# Questions that ask for a table, such as "Explain logic gates with truth tables".
# "Periodic table" is a topic, not a request for a table.
WANTS_TABLE = re.compile(r"(?<!periodic )\btables?\b|\btabular\b", re.IGNORECASE)
ONE_TABLE_REQUEST = "Explain it in one or two sentences, then show the table."
MANY_TABLES_REQUEST = (
    "Take each type or part one at a time. Explain it in one sentence, then show "
    "its table."
)
TABLE_MAX_NEW_TOKENS = 800

# After this many characters an answer with tables ends with its current table.
TABLES_LONG_ENOUGH = 1600
TABLE_END = re.compile(r"\| *\n *\n")

SHORT_REQUEST = "Give only the direct answer in one short sentence."
SHORT_MAX_NEW_TOKENS = 80

# Facts that change with time. The model is offline and cannot look them up.
CHANGES_WITH_TIME = re.compile(
    r"\b(?:currently|latest|newest|right now|today|nowadays|this year)\b"
    r"|\bcurrent (?:population|champion|record|price|ceo|captain)\b",
    re.IGNORECASE,
)
OLD_FACTS_NOTE = (
    "\n\n*Note: I work offline and my knowledge is a few years old, so this may "
    "have changed. Please check it.*"
)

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


def wants_short_answer(question):
    return bool(FACT_QUESTION.search(question)) and not WANTS_DETAIL.search(question)


def generate_response(question):
    known_answer = answer_current_fact(question)
    if known_answer:
        yield known_answer
        return

    table = WANTS_TABLE.search(question)
    short = not table and wants_short_answer(question)
    if table:
        many = table.group().lower() == "tables"
        request = MANY_TABLES_REQUEST if many else ONE_TABLE_REQUEST
        answer_start, max_new_tokens = "", TABLE_MAX_NEW_TOKENS
    elif short:
        request, answer_start, max_new_tokens = SHORT_REQUEST, "", SHORT_MAX_NEW_TOKENS
    else:
        request, answer_start, max_new_tokens = DETAIL_REQUEST, ANSWER_START, MAX_NEW_TOKENS
    prompt = PROMPT_TEMPLATE.format(instruction=f"{question}\n\n{request}") + answer_start
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    cancelled = Event()

    def is_cancelled(input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), cancelled.is_set(), dtype=torch.bool)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        streamer=streamer,
        stopping_criteria=StoppingCriteriaList([is_cancelled]),
    )

    if short or table:
        # A fact or a table has one right answer, so always take the most likely word.
        generation_kwargs.update(do_sample=False)
    else:
        generation_kwargs.update(do_sample=True, top_p=0.95, temperature=0.7)

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    try:
        yield answer_start
        pieces = cut_at_stop(streamer)
        if short:
            yield first_line(pieces)
        elif table:
            yield from end_with_table(pieces)
        else:
            yield from end_with_line(pieces)
        if CHANGES_WITH_TIME.search(question):
            yield OLD_FACTS_NOTE
    finally:
        # Also runs when the caller stops early, so two answers never overlap.
        cancelled.set()
        thread.join()


def first_line(pieces):
    """Return the first line that has text."""
    text = ""
    for piece in pieces:
        text = (text + piece).lstrip()
        if "\n" in text:
            break
    return text.split("\n", 1)[0].rstrip()


def end_with_line(pieces, long_enough=LONG_ENOUGH):
    """Yield text and stop at the first line end once it is long enough."""
    length = 0
    for piece in pieces:
        if length >= long_enough and "\n" in piece:
            yield piece.split("\n", 1)[0]
            return
        length += len(piece)
        yield piece


def end_with_table(pieces, long_enough=TABLES_LONG_ENOUGH):
    """Yield text and stop after a complete table once it is long enough."""
    text = ""
    for piece in pieces:
        shown = len(text)
        text += piece
        table_end = TABLE_END.search(text, long_enough)
        if table_end:
            yield text[shown : table_end.end()]
            return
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
