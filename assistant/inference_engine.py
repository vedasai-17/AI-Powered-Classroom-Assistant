# inference_engine.py

import os
import re
import torch
from pathlib import Path
from threading import Event, Thread
from transformers import AutoTokenizer, StoppingCriteriaList, TextIteratorStreamer
from optimum.intel.openvino import OVModelForCausalLM

from assistant.basic_facts import answer_basic_fact
from assistant.current_facts import answer_current_fact
from assistant.formula_notes import find_formula_note
from assistant.maths_solver import solve_maths
from assistant.number_words import answer_number_in_words
from assistant.subject_prompts import (
    COMPARE_SAMPLE,
    DIRECT_SAMPLE,
    GENERAL_SAMPLE,
    LIST_SAMPLE,
    WORD_PROBLEM,
    build_subject_prompt,
    find_sample,
)

# Model folder: set the PHI2_MODEL_DIR environment variable to override.
# Default is a "phi2_openvino" folder in the project folder.
MODEL_DIR = os.environ.get(
    "PHI2_MODEL_DIR", str(Path(__file__).resolve().parent.parent / "phi2_openvino")
)
TOKENIZER_DIR = MODEL_DIR

# ✅ Load model and tokenizer at the top level
print("🔁 Loading model...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
model = OVModelForCausalLM.from_pretrained(MODEL_DIR, device="CPU")
print("✅ Model loaded!")

# Same prompt format that tuning.py used for fine-tuning.
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"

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

# The app shows a checked note, and the model continues with a simple explanation.
NOTE_PROMPT = "Question: {question}\n\nSolution:\n{note}\n\n**In simple words:**"
NOTE_MAX_NEW_TOKENS = 150

SHORT_REQUEST = "Give only the direct answer in one short sentence."
SHORT_MAX_NEW_TOKENS = 80
DIRECT_MAX_NEW_TOKENS = 150

GREETING = re.compile(r"^\W*(?:hi+|hello|hey|good (?:morning|afternoon|evening))\W*$", re.IGNORECASE)
GREETING_REPLY = "Hello! Ask me any school question, for example: *Explain photosynthesis*."

# Phi-2 knows mainly English, and its translations are wrong.
OTHER_LANGUAGE = re.compile(
    r"\btranslate\b|\b(?:in|into|to) (?:hindi|telugu|tamil|kannada|malayalam|marathi|bengali|"
    r"gujarati|punjabi|urdu|sanskrit|french|spanish|german)\b",
    re.IGNORECASE,
)
ENGLISH_ONLY_REPLY = "Sorry, I can answer only in English. I cannot translate correctly."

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

# A list ends sooner (about 8 items), because later items are often wrong.
LIST_LONG_ENOUGH = 450

# Above 1.0 the model avoids words it already used, so it does not repeat a line
# again and again. Not used for maths and science, where symbols must repeat.
REPETITION_PENALTY = 1.1

# Longest answer, in tokens, if no line ends before that.
MAX_NEW_TOKENS = 650

# The last line of a comparison, up to its line end.
SUMMARY_LINE = re.compile(r"In short:[^\n]*(?=\n)")

# After its answer the model may make up a new "### Instruction" block or some
# exercises. Stop there, but keep normal headings in an answer.
NEW_BLOCK = re.compile(
    r"\n(#+[^\n]*\b(instructions?|response|input|questions?|exercises?|use ?cases?)\b"
    r"|[\w *-]{0,40}\b(exercises?|questions?)\b[ *\d]*:)",
    re.IGNORECASE,
)
# The end of the text so far, if it could still become a new block.
MAYBE_NEW_BLOCK = re.compile(r"\n(#[^\n]*|[\w *-]{0,50})$")


def wants_short_answer(question):
    needs_more = WANTS_DETAIL.search(question) or WORD_PROBLEM.search(question)
    return bool(FACT_QUESTION.search(question)) and not needs_more


def generate_response(question):
    if GREETING.search(question):
        yield GREETING_REPLY
        return

    if OTHER_LANGUAGE.search(question):
        yield ENGLISH_ONLY_REPLY
        return

    known_answer = (
        answer_basic_fact(question)
        or answer_number_in_words(question)
        or solve_maths(question)
        or answer_current_fact(question)
    )
    if known_answer:
        yield known_answer
        return

    answer_start = ""
    long_enough = LONG_ENOUGH
    sample = None
    repetition_penalty = 1.0
    table = WANTS_TABLE.search(question)
    short = not table and wants_short_answer(question)
    note = None if table or short else find_formula_note(question)
    if table:
        many = table.group().lower() == "tables"
        request = MANY_TABLES_REQUEST if many else ONE_TABLE_REQUEST
        prompt = PROMPT_TEMPLATE.format(instruction=f"{question}\n\n{request}")
        max_new_tokens = TABLE_MAX_NEW_TOKENS
    elif short:
        prompt = PROMPT_TEMPLATE.format(instruction=f"{question}\n\n{SHORT_REQUEST}")
        max_new_tokens = SHORT_MAX_NEW_TOKENS
    elif note:
        prompt = NOTE_PROMPT.format(question=question, note=note)
        answer_start = f"{note}\n\n**In simple words:**\n"
        max_new_tokens = NOTE_MAX_NEW_TOKENS
    else:
        prompt, answer_start = build_subject_prompt(question)
        max_new_tokens = MAX_NEW_TOKENS
        sample = find_sample(question)
        if sample is DIRECT_SAMPLE:
            max_new_tokens = DIRECT_MAX_NEW_TOKENS
        if sample is LIST_SAMPLE:
            long_enough = LIST_LONG_ENOUGH
        if sample in (LIST_SAMPLE, GENERAL_SAMPLE):
            repetition_penalty = REPETITION_PENALTY
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    cancelled = Event()

    def is_cancelled(input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), cancelled.is_set(), dtype=torch.bool)

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # always take the most likely word, to avoid made-up facts
        repetition_penalty=repetition_penalty,
        streamer=streamer,
        stopping_criteria=StoppingCriteriaList([is_cancelled]),
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    try:
        yield answer_start
        pieces = cut_at_stop(streamer)
        if short:
            yield first_part(pieces, end="\n")
        elif note or sample is DIRECT_SAMPLE:
            yield first_part(pieces, end="\n\n")
        elif table:
            yield from end_with_table(pieces)
        elif sample is COMPARE_SAMPLE:
            yield from end_with_line(end_with_summary(pieces), long_enough)
        else:
            yield from end_with_line(pieces, long_enough)
        if CHANGES_WITH_TIME.search(question):
            yield OLD_FACTS_NOTE
    finally:
        # Also runs when the caller stops early, so two answers never overlap.
        cancelled.set()
        thread.join()


def first_part(pieces, end):
    """Return the text before the first `end`, for example the first line."""
    text = ""
    for piece in pieces:
        text = (text + piece).lstrip()
        if end in text:
            break
    text = text.split(end, 1)[0].rstrip()
    # "** 206**" would not be shown in bold, so remove the space inside the stars.
    return re.sub(r"\*\*(.+?)\*\*", lambda bold: f"**{bold[1].strip()}**", text)


def end_with_line(pieces, long_enough=LONG_ENOUGH):
    """Yield text and stop at the first line end once it is long enough."""
    length = 0
    for piece in pieces:
        if length >= long_enough and "\n" in piece:
            yield piece.split("\n", 1)[0]
            return
        length += len(piece)
        yield piece


def end_with_summary(pieces):
    """Yield text and stop after the "In short:" line, the last part of a comparison."""
    text = ""
    for piece in pieces:
        shown = len(text)
        text += piece
        summary_end = SUMMARY_LINE.search(text)
        if summary_end:
            yield text[shown : summary_end.end()]
            return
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
