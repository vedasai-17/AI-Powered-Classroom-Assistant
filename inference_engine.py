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

def generate_response(question):
    prompt = PROMPT_TEMPLATE.format(instruction=question)
    inputs = tokenizer(prompt, return_tensors="pt")
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    generation_kwargs = dict(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        top_p=0.95,
        temperature=0.7,
        streamer=streamer
    )

    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for token in streamer:
        yield token
