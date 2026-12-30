"""Prints the answers to 5 held-out questions in all their suitable modes.

Usage:
    python training/compare_modes.py
    python training/compare_modes.py --model phi2_finetuned_modes
"""
import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mode_data import load_rows, split_by_question
from prompts import build_prompt


def pick_questions(test_rows):
    """Return 3 questions to explain and 2 questions with steps, with their modes."""
    modes = {}
    for row in test_rows:
        modes.setdefault(row["instruction"], []).append(row["mode"])
    explain = [question for question in modes if len(modes[question]) >= 4]
    steps = [question for question in modes if "STEPS" in modes[question]]
    return {question: modes[question] for question in explain[:3] + steps[:2]}


@torch.no_grad()
def ask(model, tokenizer, question, mode, max_new_tokens):
    inputs = tokenizer(build_prompt(question, mode), return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    stopped = new_tokens[-1].item() == tokenizer.eos_token_id
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), stopped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="phi2_finetuned_modes")
    parser.add_argument("--data", default="data/tuning_data_modes.json")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device)
    model.eval()

    _, _, test_rows = split_by_question(load_rows(args.data))
    for question, modes in pick_questions(test_rows).items():
        print("=" * 80)
        print("QUESTION:", question)
        for mode in modes:
            answer, stopped = ask(model, tokenizer, question, mode, args.max_new_tokens)
            print(f"\n--- {mode} (stopped by itself: {'yes' if stopped else 'no'})\n{answer}")


if __name__ == "__main__":
    main()
