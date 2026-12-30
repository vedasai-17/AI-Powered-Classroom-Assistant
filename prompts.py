"""The answer modes and the prompt. Training and the app both use this file."""

MODES = {
    "NOTES": "Definition, key points and an example",
    "SIMPLE": "Plain words with an everyday comparison",
    "STEPS": "Numbered steps and a final answer",
    "EXAM": "Numbered points for an exam answer",
    "QUIZ": "Three questions with answers at the end",
}
DEFAULT_MODE = "NOTES"


def build_prompt(question, mode=DEFAULT_MODE):
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode}")
    return f"Instruct: [{mode}] {question}\nOutput:"
