"""Step 1: LoRA fine-tuning of Phi-2 on the five answer modes in tuning_data_modes.json.

Only small low-rank adapter matrices are trained; the base weights stay frozen.
Training always starts from the base model, never from an older adapter.
After training, the adapter is merged into the base model so the result is a
normal Hugging Face model that can be exported to OpenVINO (step 2).

Usage (needs a GPU):
    python training/tuning.py
    python training/tuning.py --epochs 2 --rank 32
"""
import argparse
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from mode_data import load_rows, split_by_question
from prompts import build_prompt


def build_example(tokenizer, row, max_len):
    """Turn one row into token ids and labels.

    Labels of -100 are ignored by the loss. Only the prompt gets -100, so the
    model learns the answer and also the EOS token that tells it to stop.
    """
    prompt = build_prompt(row["instruction"], row["mode"])
    prompt_ids = tokenizer(prompt)["input_ids"]
    answer_ids = tokenizer(" " + row["response"])["input_ids"] + [tokenizer.eos_token_id]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    if len(input_ids) > max_len:
        raise ValueError(f"Too long ({len(input_ids)} tokens), EOS would be cut: {row['instruction']}")
    return torch.tensor([input_ids]), torch.tensor([labels])


@torch.no_grad()
def average_loss(model, examples, device):
    model.eval()
    total = 0.0
    for input_ids, labels in examples:
        total += model(input_ids=input_ids.to(device), labels=labels.to(device)).loss.item()
    return total / len(examples)


def train_one_epoch(model, examples, optimizer, grad_accum, device):
    """Go through all the examples once, one at a time, in a new random order."""
    model.train()
    random.shuffle(examples)
    total = 0.0
    for step, (input_ids, labels) in enumerate(examples, start=1):
        loss = model(input_ids=input_ids.to(device), labels=labels.to(device)).loss
        (loss / grad_accum).backward()
        total += loss.item()
        if step % grad_accum == 0 or step == len(examples):
            optimizer.step()
            optimizer.zero_grad()
        if step % 100 == 0:
            print(f"  {step}/{len(examples)}  loss so far: {total / step:.4f}")
    return total / len(examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_model", default="microsoft/phi-2")
    parser.add_argument("--data", default="data/tuning_data_modes.json")
    parser.add_argument("--adapter_dir", default="phi2_lora_modes", help="New folder for the LoRA adapter")
    parser.add_argument("--merged_dir", default="phi2_finetuned_modes", help="New folder for the merged model")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA scaling")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad_accum", type=int, default=8, help="Update the weights after this many examples")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Never overwrite an older adapter or model.
    for folder in (args.adapter_dir, args.merged_dir):
        if Path(folder).exists():
            raise SystemExit(f"{folder} already exists. Choose another folder name.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    print(f"Device: {device}, dtype: {args.dtype}")

    # 1. Data
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    train_rows, val_rows, test_rows = split_by_question(load_rows(args.data))
    train = [build_example(tokenizer, row, args.max_len) for row in train_rows]
    val = [build_example(tokenizer, row, args.max_len) for row in val_rows]
    test = [build_example(tokenizer, row, args.max_len) for row in test_rows]
    print(f"Training rows: {len(train)}, validation rows: {len(val)}, test rows: {len(test)}")

    # 2. Base model with a new LoRA adapter on all linear layers, except the output head
    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    print(f"Test loss before training: {average_loss(model, test, device):.4f}")
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 3. Train, and save the adapter only when the validation loss gets better
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train, optimizer, args.grad_accum, device)
        val_loss = average_loss(model, val, device)
        print(f"Epoch {epoch}/{args.epochs}  training loss: {train_loss:.4f}  validation loss: {val_loss:.4f}")
        if val_loss < best_loss:
            best_loss = val_loss
            model.save_pretrained(args.adapter_dir)
            print(f"  Best so far, saved to {args.adapter_dir}")

    # 4. Load the best adapter on a clean base model, test it and merge it
    del model, optimizer
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    print(f"Test loss after training: {average_loss(model, test, device):.4f}")

    merged = model.merge_and_unload()
    merged.save_pretrained(args.merged_dir)
    tokenizer.save_pretrained(args.merged_dir)
    print(f"Saved the adapter to {args.adapter_dir} and the merged model to {args.merged_dir}")


if __name__ == "__main__":
    main()
