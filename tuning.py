"""Step 1: LoRA fine-tuning of Phi-2 on the educational Q&A pairs in tuning_data.json.

Only small low-rank adapter matrices are trained; the base weights stay frozen.
After training, the adapters are merged back into the base model so the result
is a normal Hugging Face model that can be exported to OpenVINO (step 2).

Usage:
    python tuning.py                       # Phi-2, 3 epochs
    python tuning.py --epochs 5 --rank 32
"""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

# The same template is used at inference time (see inference_engine.py).
PROMPT_TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"


def build_example(tokenizer, item, max_len):
    """Tokenize one Q&A pair. Only the answer tokens count toward the loss."""
    prompt_ids = tokenizer(PROMPT_TEMPLATE.format(instruction=item["instruction"]))["input_ids"]
    answer_ids = tokenizer(item["response"] + tokenizer.eos_token)["input_ids"]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return torch.tensor([input_ids]), torch.tensor([labels])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_model", default="microsoft/phi-2")
    parser.add_argument("--data", default="tuning_data.json")
    parser.add_argument("--adapter_dir", default="phi2_lora", help="Where the LoRA adapter is saved")
    parser.add_argument("--merged_dir", default="phi2_finetuned", help="Where the merged model is saved")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA scaling")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    print(f"Device: {device}, dtype: {args.dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=dtype).to(device)

    # LoRA on all linear layers (attention + MLP), except the output head.
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    with open(args.data, "r", encoding="utf-8") as f:
        data = json.load(f)
    examples = [build_example(tokenizer, item, args.max_len) for item in data]
    print(f"Training on {len(examples)} examples for {args.epochs} epochs")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    for epoch in range(args.epochs):
        random.shuffle(examples)
        total_loss = 0.0
        for step, (input_ids, labels) in enumerate(examples, start=1):
            out = model(input_ids=input_ids.to(device), labels=labels.to(device))
            (out.loss / args.grad_accum).backward()
            total_loss += out.loss.item()
            if step % args.grad_accum == 0 or step == len(examples):
                optimizer.step()
                optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{args.epochs}  avg loss: {total_loss / len(examples):.4f}")

    # Save the small adapter, then merge it into the base weights.
    model.save_pretrained(args.adapter_dir)
    model.eval()
    merged = model.merge_and_unload()

    # Quick check: answer the first training question.
    prompt = PROMPT_TEMPLATE.format(instruction=data[0]["instruction"])
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        output = merged.generate(**inputs, max_new_tokens=60, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    print("\nSample answer:", tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

    merged.save_pretrained(args.merged_dir)
    tokenizer.save_pretrained(args.merged_dir)
    print(f"\nSaved LoRA adapter to {Path(args.adapter_dir)} and merged model to {Path(args.merged_dir)}")


if __name__ == "__main__":
    main()
