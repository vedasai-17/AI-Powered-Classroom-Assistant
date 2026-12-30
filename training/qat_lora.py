"""Optional step: quantization-aware training (QAT) with NNCF, using absorbable LoRA adapters.

Phi-2's weights are compressed to INT4 with fake-quantizers + LoRA adapters (NNCF "FQ_LORA" format).
The adapters and quantizer scales are then trained so that the compressed model imitates the
original FP model (knowledge distillation). Afterwards the quantizers are stripped and the model is
exported to OpenVINO with real INT4 weights.

Based on the official NNCF example:
https://github.com/openvinotoolkit/nncf/tree/develop/examples/llm_compression/torch/distillation_qat_with_lora
(Apache License 2.0, Copyright Intel Corporation)

Requirements: a CUDA GPU with ~16 GB memory, `pip install datasets`.
This is much heavier than convert_to_openvino.py, which does post-training compression on CPU.

Usage:
    python training/qat_lora.py --pretrained phi2_finetuned --output_dir qat_output
    # the final model is written to qat_output/last (copy it to phi2_openvino to use it in the app)
"""
import argparse
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from optimum.exporters.openvino.convert import export_from_model
from torch import Tensor, nn
from transformers import AutoModelForCausalLM, AutoTokenizer

import nncf
from nncf.data.dataset import Dataset
from nncf.parameters import CompressionFormat, CompressWeightsMode, StripFormat
from nncf.quantization.advanced_parameters import AdvancedAWQParameters, AdvancedCompressionParameters
from nncf.quantization.quantize_model import compress_weights
from nncf.torch import load_from_config
from nncf.torch.function_hook.wrapper import get_hook_storage
from nncf.torch.quantization.layers import AsymmetricLoraQuantizer, SymmetricLoraQuantizer


def get_wikitext2(num_samples: int, seqlen: int, tokenizer: Any, device: str) -> list[Tensor]:
    """Random token windows of length `seqlen` from wikitext-2 (general text, so the model does not over-fit)."""
    traindata = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    limit = num_samples * seqlen // 4
    text = "".join([" \n" if s == "" else s for s in traindata["text"][:limit]])
    ids = tokenizer(text, return_tensors="pt").input_ids
    samples = []
    for _ in range(num_samples):
        i = torch.randint(0, ids.shape[1] - seqlen - 1, (1,)).item()
        samples.append(ids[:, i : i + seqlen].to(device))
    return samples


def get_model_input(input_ids: Tensor) -> dict[str, Tensor]:
    attention_mask = torch.ones_like(input_ids)
    position_ids = torch.cumsum(attention_mask, dim=1) - 1
    return {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids}


@torch.no_grad()
def calc_hiddens(model: nn.Module, samples: list[Tensor]) -> list[Tensor]:
    """Teacher outputs (last hidden states of the uncompressed model)."""
    return [model.model(**get_model_input(x)).last_hidden_state for x in samples]


def kl_div(student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
    n = student_logits.shape[-1]
    return F.kl_div(
        input=F.log_softmax(student_logits.view(-1, n), dim=-1),
        target=F.log_softmax(teacher_logits.view(-1, n), dim=-1),
        log_target=True,
        reduction="batchmean",
    )


def set_trainable(model: nn.Module, lora_lr: float, fq_lr: float) -> list[dict[str, Any]]:
    """Train only the LoRA adapters and quantizer scales of the 4-bit quantizers."""
    model.requires_grad_(False)
    scales, adapters_to_train = [], []
    for _, module in get_hook_storage(model).named_hooks():
        if isinstance(module, (AsymmetricLoraQuantizer, SymmetricLoraQuantizer)) and module.num_bits == 4:
            module.enable_gradients()
            adapters = module.get_adapters()
            adapters_to_train.extend(adapters.values())
            scales.extend(p for name, p in module.get_trainable_params().items() if name not in adapters)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {n_train:,d} / {n_all:,d} ({100 * n_train / n_all:.3f}%)")
    model.train()
    return [{"params": adapters_to_train, "lr": lora_lr}, {"params": scales, "lr": fq_lr}]


def save_checkpoint(model: nn.Module, ckpt_file: Path, model_state: bool) -> None:
    ckpt = {"nncf_state_dict": get_hook_storage(model).state_dict(), "nncf_config": nncf.torch.get_config(model)}
    if model_state:
        ckpt["model_state"] = model.state_dict()
    torch.save(ckpt, ckpt_file)


def load_checkpoint(model: nn.Module, ckpt_file: Path) -> nn.Module:
    ckpt = torch.load(ckpt_file, weights_only=False, map_location="cpu")
    model = load_from_config(model, ckpt["nncf_config"])
    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    get_hook_storage(model).load_state_dict(ckpt["nncf_state_dict"])
    return model


@torch.no_grad()
def export_to_openvino(pretrained: str, ckpt_file: Path, out_dir: Path) -> None:
    """Reload the checkpoint on CPU, replace fake-quantizers by real INT4 weights and export to OpenVINO."""
    model = AutoModelForCausalLM.from_pretrained(pretrained, torch_dtype=torch.float32, device_map="cpu")
    model = load_checkpoint(model, ckpt_file)
    model = nncf.strip(model, do_copy=False, strip_format=StripFormat.DQ)
    export_from_model(model, out_dir, device="cpu")
    AutoTokenizer.from_pretrained(pretrained).save_pretrained(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained", default="phi2_finetuned", help="Model to compress (HF folder or hub id)")
    parser.add_argument("--output_dir", type=Path, default=Path("qat_output"))
    parser.add_argument("--lora_rank", type=int, default=64)
    parser.add_argument("--group_size", type=int, default=64)
    parser.add_argument("--basic_init", action="store_true", help="Plain round-to-nearest init (no AWQ/scale estimation)")
    parser.add_argument("--num_train_samples", type=int, default=256)
    parser.add_argument("--train_seqlen", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--microbatch_size", type=int, default=2)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "qat_lora.py needs a CUDA GPU (use convert_to_openvino.py on CPU instead)."
    transformers.set_seed(42)
    device, dtype = "cuda", torch.bfloat16

    last_dir = args.output_dir / "last"
    shutil.rmtree(last_dir, ignore_errors=True)
    last_dir.mkdir(parents=True)
    ckpt_file = last_dir / "nncf_checkpoint.pth"

    model = AutoModelForCausalLM.from_pretrained(args.pretrained, torch_dtype=dtype, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.pretrained)

    train_samples = get_wikitext2(args.num_train_samples, args.train_seqlen, tokenizer, device)
    if args.basic_init:
        dataset = Dataset([{k: v.to(device) for k, v in model.dummy_inputs.items()}])
    else:
        calib = get_wikitext2(128, 128, tokenizer, device)
        dataset = Dataset(map(get_model_input, calib))

    teacher_hiddens = calc_hiddens(model, train_samples)

    # INT4 fake-quantizers with absorbable LoRA adapters, initialised with post-training compression.
    model = compress_weights(
        model,
        dataset=dataset,
        mode=CompressWeightsMode.INT4_ASYM,
        group_size=args.group_size,
        awq=not args.basic_init,
        scale_estimation=not args.basic_init,
        compression_format=CompressionFormat.FQ_LORA,
        advanced_parameters=AdvancedCompressionParameters(
            awq_params=AdvancedAWQParameters(prefer_data_aware_scaling=not args.basic_init),
            lora_adapter_rank=args.lora_rank,
        ),
    )
    save_checkpoint(model, ckpt_file, model_state=not args.basic_init)

    optimizer = torch.optim.AdamW(
        set_trainable(model, lora_lr=args.lr, fq_lr=args.lr / 10), weight_decay=args.lr
    )

    accum = args.batch_size // args.microbatch_size
    n = len(train_samples) - len(train_samples) % args.microbatch_size
    for epoch in range(args.epochs):
        order = torch.randperm(len(train_samples))[:n].chunk(n // args.microbatch_size)
        running, count = 0.0, 0
        for step, idx in enumerate(order, start=1):
            idx = idx.tolist()
            inputs = get_model_input(torch.cat([train_samples[i] for i in idx], dim=0))
            with torch.no_grad():
                teacher_logits = model.lm_head(torch.cat([teacher_hiddens[i] for i in idx], dim=0))
            student_logits = model(**inputs).logits
            loss = kl_div(student_logits, teacher_logits.to(student_logits.dtype))
            if not torch.isfinite(loss):
                raise ValueError(f"Loss is {loss.item()}")
            (loss / accum).backward()
            running, count = running + loss.item(), count + 1
            if step % accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        print(f"Epoch {epoch + 1}/{args.epochs}  distillation loss: {running / count:.5f}")
        save_checkpoint(model, ckpt_file, model_state=not args.basic_init)

    del model
    export_to_openvino(args.pretrained, ckpt_file, last_dir)
    print(f"Done. INT4 OpenVINO model saved to {last_dir}")


if __name__ == "__main__":
    main()
