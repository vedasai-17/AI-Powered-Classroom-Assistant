"""Step 2: Convert the fine-tuned model to OpenVINO and compress it with NNCF.

    phi2_finetuned  ->  phi2_openvino_fp  (OpenVINO IR, no weight compression)
                    ->  phi2_openvino_int8 (NNCF INT8 weight compression)
                    ->  phi2_openvino      (NNCF INT4 weight compression, used by the app)

Both compression stages are post-training weight compression (no training needed).
For quantization-aware training, see qat_lora.py (needs a CUDA GPU).

Usage:
    python training/convert_to_openvino.py
    python training/convert_to_openvino.py --src phi2_finetuned --int4_group_size 128
"""
import argparse
import shutil
from pathlib import Path

import nncf
import openvino as ov
from nncf import CompressWeightsMode
from optimum.intel.openvino import OVModelForCausalLM
from transformers import AutoTokenizer


def compress(src_dir: Path, dst_dir: Path, **compress_kwargs):
    """Compress the weights of the OpenVINO model in src_dir and write a complete model folder to dst_dir."""
    model = ov.Core().read_model(src_dir / "openvino_model.xml")
    model = nncf.compress_weights(model, **compress_kwargs)
    # Copy config + tokenizer files, then replace the model files with the compressed ones.
    shutil.copytree(
        src_dir, dst_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("openvino_model.xml", "openvino_model.bin")
    )
    ov.save_model(model, dst_dir / "openvino_model.xml")


def size_mb(folder: Path) -> float:
    return sum(p.stat().st_size for p in folder.glob("openvino_model.*")) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="phi2_finetuned", help="Fine-tuned Hugging Face model folder")
    parser.add_argument("--fp_dir", default="phi2_openvino_fp")
    parser.add_argument("--int8_dir", default="phi2_openvino_int8")
    parser.add_argument("--int4_dir", default="phi2_openvino", help="Final model used by inference_engine.py")
    parser.add_argument("--int4_group_size", type=int, default=128)
    parser.add_argument("--int4_ratio", type=float, default=0.8, help="Share of layers in INT4 (rest stay INT8)")
    args = parser.parse_args()
    fp_dir, int8_dir, int4_dir = Path(args.fp_dir), Path(args.int8_dir), Path(args.int4_dir)

    print("1/3 Exporting to OpenVINO IR ...")
    ov_model = OVModelForCausalLM.from_pretrained(args.src, export=True, compile=False, load_in_8bit=False)
    ov_model.save_pretrained(fp_dir)
    AutoTokenizer.from_pretrained(args.src).save_pretrained(fp_dir)
    del ov_model

    print("2/3 INT8 weight compression with NNCF ...")
    compress(fp_dir, int8_dir, mode=CompressWeightsMode.INT8_ASYM)

    print("3/3 INT4 weight compression with NNCF ...")
    compress(
        fp_dir,
        int4_dir,
        mode=CompressWeightsMode.INT4_ASYM,
        group_size=args.int4_group_size,
        ratio=args.int4_ratio,
    )

    print("\nModel sizes (openvino_model.xml + .bin):")
    for name, folder in [("full precision", fp_dir), ("INT8", int8_dir), ("INT4", int4_dir)]:
        print(f"  {name:15s} {size_mb(folder):9.1f} MB   ({folder})")
    print(f"\nDone. Run the app with:  streamlit run app.py   (model folder: {int4_dir})")


if __name__ == "__main__":
    main()
