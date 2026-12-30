# AI-Powered Classroom Assistant

An educational question-answering assistant built on Microsoft's **Phi-2** small language model, fine-tuned with **LoRA**, compressed with **NNCF** (INT8 and INT4) and run on Intel CPUs with the **OpenVINO™** toolkit. A Streamlit app provides the chat UI.

![Workflow](AI%20assistant.gif)

## Highlights

- Built an AI-powered educational assistant on Microsoft's **Phi-2** small language model, optimized for low-latency inference on Intel CPUs with **OpenVINO**.
- Fine-tuned Phi-2 on 1,030 school science questions with **LoRA**. Accuracy on 500 unseen questions went from **84.4% to 90.2%** (see [Results](#lora-results)).
- Applied **NNCF INT8** weight compression to reduce memory use and speed up inference.
- Applied **NNCF INT4** weight compression for a smaller, faster OpenVINO model.
- Added an optional **quantization-aware training (QAT)** script that uses NNCF with absorbable LoRA adapters and knowledge distillation (needs a GPU).
- Built a **Streamlit** chat UI with streamed answers.
- Gives **short answers** to fact questions and detailed ones to "explain" questions.
- **Routes each question**: Python answers sums and fixed facts, and the model answers the rest with a sample answer for that question type (few-shot prompting).
- Added a **child-safety check** that blocks harmful questions before they reach the model and checks the answer while it is written.

## Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `tuning.py` | LoRA fine-tuning of Phi-2 on the five answer modes in `tuning_data_modes.json`. The adapter is merged into the base model → `phi2_finetuned_modes/` |
| 2 | `convert_to_openvino.py` | Exports to OpenVINO IR, then NNCF **INT8** weight compression and NNCF **INT4** weight compression → `phi2_openvino/` (used by the app) |
| 3 (optional) | `qat_lora.py` | NNCF **quantization-aware training** (INT4 + absorbable LoRA, knowledge distillation). Needs a CUDA GPU |
| 4 | `inference_engine.py` | Loads the OpenVINO model and streams answers |
| 4a | `current_facts.py` | Answers who holds a post now (President, Prime Minister), because the offline model gets these wrong. Update it by hand |
| 4b | `basic_facts.py`, `number_words.py` | Fixed answers for basics (alphabet, days, times tables) and numbers in words |
| 4c | `maths_solver.py` | Solves basic sums, percentages, LCM/HCF, areas and equations with Python |
| 4d | `formula_notes.py` | Checked notes for 13 common topics. The model adds a simple explanation |
| 4e | `subject_prompts.py` | Picks the sample answer that fits the question: direct, list, comparison, word problem, maths, chemistry, physics or general |
| 5 | `safety.py` | Blocks questions and answers about violence, weapons, drugs, crime and sexual content. Shows helplines for self-harm or abuse |
| 6 | `app.py` | Streamlit UI that calls `safety.py` and `inference_engine.py` |

Steps 1 and 2 are the default path. Step 3 is an alternative to the post-training INT4 compression in step 2.

## LoRA results

Trained with `lora_finetuning_colab.ipynb` on a Tesla T4 GPU in 24 minutes. All scores are in `lora_results.json`.

| 500 test questions, not used in training | Before | After LoRA |
|---|---|---|
| Multiple-choice accuracy (guessing gives 25%) | 84.4% | **90.2%** |
| Test loss (lower is better) | 1.869 | **0.828** |

| Epoch | Training loss | Validation loss |
|---|---|---|
| 0 | - | 1.789 |
| **1 (kept)** | 0.947 | **0.811** |
| 2 | 0.726 | 0.821 |
| 3 | 0.534 | 0.900 |

- **Data:** 1,000 [SciQ](https://huggingface.co/datasets/allenai/sciq) questions (CC BY-NC 3.0) and the 30 pairs in `tuning_data.json`, with 100 more questions for validation.
- **Settings:** rank 16, alpha 32, dropout 0.05, learning rate 1e-4, 23.6 million trainable parameters.
- Validation loss rises after epoch 1, so the model starts to overfit and the epoch 1 adapter is kept.
- Each accuracy has a margin of about 3 points. Part of the gain comes from learning the answer style of the data, and the model still makes factual mistakes.
- These scores are for the full-precision model, before INT8 or INT4 compression.

## Setup

Python 3.11 or newer is required.

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (Linux/macOS: source venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run

```bash
python tuning.py                 # 1. fine-tune with LoRA  (downloads microsoft/phi-2, ~5 GB)
python convert_to_openvino.py --src phi2_finetuned_modes    # 2. convert + INT8 / INT4 compression
streamlit run app.py             # 4-6. launch the assistant
```

Useful options:

- `python tuning.py --epochs 5 --rank 32` – training length and LoRA rank
- `python convert_to_openvino.py --int4_group_size 64` – INT4 group size
- `PHI2_MODEL_DIR` environment variable – use a model folder other than `phi2_openvino/`

Fine-tuning Phi-2 on CPU needs roughly 8–12 GB of free RAM; a GPU makes it much faster.

## Files

- `tuning_data.json` – the first dataset, 30 question-answer pairs
- `tuning_data_modes.json` – 842 rows in five answer modes: NOTES, SIMPLE, STEPS, EXAM and QUIZ
- `prompts.py` – the modes and the prompt used by training
- `mode_data.py` – splits the data by question into training, validation and test rows
- `compare_modes.py` – prints answers to held-out questions in each mode
- `train_modes_kaggle.ipynb` – runs the training on a free Kaggle GPU
- `AI assistant.gif` – workflow demo

## Notes

- Run all tests with `python -m unittest`. They do not need the model.
- Phi-2 is a small model, so explanations and harder word problems can still contain mistakes. It answers only in English.
- The LoRA results above come from the first training, in `lora_finetuning_colab.ipynb`. The five-mode model from `tuning.py` is trained but not used by the app. The app runs the original Phi-2 (INT4) with the prompts above, because the tuned models gave answers that were too short, or had no tables.
- The safety check uses English word rules (run the tests with `python -m unittest test_safety`). It can miss unusual wording, so children should still use the app with an adult.
- Model weights are not stored in the repo (see `.gitignore`); they are generated by the scripts above.
