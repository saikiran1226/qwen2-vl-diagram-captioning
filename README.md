# Qwen2-VL Diagram Captioning

Experiments with fine-tuning the **Qwen2-VL-2B-Instruct** vision-language model to describe technical diagrams from an operating-systems textbook. The repo also includes an **OpenCV pipeline that extracts figures from PDF pages** to build the image dataset.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)

---

## Project Overview

General-purpose vision-language models often give vague or off-topic descriptions of textbook diagrams, such as process state machines, memory layouts and scheduling charts. This project explores whether a small open model (**Qwen2-VL, 2B parameters**) can be adapted to produce **domain-specific, study-ready explanations** of operating-systems figures.

The workflow:

1. **Figure extraction**: convert textbook PDF pages to images and automatically crop out the diagrams (`main.py`).
2. **Dataset building**: pair each diagram with a *preferred* description (accurate and on-topic) and a *non-preferred* one (generic or off-topic).
3. **Preference fine-tuning**: train the model with a DPO-style loss so it favours the preferred descriptions (`dpo_finetuning.ipynb`).
4. **Inference**: compare the baseline model (`model.py`) with the fine-tuned checkpoint.

## Key Features

- 📄 **PDF → figure extraction**: page rendering with `pdf2image`, binary thresholding, contour detection, and merging of overlapping boxes so whole figures stay together
- 🧠 **Vision-language baseline**: ready-to-run Qwen2-VL-2B-Instruct inference with chat templates
- ⚖️ **Preference-based fine-tuning**: DPO-style loss on preferred vs. non-preferred descriptions, with mixed precision (AMP) and gradient accumulation to fit on a single GPU
- 🗂️ **Dataset tooling**: generates JSON annotation files from folders of images

## Tech Stack

| Area | Tools |
|---|---|
| Model | Qwen2-VL-2B-Instruct (Hugging Face Transformers) |
| Training | PyTorch, AMP / GradScaler, gradient accumulation |
| Image processing | OpenCV, Pillow, pdf2image (Poppler) |
| Experimentation | Jupyter Notebook |

## Project Structure

```
.
├── main.py                            # PDF -> page images -> cropped figures (OpenCV)
├── model.py                           # Baseline Qwen2-VL-2B-Instruct inference
├── dpo_finetuning.ipynb               # Dataset class, DPO-style loss, training loop, evaluation
├── dataset_prep_and_inference.ipynb   # Builds JSON annotations from images; test inference
├── finetuning.py                      # Early supervised fine-tuning draft (kept for reference)
├── model_config/                      # Config + tokenizer files of the fine-tuned checkpoint
├── requirements.txt
└── .gitignore
```

> **Not included in the repo:** the model weights (about 5.8 GB of `.safetensors`), the image datasets, and the source textbook PDF. They are too large for GitHub and/or copyrighted.

## Local Setup & Run

**Prerequisites:** Python 3.10+, an NVIDIA GPU with ≥16 GB VRAM for fine-tuning (inference runs on less), and [Poppler](https://poppler.freedesktop.org/) for `pdf2image`.

```bash
# 1. Clone
git clone https://github.com/<your-username>/qwen2-vl-diagram-captioning.git
cd qwen2-vl-diagram-captioning

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies (install the CUDA build of PyTorch first if you have a GPU)
pip install -r requirements.txt
```

**Extract figures from a PDF**
```bash
python main.py path/to/book.pdf output-images
```

**Run baseline inference**
```bash
python model.py        # downloads Qwen/Qwen2-VL-2B-Instruct from Hugging Face on first run
```

**Fine-tune**
Open `dpo_finetuning.ipynb` in Jupyter. Provide a `dataset_entries.json` file with this format:
```json
[{"image_path": "...", "preferred_description": "...", "non_preferred_description": "..."}]
```

## Screenshots / Demo

| Extracted figures | Baseline vs. fine-tuned output |
|---|---|
| _screenshot coming soon_ | _screenshot coming soon_ |

<!-- Add images to a docs/ folder and reference them, e.g. ![Figures](docs/figures.png) -->

## Limitations & Future Work

This is a research prototype, and the training approach is still evolving:

- The current DPO-style loss compares pooled hidden states rather than sequence log-probabilities against a frozen reference model. A next step is to move to [TRL's `DPOTrainer`](https://huggingface.co/docs/trl/dpo_trainer), which supports vision-language models.
- Add LoRA / QLoRA to cut GPU memory needs.
- Build a proper evaluation set and score outputs with captioning metrics (BLEU, CIDEr) or an LLM judge.
- Publish the fine-tuned weights on the Hugging Face Hub.

## Author

Built as a university project.
