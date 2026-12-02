# Training a LoRA on Ideogram 4.6 dev

A recommended starting recipe for customizing Ideogram 4.6 dev with a LoRA, using the
[diffusers](https://github.com/huggingface/diffusers) DreamBooth LoRA trainer
(`examples/dreambooth/train_dreambooth_lora_ideogram4_6.py`). It covers both **image-to-image**
LoRAs, which learn to turn an input image into a target image following an instruction, and
**text-to-image** LoRAs.

The settings here are a recommended starting point, not the only ones that work. You are welcome
to try others: a different rank, learning rate, step count or batch size may suit your data better.

| File | What it does |
| :--- | :--- |
| [`train_lora.sh`](train_lora.sh) | Launches training with the recommended settings |
| [`infer_lora.py`](infer_lora.py) | Generates with the trained LoRA |

## Setup

Install diffusers from source and the trainer's requirements, as in diffusers'
[`README_ideogram4_6.md`](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/README_ideogram4_6.md):

```bash
git clone https://github.com/huggingface/diffusers
cd diffusers && pip install -e .
cd examples/dreambooth && pip install -r requirements_ideogram4_6.txt
accelerate config default
```

## 1. Prepare your data

The trainer reads a [Hugging Face imagefolder](https://huggingface.co/docs/datasets/image_dataset#imagefolder):
a directory of images plus a `metadata.jsonl` with one row per training image. Use data you have the
rights to train on.

- **Text-to-image:** each row has `file_name` and `text` (the caption).
- **Image-to-image:** each row also names its input image, in a column such as `reference_path`.
  Don't end that column's name in `file_name`, or the loader treats it as a second target.

```json
{"file_name": "00000.png", "text": "<instruction for this pair>", "reference_path": "00000_input.png"}
```

**Captions.** Image-to-image pairs can share one plain-language instruction that says what to change.
For text-to-image, captions in Ideogram's JSON schema train best (see
[prompting.md](../../docs/prompting.md)).

## 2. Train

```bash
cd diffusers/examples/dreambooth
DATA_DIR=/path/to/my_pairs OUTPUT_DIR=my-lora bash /path/to/train_lora.sh
```

For text-to-image, add `REFERENCE_COLUMN=` (empty) to train without input images. Set `RESOLUTION`
near your images' size (a multiple of 16; default 1024). For image-to-image, set
`MAX_SEQUENCE_LENGTH` to fit the caption plus the input image, which takes (width / 32) x
(height / 32) tokens (default 2048).

The recommended settings:

| Setting | Value | Why |
| :--- | :--- | :--- |
| LoRA rank / alpha | 256 / 256 | Suits large changes such as a whole-image restyle; lower ranks suit narrower concepts |
| Learning rate | 1e-5, constant, no warmup | |
| Optimizer | AdamW, beta2 0.95, epsilon 1e-15, no weight decay | |
| Batch | 48 images per step (8 GPUs x 6) | Keep the total if you change the GPU count |
| Steps | 2500 | Compare checkpoints to pick the right length for your data |
| Timestep sampling | logit-normal, mean 1.0, std 1.0 | `--logit_mean` / `--logit_std` |
| Caption dropout | 0.1 | Drops the caption and the input image together, so guidance works at inference |
| EMA | decay 0.999, saved in `ema/` | Averages over ~1000 steps, so it lags early in training |
| Precision | bf16 base, float32 LoRA weights (`--fp32_trainable_params`) | Small bf16 updates round away |
| Required | `--disable_training_autocast` | Autocast corrupts this model's forward pass |

**Checkpoints** are saved every 500 steps to `checkpoint-N/`, each with its EMA in `ema/`, so you
can compare steps and keep the best one.

**Smaller runs.** To cut memory, see the trainer README's *Memory optimizations* section: lower the
rank, use gradient accumulation, `--offload`, or an fp8 or nf4 base.

## 3. Generate

```bash
# image-to-image: the output is the size of the input image
python infer_lora.py --lora my-lora/ema --prompt "<your instruction>" --input in.png --output out.png
# text-to-image
python infer_lora.py --lora my-lora/ema --prompt "<your caption>" --width 1024 --height 1024 --output out.png
```

- **Which weights to load:** `my-lora/` is the raw LoRA, `my-lora/ema/` the EMA, and
  `my-lora/checkpoint-N/` an earlier step. Early in training the raw weights are usually ahead of the
  EMA; later they converge.
- **Guidance:** Ideogram 4.6 dev normally samples without guidance in 12 steps. A LoRA trained with
  caption dropout can also use classifier-free guidance; `infer_lora.py` defaults to
  `guidance_scale=3` and 48 steps. Try both and keep what looks best for your task.
- **Snapback:** `infer_lora.py` turns it off. It copies back input pixels an edit left unchanged,
  which can partly revert a whole-image restyle. For small, local edits you may want it on.
