# Split and Bridge (SnB)

Official implementation of **“Split and Bridge: Multimodal Generation via Diffusion Bridging”** (NeurIPS 2026).

![poster](assets/poster.jpg)


## Setup

Install [uv](https://docs.astral.sh/uv/), then create the project environment and install the dependencies declared in `pyproject.toml`:

```bash
uv sync
```

Run scripts inside the synced environment with `uv run`:

```bash
uv run python split_and_bridge/CelebmaskA-HQ-generate.py --help
```

## Checkpoints

Create a `checkpoints/` directory at the repository root and download the weights from the [following url](https://drive.google.com/drive/folders/13GIeWIPyuVYZPgTktdmBWKFJoYIRC8vf?usp=sharing).

## Generation

### CelebAmask-HQ

The tracked script supports both unconditional and conditional generation.

Unconditional face and mask generation:

```bash
python split_and_bridge/CelebmaskA-HQ-generate.py \
  --generation_type unconditional \
  --bridge_path face_mask \
  --output_dir results/CelebmaskA-HQ
```

Conditional mask generation from a face:

```bash
python split_and_bridge/CelebmaskA-HQ-generate.py \
  --generation_type conditional \
  --bridge_path face_mask \
  --output_dir results/CelebmaskA-HQ
```

For conditional face generation from a mask, set `--bridge_path mask_face`. To use different checkpoints, pass `--pretrained_face_model`, `--pretrained_mask_model`, and `--bridge_checkpoint`. Set `--bridge_type none` to run without the learned bridge.

### PolyMNIST

Unconditional generation:
```bash
python split_and_bridge/PolyMNIST_eval_uncond.py
```

conditional generation:
```bash
python split_and_bridge/PolyMNIST_eval_cond.py
```

## Applications
### 1. Image Editing

```bash
python application/image_editing.py --model_id sd15 --output_dir results/image_editing
```

Supported model IDs: `sd15`, `sd21`, `sdxl`, and `flux`. You can pass a list of selected models.

### 2. Interleaved Co-generation

```bash
python application/interleaved_coGen.py \
  --model_id flux \
  --split_point 0.15 \
  --output_dir results/interleaved_cogen
```

The script reads PIE-Bench++ from Hugging Face. Use `--split_point -1` for independent-generation. Evaluation is through ```application/eval_pie_bench.py```

### 3. LoRA style coupling

This example loads `multimodalart/flux-tarot-v1` and `SouthbayJay/t-shirt-vector-style-flux`, then switches to the second adapter:

```bash
python application/style_couple.py \
  --lora_paths multimodalart/flux-tarot-v1 SouthbayJay/t-shirt-vector-style-flux \
  --all_adapters tarot t_shirt \
  --split_points 0.5 \
  --target_adapters t_shirt \
  --output_dir results/style_coupling
```

### 4. Medical image co-generation

Run the MRI workflow in order. The first script downloads the ROCO-Radiology test split, filters images into categories, and writes `data/roco_filtered/metadata.json`. The caption script reads that file and writes `metadata_processed.json`.

**1. Filter ROCO to candidate image categories:**

```bash
python application/MRI_select_roco.py
```

**2. Create modality-swapped captions:**

```bash
python application/MRI_create_captions.py
```

**3. Generate paired images for the caption variants:**

```bash
python application/MRI_coGen.py \
  --registry data/roco_filtered/metadata_processed.json \
  --output_dir results/medical_snb
```

**4. Evaluate the generated results:**

```bash
python application/eval_MRI.py \
  --results_dir results/medical_snb \
  --real_dir data/roco_filtered
```

The filter and caption scripts use fixed paths under `data/roco_filtered/`. Evaluation uses the downloaded real images as its reference set.

## Citation
```
@article{arrabi2026split,
  title={Split and Bridge: Multimodal Generation via Diffusion Bridging},
  author={Arrabi, Ahmad and Zhang, Xiaohan and Li, Xingyu and Wshah, Safwan},
  journal={arXiv preprint arXiv:2611.10441},
  year={2026}
}
```