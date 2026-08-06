# KaGS: Weakly-Supervised Local Color Editing for 3D Gaussian Splatting

<p align="center">
  <a href="https://wudichen.github.io/kags-project-page/">
    <img src="https://img.shields.io/badge/Project-Page-blue?style=for-the-badge">
  </a>
  <a href="https://arxiv.org/abs/XXXX.XXXXX">
    <img src="https://img.shields.io/badge/arXiv-Paper-b31b1b?style=for-the-badge">
  </a>
</p>

KaGS is a weakly-supervised framework for localized appearance editing of 3D scenes represented by 3D Gaussian Splatting. It supports original scene reconstruction, global scene stylization, semantic local recoloring, and reference-guided local color transfer.

## Method Overview

<p align="center">
  <img src="assets/pipeline.png" alt="KaGS pipeline" width="100%">
</p>

> Place the method figure at `assets/pipeline.png`, or modify the image path above according to your repository structure.

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/KaGS.git --recursive
cd KaGS
```

Replace `USERNAME/KaGS` with the URL of this repository.

### 2. Create the Conda environment

The required packages are provided in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate kags
```

If the environment name defined in `environment.yml` is not `kags`, activate the corresponding environment name instead.

### 3. Create the required directories

```bash
mkdir -p data/blender
mkdir -p data/mip
mkdir -p data/llff
mkdir -p data/styles
mkdir -p data/references
mkdir -p model
mkdir -p scaling_painting_style_transfer/model
```

---

## Data Preparation

Download the datasets, style images, reference images, and pretrained models from the following links.

### Scene Datasets

| Dataset                  | Download                                                                                                                              |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------- |
| NeRF Synthetic / Blender | [Google Drive](https://drive.google.com/drive/folders/128yBriW1IG_3NJ5Rp7APSTZsJqdJdfc1)                                              |
| Mip-NeRF 360             | [Project Page](https://jonbarron.info/mipnerf360/) · [Direct Download](https://storage.googleapis.com/gresearch/refraw360/360_v2.zip) |
| Processed LLFF           | [Baidu Disk](PASTE_YOUR_LLFF_BAIDU_LINK_HERE), code: `XXXX`                                                                           |

Place the downloaded datasets under `data/`.

For example, the kitchen scene from Mip-NeRF 360 should be organized as:

```text
data/
├── blender/
├── mip/
│   └── kitchen/
│       ├── images/
│       ├── images_2/
│       ├── images_4/
│       ├── images_8/
│       └── sparse/
└── llff/
```

The commands below assume that the kitchen scene is located at:

```text
./data/mip/kitchen
```

### Style Images

Download the style images from:

* [Baidu Disk](https://pan.baidu.com/s/1ULNmkeURmCylJeSJDtP0ZA?pwd=ku49)
* Extraction code: `ku49`

Place the extracted style images under:

```text
data/styles/
```

For example:

```text
data/styles/112.jpg
```

### Reference Images

Reference images from Ref-NPR can be downloaded from:

* [Ref-NPR Reference Images](https://drive.google.com/drive/folders/1b6L250lrBrSxfKYPmDBHuY_EP9n7WKnA)

Place the reference images under:

```text
data/references/
```

A recommended structure is:

```text
data/references/
└── kitchen/
    ├── edited_0022.png
    └── source_0022.png
```

The reference-image filename must contain the corresponding training-view index. For example, `edited_0022.png` is associated with training view `22`.

### Pretrained Models

Download the pretrained models from:

* [Baidu Disk](https://pan.baidu.com/s/1fSG3aoHMWsSjjM0ihY_rrQ?pwd=rqrx)
* Extraction code: `rqrx`

Place `vgg_conv.pth` under:

```text
scaling_painting_style_transfer/model/vgg_conv.pth
```

Place all other pretrained models under:

```text
model/
```

The expected structure is similar to:

```text
KaGS/
├── data/
├── model/
│   ├── sam_vit_h.pth
│   └── ...
├── scaling_painting_style_transfer/
│   └── model/
│       └── vgg_conv.pth
├── output/
├── pipeline_output/
└── environment.yml
```

---

## Scene Reconstruction and Stylization

### 1. Reconstruct the Original Scene

The following command reconstructs the original kitchen scene using 3D Gaussian Splatting:

```bash
python train.py \
    --source_path ./data/mip/kitchen \
    --model_path ./output/model_kitchen \
    --iterations 30000 \
    --checkpoint_iterations 30000 \
    --resolution 4
```

The reconstructed model will be saved to:

```text
output/model_kitchen
```

### 2. Reconstruct the Stylized Scene

After reconstructing the original scene, run:

```bash
python stylize.py \
    --source_path ./data/mip/kitchen \
    --model_path ./output/model_kitchen_stylized \
    --start_checkpoint ./output/model_kitchen/chkpnt30000.pth \
    --style_img ./data/styles/112.jpg \
    --iterations 50000 \
    --resolution 4
```

The stylized model will be saved to:

```text
output/model_kitchen_stylized
```

### 3. Render the Stylized Scene

```bash
python render.py \
    --model_path ./output/model_kitchen_stylized \
    --source_path ./data/mip/kitchen
```

The short form of the model-path argument can also be used:

```bash
python render.py \
    -m ./output/model_kitchen_stylized \
    --source_path ./data/mip/kitchen
```

---

# KaGS Editing Pipeline

The KaGS pipeline is divided into seven stages.

In the following examples, KaGS is applied to the stylized kitchen model:

```text
Scene data:       ./data/mip/kitchen
Original model:   ./output/model_kitchen
Editing model:    ./output/model_kitchen_stylized
Pipeline outputs: ./pipeline_output/kitchen
```

Run the stages sequentially when performing custom local recoloring.

---

## Stage 1: Render Multi-View Reference Images

Stage 1 selects distributed camera views and renders images for manual annotation.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 1 \
    --resolution 4 \
    --interval 4
```

The rendered images are saved under:

```text
pipeline_output/kitchen/stage1_refs/
```

The number of reference views can be controlled with:

```bash
--stage1_num_views 3
```

For example:

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 1 \
    --stage1_num_views 3 \
    --resolution 4 \
    --interval 4
```

---

## Stage 2: Interactive SAM Segmentation

Stage 2 uses SAM to annotate the local regions that will be edited.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 2 \
    --resolution 4 \
    --interval 4
```

Interactive controls:

| Key or mouse action | Function                        |
| ------------------- | ------------------------------- |
| Left click          | Add a foreground point          |
| Right click         | Add a background point          |
| `w`                 | Predict or refine the mask      |
| `a` / `d`           | Switch between candidate masks  |
| `e`                 | Apply edge refinement           |
| `s`                 | Save the current semantic class |
| `q`                 | Undo the last point             |
| `Space`             | Clear the current annotation    |
| `n` or `Esc`        | Finish the current image        |

The generated masks and previews are saved under:

```text
pipeline_output/kitchen/stage2_mask/
pipeline_output/kitchen/stage2_mask_part/
pipeline_output/kitchen/stage2_mask_preview/
```

Inspect the mask previews before proceeding to Stage 3.

---

## Stage 3: Train the Semantic Field

Stage 3 uses the annotated views to train the KaGS semantic field and propagates the semantic labels to all training and novel views.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 3 \
    --resolution 4 \
    --interval 4
```

The main outputs include:

```text
pipeline_output/kitchen/stage3_semantic/
pipeline_output/kitchen/stage3_semantic_id/
pipeline_output/kitchen/stage3_video_semantic/
pipeline_output/kitchen/semantic_classes/
```

The default number of semantic training epochs is `100`. It can be changed with:

```bash
--semantic_epochs 100
```

---

## Stage 4: Extract Local Features, Palettes, and Weights

Stage 4 extracts local image features and constructs an aligned color palette and weight maps for each foreground semantic class.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 4 \
    --resolution 4 \
    --interval 4
```

Here, `--interval 4` specifies that each semantic class is represented using four palette colors.

The class-specific results are saved under:

```text
pipeline_output/kitchen/semantic_classes/class_01/stage4_features/
pipeline_output/kitchen/semantic_classes/class_01/stage4_palette/
pipeline_output/kitchen/semantic_classes/class_01/stage4_weight/
```

For multiple foreground classes, Stage 4 automatically processes every foreground class unless `--class_ids` is specified.

For example, process only classes 1 and 2:

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 4 \
    --class_ids 1,2 \
    --resolution 4 \
    --interval 4
```

---

## Stage 5: Train the Palette Field

Stage 5 trains a view-consistent, class-specific palette field using the palettes and weight maps generated in Stage 4.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --stage 5 \
    --resolution 4 \
    --interval 4
```

The default number of palette training epochs is `400`. It can be changed with:

```bash
--palette_epochs 400
```

The trained palette checkpoint and validation results are stored under:

```text
pipeline_output/kitchen/semantic_classes/class_01/
├── karf_palette.pth
├── stage5_colors/
├── stage5_train_render/
├── stage5_train_weight/
├── stage5_video_render/
└── stage5_video_weight/
```

Stage 5 also creates an editable palette file:

```text
pipeline_output/kitchen/semantic_classes/class_01/stage6_recolor_palette.json
```

Before running Stage 6, modify the RGB values in this JSON file to define the desired colors.

The values should be normalized RGB values in the range `[0, 1]`. For example:

```json
{
  "0": [
    [0.85, 0.15, 0.12],
    [0.95, 0.55, 0.10],
    [0.20, 0.45, 0.90],
    [0.90, 0.85, 0.75]
  ]
}
```

For multiple semantic classes, edit the corresponding palette file in each class directory.

---

## Stage 6: Local Recoloring and Rendering

Stage 6 loads the modified palette and renders the locally recolored training and novel views.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --orig_model_path ./output/model_kitchen \
    --stage 6 \
    --resolution 4 \
    --interval 4
```

The `--orig_model_path` argument is optional. When provided, KaGS additionally produces results that combine:

* the original, unstylized background; and
* the locally edited foreground.

The results are saved under:

```text
pipeline_output/kitchen/stage6_multiclass/
```

Typical output folders include:

```text
stage6_multiclass/
├── train_StyleBG_StyleFG/
├── video_StyleBG_StyleFG/
├── train_OrigBG_StyleFG/
└── video_OrigBG_StyleFG/
```

### Optional Soft-Boundary Rendering

To use mask dilation, Gaussian smoothing, and alpha blending around object boundaries, run:

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --orig_model_path ./output/model_kitchen \
    --stage 6_blur \
    --resolution 4 \
    --interval 4
```

The smoothed results are saved under:

```text
pipeline_output/kitchen/stage6_multiclass_blur/
```

---

## Stage 7: Reference-Guided Local Color Transfer

Stage 7 transfers the color transformation from an edited reference image to one selected semantic class.

Stages 1–5 must be completed before running Stage 7.

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --orig_model_path ./output/model_kitchen \
    --stage 7 \
    --resolution 4 \
    --interval 4 \
    --reference_class_id 1 \
    --ref_image ./data/references/kitchen/edited_0022.png
```

The reference-image filename must contain the corresponding training-view index. For example:

```text
edited_0022.png → training view 22
```

Stage 7 uses interactive SAM segmentation to select the reference-image region whose color transformation should be transferred.

When the original image paired with the edited reference is available, it can be explicitly provided with:

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --orig_model_path ./output/model_kitchen \
    --stage 7 \
    --resolution 4 \
    --interval 4 \
    --reference_class_id 1 \
    --ref_image ./data/references/kitchen/edited_0022.png \
    --source_ref_image ./data/references/kitchen/source_0022.png
```

If `--source_ref_image` is omitted, the pipeline attempts to use the original training image associated with that camera view.

Stage 7 performs robust color-mapping estimation and Oklab-based palette optimization. After optimization, it automatically invokes Stage 6 to render the scene using the transferred palette.

---

## Run the Complete Stage 1–6 Pipeline

The following command sequentially executes Stage 1 through Stage 6:

```bash
python kags_pipeline.py \
    -s ./data/mip/kitchen \
    -m ./output/model_kitchen_stylized \
    --orig_model_path ./output/model_kitchen \
    --stage all \
    --resolution 4 \
    --interval 4
```

The `all` option includes:

```text
Stage 1 → Stage 2 → Stage 3 → Stage 4 → Stage 5 → Stage 6
```

Stage 7 is not included because it requires an external edited reference image.

Stage 2 is interactive, so the complete pipeline still requires manual SAM annotation.

For customized local recoloring, running the stages individually is recommended because the palette file generated by Stage 5 should normally be edited before Stage 6.

---

## Output Structure

After completing the experiments, the main directory structure is:

```text
KaGS/
├── data/
│   ├── blender/
│   ├── mip/
│   │   └── kitchen/
│   ├── llff/
│   ├── styles/
│   └── references/
├── model/
├── output/
│   ├── model_kitchen/
│   └── model_kitchen_stylized/
├── pipeline_output/
│   └── kitchen/
│       ├── stage1_refs/
│       ├── stage2_mask/
│       ├── stage2_mask_preview/
│       ├── stage3_semantic/
│       ├── semantic_classes/
│       ├── stage6_multiclass/
│       └── stage7_reference/
├── scaling_painting_style_transfer/
│   └── model/
│       └── vgg_conv.pth
├── train.py
├── stylize.py
├── render.py
├── kags_pipeline.py
└── environment.yml
```

---

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
% BibTeX information will be added after publication.
```

---

## Acknowledgements

This repository is built upon the excellent work of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting).

We sincerely thank the authors of Segment Anything, LoCoPalettes, Ref-NPR, and the style-transfer implementation included in `scaling_painting_style_transfer` for releasing their valuable code, models, datasets, and resources.

We also thank the authors and maintainers of the Blender/NeRF Synthetic, LLFF, and Mip-NeRF 360 datasets for supporting research in neural rendering and 3D scene editing.
