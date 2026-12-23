# Old Photo Restoration & Colorization for Asian Portraits

**English** | [中文](README.zh-CN.md)

Restoring and colorizing old Chinese family photos: scratches, faded tones, blurry faces and missing color.
A course project that ended up as a **two-stage ComfyUI workflow** (Qwen-Image-Edit for structure, Z-Image for detail & color), built on top of a **fine-tuned DDColor** colorization baseline and two earlier attempts (DeOldify, CodeFormer).

![comparison](docs/images/comparison.png)

*Left: input B&W photo · Middle: DDColor fine-tuned for 20k iterations (color appears but drifts to blue) · Right: final Qwen-Edit + Z-Image workflow.*

---

## TL;DR

| | |
| --- | --- |
| Task | Old photo restoration + colorization, focused on **Asian faces** |
| Data | 900 paired images: 700 western old-photo pairs (restoration, train/val/test = 500/100/100) + 200 Chinese portrait pairs (colorization validation) |
| Models tried | DeOldify · CodeFormer (+ our own LoRA-style colorizer) · **DDColor fine-tune (20,000 iters)** · **Qwen-Image-Edit + Z-Image (ComfyUI)** |
| Final pipeline | ComfyUI, 32-node workflow: Qwen-Rapid-AIO-SFW-v22 (4 steps, euler_ancestral) → z_image_bf16 (3 steps, er_sde), Detail Daemon, Florence-2 auto-caption |
| Training result | pix L1 **0.0231**, perceptual **0.0118** at iter 20,000 (10 checkpoints saved every 2,000 iters) |

---

## Why this project

Old family photos are everywhere in China, but public restoration models are trained mostly on western faces.
Two problems show up immediately:

1. **Colorization** – black & white Chinese portraits often come out grey-ish or with a cold/blue cast.
2. **Structure** – scratches, creases and blurry outlines are *not* fixed by colorization models; CodeFormer-style face restoration over-smooths faces ("plastic look").

Our conclusion after comparing four approaches: **split the job** — let a diffusion edit model (Qwen-Image-Edit) repair structure and outlines, let a detail model (Z-Image) add texture and color, and keep a fine-tuned DDColor as the colorization baseline / training playground.

---

## Model comparison (qualitative)

| Approach | Strength | Weakness | Verdict |
| --- | --- | --- | --- |
| **DeOldify** | Vivid, saturated colors | Strong color shift, unreliable | ❌ rejected |
| **CodeFormer** (+ our LoRA-style colorizer) | Strong face reconstruction | Over-smoothed, plastic skin; our colorizer drifted to blue | ❌ rejected |
| **DDColor (fine-tuned)** | Natural colorization, clean architecture | Color cast at inference; cannot repair structure | ⚠️ used as colorization baseline |
| **Qwen-Edit + Z-Image (ComfyUI)** | Sharp structure, rich detail, natural color | Needs a big GPU, not a single model | ✅ final solution |

Trial output of the CodeFormer + self-trained colorizer (blue cast) is kept in `docs/images/trial_codeformer_lora.png`.

---

## Repository layout

```
.
├── ddcolor/                       DDColor fine-tuning (our code)
│   ├── train_restoration.py       entry: switches into basicsr/ and runs train_pipeline
│   ├── test_model.py              batch inference with ddcolor.pipeline (ColorizationPipeline)
│   ├── inference_my_model.py      raw DDColor forward pass → result.npy (ab channels)
│   ├── convert_to_image.py        LAB merge of predicted ab + input L → result.jpg
│   └── train_restoration.yml      final training config (convnext-l, 512, 100 queries, 20k iters)
├── comfyui/
│   └── qwen_zimage_old_photo_workflow.json   32-node workflow, importable in ComfyUI
├── trial/                         failed / exploratory experiments, kept for the record
│   ├── lora_finetune_rgb.py       lightweight RGB colorizer (LoRAModel) trained from scratch
│   ├── color_to_bw.py             augment: contrast jitter + yellowing, RGB → gray
│   ├── prepare_training_data.py   pair the 640×480 clear/black images
│   ├── test_bw1.py                inference for the above
│   └── lora_config.yaml           (draft hyper-parameters, not in sync with the scripts)
├── docs/
│   ├── images/                    before/after and trial figures
│   └── OldPhotoRestoration_Presentation.pptx   project presentation (15 slides)
└── README.md / README.zh-CN.md
```

> `trial/` is **reference only** — those scripts contain leftover hard-coded paths (`<LOCAL>/...`) and are not part of the final pipeline.

---

## 1. DDColor fine-tuning

Base: [piddnad/DDColor](https://github.com/piddnad/DDColor) (convnext-l encoder + MultiScaleColorDecoder, LAB *ab* prediction).
We trained on the 700 western old-photo pairs, then validated colorization on 200 Chinese portraits.

**Config** (`ddcolor/train_restoration.yml`)

| Item | Value |
| --- | --- |
| Encoder / decoder | convnext-l / MultiScaleColorDecoder, `num_queries 100`, `num_scales 3`, `dec_layers 9`, `last_norm Spectral` |
| Input size | 512 × 512 |
| Batch / GPU | 4 (train), 1 (val) |
| Optimizer | Adam, lr 1e-5, betas (0.9, 0.99) |
| Scheduler | CosineAnnealingRestartLR, period 50,000, eta_min 1e-7 |
| Iterations | 20,000 (125 iters/epoch × 160 epochs on 500 images) |
| Losses | pixel L1 ×1.0 + ColorLoss ×0.1 + Perceptual (VGG19) ×0.1 |
| Other | grad_clip 10, val every 1,000, checkpoint every 2,000, seed 42 |
| Pretrain | `ddcolor_paper.pth` |

**Convergence** (from the final training log)

| Iter | pix | percep |
| --- | --- | --- |
| 19,500 | 0.0316 | 0.0129 |
| 19,800 | 0.0331 | 0.0148 |
| **20,000** | **0.0231** | **0.0118** |

Ten checkpoints (`net_g_2000.pth … net_g_20000.pth`, ~870 MB each) were saved. They are **not** in this repo — see *Data & weights*.

### Run

```bash
# 1) clone DDColor and install it, put ddcolor_paper.pth into DDColor/pretrain/
# 2) copy ddcolor/train_restoration.yml into DDColor/options/train/ and replace <PROJECT_ROOT>
# 3) copy ddcolor/train_restoration.py into DDColor/ and run it from there
python train_restoration.py
```

`test_model.py` runs `ColorizationPipeline` over a folder of images (`input_dir → output_dir`); `inference_my_model.py` + `convert_to_image.py` are the minimal forward pass we used while debugging the output colour space.

---

## 2. ComfyUI workflow (final)

**Node graph** (`comfyui/qwen_zimage_old_photo_workflow.json`, 32 nodes)

```
LoadImage
  └─ LayerUtility: ImageScaleByAspectRatio V2   (longest side 1024, letterbox, lanczos)
       ├─ Florence2 (Florence-2-large-PromptGen-v2.0, detailed_caption) ──► CLIPTextEncode (auto caption)
       └─ Qwen-Edit stage
            CheckpointLoaderSimple : Qwen-Rapid-AIO-SFW-v22.safetensors
            CLIPLoader             : qwen_3_4b.safetensors
            VAELoader              : ae.safetensors
            TextEncodeQwenImageEditPlus (positive prompt, see below)
            ReferenceLatent + FluxKontextMultiReferenceLatentMethod (index_timestep_zero)
            InpaintModelConditioning → VAEEncode
            BasicScheduler sgm_uniform, 4 steps · KSamplerSelect euler_ancestral
            DetailDaemonSamplerNode (0.3 / 0.1 / 0.9 / 0.5 / 0.25)
            SamplerCustom → VAEDecode
              └─ Z-Image stage
                   UNETLoader : z_image_bf16.safetensors
                   BasicScheduler sgm_uniform, 3 steps · KSamplerSelect er_sde
                   DetailDaemonSamplerNode (1 / 0.1 / 0.9 / 1 / 10)
                   SamplerCustom → VAEDecode → SaveImage
```

**Models (≈46 GB total)**

| File | Size |
| --- | --- |
| `checkpoints/Qwen-Rapid-AIO-SFW-v22.safetensors` | 26.5 GB |
| `diffusion_models/z_image_bf16.safetensors` | 11.5 GB |
| `text_encoders/qwen_3_4b.safetensors` | 7.5 GB |
| `vae/ae.safetensors` | 0.3 GB |

**Custom nodes**: `comfyui_layerstyle`, `rgthree-comfy`, `ComfyUI-Manager`, `ComfyUI-Impact-Pack`, `comfyui-florence2`, `comfyui-detail-daemon`.

**Positive prompt**

```
(masterpiece, best quality, ultra-realistic:1.2), fully restored vintage photograph,
vivid and natural colorization, true-to-life colors. Flawless surface,
(completely scratch-free, no dust, perfectly repaired:1.3). Highly detailed facial features,
clear and sharp eyes, realistic skin pores and texture, perfect facial symmetry,
(GFPGAN, CodeFormer style face restoration:1.1). 4K resolution, 8K, extremely detailed,
sharp focus, professional studio lighting, cinematic quality, highly detailed background,
HDR, photorealistic.
```

**How to use**: drop the JSON into `ComfyUI/user/default/workflows/`, install the custom nodes, put the four model files in the folders above, then queue the prompt.

---

## 3. Dataset

- 900 paired images in total, all named with a 6-digit id (`000001.jpg`), input and target sharing the same file name.
- **700** western old-photo pairs — "damaged → restored", used for DDColor training (`train 500 / val 100 / test 100`).
- **200** Chinese portrait pairs — color photo → grayscale → colorize → compare, used to validate generalization on Asian faces.
- Training strategy: gray input → predict color → L1/perceptual against the original color photo.

## Data & weights

The datasets, checkpoints (10 × 870 MB), training states (10 × 1.7 GB) and ComfyUI model files are **too large for GitHub** and are not committed here.
They are kept on Quark Pan / locally — open an issue or email if you need a link.

---

## What we learned

- No single model does both jobs well: colorization models (DDColor) do not repair structure, and structure models (CodeFormer) destroy skin texture.
- A **pipeline** of two specialists beats any single model for this task.
- Fine-tuning DDColor on 500 images is cheap (a few hours) and converges, but the *ab* output still shows a colour cast at inference — merging predicted *ab* with the original *L* needs care with value ranges.
- Automatic captioning (Florence-2) makes the workflow usable on arbitrary photos without hand-written prompts.

## Team

| | |
| --- | --- |
| **Wenjie Wang** (this repo) | dataset design, model comparison experiments, training monitoring, DDColor training env & hyper-parameters (20k-step run), ComfyUI environment, Qwen + Z-Image workflow adaptation & debugging |
| Taiping Chen | data collection, qualitative/quantitative comparison, comparison figures, presentation, report |

## Acknowledgements

[piddnad/DDColor](https://github.com/piddnad/DDColor) · [ComfyUI](https://github.com/comfyanonymous/ComfyUI) · [DeOldify](https://github.com/jantic/DeOldify) · [CodeFormer](https://github.com/sczhou/CodeFormer) · Qwen-Image-Edit · Z-Image · Florence-2 · LayerStyle / rgthree / Impact-Pack / Detail Daemon custom nodes.
