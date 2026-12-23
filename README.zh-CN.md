# 老照片修复与上色（亚洲人像）

[English](README.md) | **中文**

面向中国家庭老照片的修复与上色：划痕、褪色、模糊人脸、缺失色彩。
课程大作业，最终落地为一套 **ComfyUI 两段式工作流**（Qwen-Image-Edit 修结构 → Z-Image 补细节与上色），底层是微调过的 **DDColor** 上色基座，以及两次早期尝试（DeOldify、CodeFormer）。

![效果对比](docs/images/comparison.png)

*左：输入黑白照片 · 中：DDColor 微调 2 万步（能上色，但偏蓝）· 右：最终 Qwen-Edit + Z-Image 工作流。*

---

## 速览

| | |
| --- | --- |
| 任务 | 老照片修复 + 上色，重点解决 **亚洲人脸** 上的效果问题 |
| 数据 | 900 组配对：700 组西方面孔（修复，train/val/test = 500/100/100）+ 200 组中国人像（上色泛化验证） |
| 尝试过 | DeOldify · CodeFormer（+ 自训 LoRA 风格上色器）· **DDColor 微调 2 万步** · **Qwen-Image-Edit + Z-Image（ComfyUI）** |
| 最终方案 | ComfyUI 32 节点工作流：Qwen-Rapid-AIO-SFW-v22（4 步 euler_ancestral）→ z_image_bf16（3 步 er_sde），Detail Daemon，Florence-2 自动生成描述 |
| 训练结果 | Iter 20,000：pix L1 **0.0231**，perceptual **0.0118**（每 2,000 步存一次，共 10 个 checkpoint） |

---

## 为什么做这个

中国家庭里到处都是老照片，但公开的修复模型基本都是在西方人脸上训练的，直接拿来用会遇到两个问题：

1. **上色**：中国人像常常上成灰的，或者整张偏冷偏蓝；
2. **结构**：划痕、折痕、模糊轮廓，上色模型根本不管；CodeFormer 这类人脸重建又过度平滑，出现"塑料感"。

对比四种方案之后的结论是 **拆开做**：让扩散编辑模型（Qwen-Image-Edit）修结构和轮廓，让细节模型（Z-Image）补纹理和颜色，同时保留一个微调过的 DDColor 作为上色基座和训练练手。

---

## 方案对比（定性）

| 方案 | 优点 | 缺点 | 结论 |
| --- | --- | --- | --- |
| **DeOldify** | 色彩鲜艳 | 偏色严重，不稳定 | ❌ 不采用 |
| **CodeFormer**（+ 自训上色器） | 人脸重建强 | 过度平滑、塑料感；自训上色偏蓝 | ❌ 不采用 |
| **DDColor 微调** | 上色自然、结构干净 | 推理有轻微色偏；修不了结构 | ⚠️ 作为上色基座 |
| **Qwen-Edit + Z-Image（ComfyUI）** | 结构清晰、细节丰富、颜色自然 | 吃显卡，不是单模型 | ✅ 最终方案 |

CodeFormer + 自训上色器的试错结果（整张偏蓝）保留在 `docs/images/trial_codeformer_lora.png`。

---

## 仓库结构

```
.
├── ddcolor/                       DDColor 微调（自己写的脚本）
│   ├── train_restoration.py       入口：切到 basicsr/ 调 train_pipeline
│   ├── test_model.py              用 ddcolor.pipeline 的 ColorizationPipeline 批量推理
│   ├── inference_my_model.py      直接 forward → result.npy（ab 两个通道）
│   ├── convert_to_image.py        ab 与原图 L 合成 → result.jpg
│   └── train_restoration.yml      最终训练配置（convnext-l、512、100 query、2 万步）
├── comfyui/
│   └── qwen_zimage_old_photo_workflow.json   32 节点工作流，可直接导入 ComfyUI
├── trial/                         失败的 / 探索性实验，留档
│   ├── lora_finetune_rgb.py       自训轻量 RGB 上色器（LoRAModel）
│   ├── color_to_bw.py             数据增强：对比度抖动 + 泛黄，RGB → 灰度
│   ├── prepare_training_data.py   配对 640×480 的 clear/black 图
│   ├── test_bw1.py                上面的推理脚本
│   └── lora_config.yaml           （草稿参数，和脚本不一致）
├── docs/
│   ├── images/                    前后对比图、试错图
│   └── OldPhotoRestoration_Presentation.pptx   项目汇报 PPT（15 页）
└── README.md / README.zh-CN.md
```

> `trial/` 仅供参考：里面还残留硬编码路径（`<LOCAL>/...`），不属于最终方案。

---

## 1. DDColor 微调

基座：[piddnad/DDColor](https://github.com/piddnad/DDColor)（convnext-l + MultiScaleColorDecoder，预测 LAB 的 ab 通道）。
用 700 组西方面孔训练，再用 200 组中国人像验证上色泛化。

**配置**（`ddcolor/train_restoration.yml`）

| 项 | 值 |
| --- | --- |
| 编码器 / 解码器 | convnext-l / MultiScaleColorDecoder，`num_queries 100`，`num_scales 3`，`dec_layers 9`，`last_norm Spectral` |
| 输入尺寸 | 512 × 512 |
| Batch | 4（train）、1（val） |
| 优化器 | Adam，lr 1e-5，betas (0.9, 0.99) |
| 学习率调度 | CosineAnnealingRestartLR，period 50000，eta_min 1e-7 |
| 迭代 | 20,000 步（500 张图 → 125 iter/epoch × 160 epoch） |
| 损失 | pixel L1 ×1.0 + ColorLoss ×0.1 + Perceptual（VGG19）×0.1 |
| 其他 | grad_clip 10，每 1000 步验证，每 2000 步存 checkpoint，seed 42 |
| 预训练 | `ddcolor_paper.pth` |

**收敛**（最终训练日志）

| Iter | pix | percep |
| --- | --- | --- |
| 19,500 | 0.0316 | 0.0129 |
| 19,800 | 0.0331 | 0.0148 |
| **20,000** | **0.0231** | **0.0118** |

共保存 10 个 checkpoint（`net_g_2000.pth … net_g_20000.pth`，每个约 870 MB），**未放进仓库**，见下方"数据与权重"。

### 运行

```bash
# 1) clone DDColor 并安装依赖，把 ddcolor_paper.pth 放到 DDColor/pretrain/
# 2) 把 ddcolor/train_restoration.yml 拷到 DDColor/options/train/，替换其中的 <PROJECT_ROOT>
# 3) 把 ddcolor/train_restoration.py 拷到 DDColor/ 下运行
python train_restoration.py
```

`test_model.py` 用 `ColorizationPipeline` 批量推理（`input_dir → output_dir`）；`inference_my_model.py` + `convert_to_image.py` 是调试输出色彩空间时写的最小前向。

---

## 2. ComfyUI 工作流（最终方案）

**节点结构**（`comfyui/qwen_zimage_old_photo_workflow.json`，32 个节点）

```
LoadImage
  └─ LayerUtility: ImageScaleByAspectRatio V2   （长边 1024、letterbox、lanczos）
       ├─ Florence2（Florence-2-large-PromptGen-v2.0，detailed_caption）──► CLIPTextEncode 自动描述
       └─ Qwen-Edit 阶段
            CheckpointLoaderSimple : Qwen-Rapid-AIO-SFW-v22.safetensors
            CLIPLoader             : qwen_3_4b.safetensors
            VAELoader              : ae.safetensors
            TextEncodeQwenImageEditPlus（正向提示词见下）
            ReferenceLatent + FluxKontextMultiReferenceLatentMethod（index_timestep_zero）
            InpaintModelConditioning → VAEEncode
            BasicScheduler sgm_uniform 4 步 · KSamplerSelect euler_ancestral
            DetailDaemonSamplerNode（0.3 / 0.1 / 0.9 / 0.5 / 0.25）
            SamplerCustom → VAEDecode
              └─ Z-Image 阶段
                   UNETLoader : z_image_bf16.safetensors
                   BasicScheduler sgm_uniform 3 步 · KSamplerSelect er_sde
                   DetailDaemonSamplerNode（1 / 0.1 / 0.9 / 1 / 10）
                   SamplerCustom → VAEDecode → SaveImage
```

**模型（约 46 GB）**

| 文件 | 大小 |
| --- | --- |
| `checkpoints/Qwen-Rapid-AIO-SFW-v22.safetensors` | 26.5 GB |
| `diffusion_models/z_image_bf16.safetensors` | 11.5 GB |
| `text_encoders/qwen_3_4b.safetensors` | 7.5 GB |
| `vae/ae.safetensors` | 0.3 GB |

**自定义节点**：`comfyui_layerstyle`、`rgthree-comfy`、`ComfyUI-Manager`、`ComfyUI-Impact-Pack`、`comfyui-florence2`、`comfyui-detail-daemon`。

**正向提示词**

```
(masterpiece, best quality, ultra-realistic:1.2), fully restored vintage photograph,
vivid and natural colorization, true-to-life colors. Flawless surface,
(completely scratch-free, no dust, perfectly repaired:1.3). Highly detailed facial features,
clear and sharp eyes, realistic skin pores and texture, perfect facial symmetry,
(GFPGAN, CodeFormer style face restoration:1.1). 4K resolution, 8K, extremely detailed,
sharp focus, professional studio lighting, cinematic quality, highly detailed background,
HDR, photorealistic.
```

**用法**：把 JSON 放进 `ComfyUI/user/default/workflows/`，装好自定义节点，四个模型文件放到对应目录，加载工作流直接运行。

---

## 3. 数据集

- 900 组配对图，全部用 6 位数字命名（`000001.jpg`），input / target 同名一一对应。
- **700** 组西方面孔（破损 → 修复），用于 DDColor 训练（train 500 / val 100 / test 100）。
- **200** 组中国人像（彩照 → 灰度 → 上色 → 与原图对比），用于验证亚洲人脸的泛化。
- 训练策略：灰度图输入 → 预测颜色 → 和原彩照算 L1 / 感知损失。

## 数据与权重

数据集、checkpoint（10 × 870 MB）、training_states（10 × 1.7 GB）以及 ComfyUI 模型文件 **体积太大，没有提交到 GitHub**。
目前放在夸克网盘 / 本机，需要的话开 issue 或邮件联系。

---

## 踩坑记录

- 单一模型很难同时做好两件事：上色模型（DDColor）不修结构，结构模型（CodeFormer）毁皮肤质感。
- **两个专精模型串成 pipeline**，效果明显好于任何单模型。
- DDColor 用 500 张图微调成本很低（几小时）且能收敛，但推理时 ab 输出仍有色偏；把预测的 ab 和原图 L 合成时要小心数值量纲。
- Florence-2 自动生成描述之后，工作流可以用于任意照片，不用手写提示词。

## 分工

| | |
| --- | --- |
| **王文杰**（本仓库） | 数据集设计、模型对比实验、训练过程监控、DDColor 训练环境与调参（2 万步训练）、ComfyUI 环境搭建、Qwen + Z-Image 工作流适配与调试 |
| 陈太平 | 数据收集、效果对比、对比图制作、PPT、答辩、文档整理 |

## 致谢

[piddnad/DDColor](https://github.com/piddnad/DDColor) · [ComfyUI](https://github.com/comfyanonymous/ComfyUI) · [DeOldify](https://github.com/jantic/DeOldify) · [CodeFormer](https://github.com/sczhou/CodeFormer) · Qwen-Image-Edit · Z-Image · Florence-2 · LayerStyle / rgthree / Impact-Pack / Detail Daemon 等自定义节点。
