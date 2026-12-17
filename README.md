# VirtuMac-Live: 2h-to-18h Macrophage Morphogenetic & Virtual Pathway Blockade Simulator

[![Live Demo - ModelScope](https://img.shields.io/badge/Live%20Demo-ModelScope%20Studio-624AFF?style=for-the-badge)](https://modelscope.cn/studios/skywang5950/VirtuMac-Live)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gradio 5](https://img.shields.io/badge/UI-Gradio%205-F97316?style=for-the-badge)](https://gradio.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)

[English](#english) | [中文说明](#中文说明)

---

<a id="english"></a>

## English

**VirtuMac-Live** is a modular computational bioimaging and virtual-cell simulation toolkit that predicts **18-hour macrophage polarization fates** (anti-inflammatory M2 `ARG-1` vs. pro-inflammatory M1 `iNOS`) directly from **2-hour early F-actin cytoskeletal morphology**, while supporting interactive ***in-silico* Virtual Pathway Blockade perturbation**.

<!-- Uncomment after adding visuals to docs/ -->
<!-- ![Architecture Overview](docs/architecture.png) -->
![Interactive Simulator UI](docs/ui_preview.png)

### Core Pipeline & Anti-Shortcut Engineering

Fluorescence microscopy datasets frequently suffer from exposure drift and batch effects that allow deep vision models to exploit global brightness shortcuts. VirtuMac-Live enforces strict domain-specific safeguards throughout its inference pipeline:

```text
2h F-actin (+ optional DAPI) Microscopy FOV
   │
   ├── 1. Background Subtraction & Instance Segmentation (src/preprocessing.py)
   │      Rolling-ball background removal + neighbor masking -> zero background leakage
   │
   ├── 2. Single-Cell FluoNorm Normalization (128x128)
   │      Per-cell P1-P99 intensity normalization -> eliminates global exposure shortcuts
   │
   ├── 3. Frozen Foundation Model + M0-Anchored ZCA Whitening (src/inference.py)
   │      DINOv2 ViT-S/14 (384-D) aligned to unactivated M0 control baseline
   │
   ├── 4. Unified 100% Blind Inference (src/inference.py & src/kinetics.py)
   │      ├── Cell-Level Linear Probe      -> Single-cell P(M2) score
   │      ├── 5-Seed Gated Attention-MIL   -> FOV fate + Top-4 "Pioneer Cell" attention weights
   │      └── Soft UMAP Latent Posterior   -> Unified blind estimation for demo & custom uploads
   │
   └── 5. Decoupled Zero-Hallucination Visualization (src/morph_engine.py & src/visualization.py)
          ├── Biomechanical Elastic Morphing       (OpenCV cv2.remap driven by model predictions)
          ├── Real 6h Latent Nearest-Neighbor      (Retrieved from 1,200 real 6h cells, zero GAN pixels)
          └── 18h-Anchored Kinetics & UMAP Compass (Anchored to wet-lab 18h IF ground-truth stats)
```

### 18h Wet-Lab Statistical Anchors

The continuous kinetic trajectories (2h → 18h) and virtual blockade readouts are anchored to desensitized 18-hour immunofluorescence ground-truth statistics stored in `assets/live_config.json`:

| Phenotype Group | 18h ARG-1 (Mean ± SD) | 18h iNOS (Mean ± SD) | Key Perturbation Readout |
| :--- | :---: | :---: | :--- |
| **M0** (Unactivated Control) | 1.20 ± 1.07 | 1.04 ± 0.65 | Baseline resting state |
| **M1** (Pro-inflammatory Control) | 1.98 ± 1.09 | 84.56 ± 6.13 | Assay $Z' = 0.758$ (iNOS) |
| **M2** (Anti-inflammatory Polarized) | 110.53 ± 26.80 | 23.04 ± 7.91 | Spindle-like cytoskeletal elongation |
| **BLK** (M2 + Virtual Pathway Blockade) | 14.64 ± 3.51 | 45.56 ± 13.70 | ARG-1 **-86.8%** ($p = 0.000334$); iNOS **+97.8%** ($p = 0.038$) |

### Repository Structure

```text
virtumac-live/
├── app.py                        # Gradio UI assembly & CLI entry point
├── requirements.txt              # Runtime Python dependencies
├── LICENSE                       # MIT License
├── README.md                     # Bilingual project documentation
├── docs/                         # Architecture diagrams & UI screenshots
├── assets/
│   └── live_config.json          # Backbone config & 18h wet-lab statistical anchors
│   # Hosted on GitHub Releases (fetched via scripts/download_assets.py):
│   # ├── model_bundle.npz        (1.40 MB) ZCA whitening, linear probe, 5-seed MIL & UMAP
│   # ├── gallery_6h.npz          (4.37 MB) 1,200 real 6h FluoNorm patches & embeddings
│   # └── demo_fovs.npz           (3.78 MB) 4 desensitized 2h test FOVs (M0, M1, M2, BLK)
├── scripts/
│   └── download_assets.py        # Stdlib-only asset fetcher with SHA-256 check & local skip
└── src/
    ├── __init__.py
    ├── config.py                 # Relative path resolution & asset container
    ├── preprocessing.py          # Microscopy I/O, rolling-ball BG, watershed & FluoNorm
    ├── inference.py              # Lazy DINOv2 extractor & pure-NumPy Attention-MIL kernel
    ├── kinetics.py               # Blind latent posterior, kinetics & Virtual Pathway Blockade
    ├── morph_engine.py           # Biomechanical elastic cell deformation engine
    └── visualization.py          # Fast OpenCV FOV, 4x pioneer strip & dashboard rendering
```

### Prebuilt Release Assets

Binary weight bundles and desensitized demo archives are hosted under **GitHub Releases** (excluded from Git history to keep the repository lightweight):

| Asset File | Size | Description |
| :--- | :---: | :--- |
| `model_bundle.npz` | 1.40 MB | M0-anchored ZCA whitening matrix, linear probe, 5-seed MIL weights, PCA/UMAP manifold |
| `gallery_6h.npz` | 4.37 MB | 1,200 desensitized real 6h FluoNorm cell patches & L2-normalized DINOv2 embeddings |
| `demo_fovs.npz` | 3.78 MB | 4 desensitized 2h demonstration FOVs with masks and pre-extracted features |

Alternatively, download the three `.npz` files manually from the [Releases](https://github.com/skywang203-mewo/virtumac-live/releases) page and place them into `assets/`. You can also override the asset directory via the `VIRTUMAC_ASSETS_DIR` environment variable.

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/skywang203-mewo/virtumac-live.git
cd virtumac-live

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download prebuilt .npz inference bundles from GitHub Releases into assets/
python scripts/download_assets.py --repo skywang203-mewo/virtumac-live --tag v1.0.0

# 4. Launch the interactive web app
python app.py
```

Open `http://127.0.0.1:7860` in your browser.

> **Note:** Built-in test FOVs run instantaneously in pure NumPy. Uploading a custom 2h image triggers a one-time ~85 MB download of `vit_small_patch14_dinov2.lvd142m` via `timm`.

### Scientific Scope & Transparency

To maintain scientific rigor, VirtuMac-Live explicitly decouples neural inference from parametric rendering:

1. **Inference vs. Rendering:** Single-cell P(M2) scores, 5-seed MIL scores, pioneer attention weights, and UMAP projections are genuine neural outputs. The live 2h -> 18h cytoskeletal deformation canvas is an interpretable model-driven elastic warp (`cv2.remap`), deliberately avoiding generative diffusion models that risk biological hallucinations.
2. **Temporal Interpolation:** Intermediate trajectories between 2h and 18h use parametric Hill kinetics anchored to discrete 18h wet-lab immunofluorescence statistics rather than hourly live-cell fluorescence recordings.
3. **CPU Segmentation Trade-off:** Built-in demo FOVs were segmented offline with Cellpose; custom web uploads use an Otsu + nuclear-seeded watershed pipeline for fast CPU turnaround. Out-of-distribution magnifications or dense clumps may reduce segmentation accuracy.
4. **Data Desensitization:** All bundled assets, keys, and group labels (M0, M1, M2, BLK) are fully anonymized for research and engineering demonstration.

### Upstream Training & Ablation Scripts (experiments/)

Upstream data preparation, feature extraction, benchmarking, ablation and live-asset export scripts live in `experiments/` (pure `.py`, CLI-driven, Colab-free, English comments). The full pipeline is `segment_2h_6h_patches.py -> extract_features_fluonorm.py -> benchmark_baselines.py / ablation_cross_time.py -> export_live_assets.py -> build_demo_fovs.py`; the folder also includes 18h single-channel quantification, FOV quality control, and an independent spatial-graph + optimal-transport control branch in `experiments/paracrine_gat_ot/`. Training dependencies are listed in `experiments/requirements_train.txt`. See [`experiments/README.md`](experiments/README.md) for the pipeline order, CLI parameters, key log numbers and the paracrine-GAT branch.

### Data Availability & License

This repository provides the complete modular inference pipeline, desensitized demonstration FOVs, and precomputed lightweight model artifacts for reproducible technical evaluation. Raw full-resolution microscopy datasets and proprietary experimental materials are withheld pending publication.

Released under the [MIT License](LICENSE).

---

<a id="中文说明"></a>

## 中文说明

**VirtuMac-Live** 是一个模块化的计算生物成像与虚拟细胞交互仿真工具。系统输入 **2 小时** 早期 F-actin 细胞骨架荧光图像，通过 **DINOv2 (FluoNorm) + 5 种子门控注意力多示例学习（Gated Attention-MIL）** 预测 **18 小时** 巨噬细胞极化终局（抗炎 ARG-1 vs. 促炎 iNOS）、定位率先响应的“先锋细胞”，并支持通过 **虚拟通路阻断（Virtual Pathway Blockade）** 进度条实时观察细胞形态回缩与表型逆转。

### 核心工程亮点

- **防亮度捷径预处理**：单细胞滚球去背景 + 邻居掩码清零 + FluoNorm（单细胞 P1-P99 独立强度归一化），阻断视觉模型偷看曝光亮度作弊的通道。
- **100% 统一盲测推理**：内置 4 组脱敏测试视野（M0 / M1 / M2 / BLK）与用户上传的新图像共用完全相同的潜空间推理引擎，无任何组别标签硬编码捷径。
- **轻量化 CPU 优先部署**：核心推理权重与流形底图全部导出为纯 NumPy 资产（约 9.3 MB），配合启动预渲染底图与 OpenCV 合成，在普通 2 核 CPU 上即可实现 150-300 ms 级丝滑拖拽响应。
- **零幻觉可视化设计**：放弃黑盒生成式扩散模型，采用“模型概率驱动的生物力学弹性形变 + 1,200 颗真实 6h 细胞潜空间检索”双轨呈现，兼顾直观性与科研严谨度。

### 本地快速运行

```bash
# 1. 克隆仓库
git clone https://github.com/skywang203-mewo/virtumac-live.git
cd virtumac-live

# 2. 安装依赖（国内环境可选加清华镜像源 -i https://pypi.tuna.tsinghua.edu.cn/simple）
pip install -r requirements.txt

# 3. 从 GitHub Releases 自动下载并校验 .npz 资产（若本地 assets/ 已有对应文件则自动跳过）
python scripts/download_assets.py --repo skywang203-mewo/virtumac-live --tag v1.0.0

# 4. 启动交互式网页模拟器
python app.py
```

启动后在浏览器访问 `http://127.0.0.1:7860` 即可体验。

> **提示**：如需在 README.md 展示架构图与界面截图，只需将图片放入 `docs/` 目录并取消上方图片标签的注释即可。

### 上游训练与消融脚本 (experiments/)

上游数据制备、特征提取、基准评估、消融与在线资产导出脚本已整理至 `experiments/`（全部为 `.py`、命令行驱动、无 Colab 依赖、注释英文）。完整数据流为 `segment_2h_6h_patches.py → extract_features_fluonorm.py → benchmark_baselines.py / ablation_cross_time.py → export_live_assets.py → build_demo_fovs.py`；另含 18h 单通道定量、视野质控，以及独立的空间图 + OT 对照分支 `experiments/paracrine_gat_ot/`。训练依赖见 `experiments/requirements_train.txt`，细节、参数说明与关键日志读数见 [`experiments/README.md`](experiments/README.md)。

### 数据说明与开源协议

本仓库公开完整模块化算法推理源码、脱敏演示视野与轻量化模型权重，供技术评审与复现交流；未发表的全量原始高清显微图像及内部实验材料不随公开仓库分发。本项目采用 [MIT 开源协议](LICENSE)。
