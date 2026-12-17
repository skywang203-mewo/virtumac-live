# Upstream Training & Ablation Scripts (`experiments/`)

> **Note:** These scripts are modularized from previously executed Colab experiment notebooks and have been verified statically (`py_compile` and AST import checks). They have not been re-run end-to-end in the local environment due to missing training dependencies; please install `requirements_train.txt` before execution.

> **说明：** 本目录脚本系由已执行的实验笔记本模块化整理而成，已完成静态语法（`py_compile`）与跨模块引用核对，但尚未在本地环境完成端到端重跑。实际运行前请先按 `requirements_train.txt` 安装训练依赖。

本目录是 VirtuMac-Live 上游研发/训练流程的**可复现工程化移植**：全部由原始 Colab 笔记本改写为无 Colab 依赖、命令行驱动、注释全英文的 `.py` 脚本，不包含任何 `.ipynb`、原始图片或中间数据表。

This folder is the **reproducible, CLI-driven port** of the upstream research notebooks (segmentation, feature extraction, benchmarking, ablation, live-asset export and the independent paracrine-GAT branch). Everything is plain `.py`; no `.ipynb`, raw images or intermediate tables are shipped here.

---

## 1. 环境 / Environment

```bash
pip install -r experiments/requirements_train.txt
```

`requirements_train.txt` 显式列出训练与评估依赖（`numpy, scipy, scikit-image, opencv-python-headless, Pillow, matplotlib, tifffile, torch, timm, cellpose, scikit-learn, lightgbm, umap-learn, pandas, openpyxl, seaborn`），**不继承**根目录 `requirements.txt`，因此不会把在线演示用的 `gradio` 拖进训练环境。全部脚本支持 `--device auto|cuda|cpu`，纯 CPU 可跑通（耗时更长）。

---

## 2. 数据流顺序 / Pipeline order

```text
segment_2h_6h_patches.py
        │  VirtuMac_Patches_128x128_{2h,6h}.npz + VirtuMac_Metadata_{2h,6h}.csv
        ▼
extract_features_fluonorm.py  (可选并行: extract_features_backbones.py)
        │  Features_{tp}_<backbone>_FluoNorm.npy   (以及 Fluo / Silhouette 特征)
        ▼
benchmark_baselines.py  /  ablation_cross_time.py
        │  VirtuMac_Benchmark_CV_Metrics.csv / VirtuMac_Final_Ablation_CV_Metrics.csv ...
        ▼
export_live_assets.py
        │  model_bundle.npz + gallery_6h.npz + live_config.json
        ▼
build_demo_fovs.py
           demo_fovs.npz  (4 组脱敏 2h 展示视野)
```

### 2.1 `data_prep/segment_2h_6h_patches.py`

* 输入：`--raw-dir` 下 `<timepoint>/<group>/{DAPI,ACTIN}/` 原始 TIFF/PNG。
* 处理：自然排序配对 → 自动识别信号通道与位深（8/16-bit 统一到 0-255）→ 下采样滚球去背景 → Cellpose 双通道整细胞分割 → 去边界残缺细胞 → 每细胞 128×128 去背景切片（荧光纹理 + 纯轮廓）→ 9 维手工形态 + M0 锚定 `MPI = 2.3·Z_e + Z_c`。
* 输出：`VirtuMac_Patches_128x128_{tp}.npz`、`VirtuMac_Metadata_{tp}.csv`、`VirtuMac_Skeleton_2h6h_Morphology_Baseline.xlsx`、`VirtuMac_Skeleton_{tp}_Segmentation_QC.png`。
* 备注：形态学长短轴已改用 `axis_major_length` / `axis_minor_length`（兼容 scikit-image ≥ 0.26 / 2.0 的推荐属性名，旧名 `major_axis_length` / `minor_axis_length` 在 0.26 触发 `FutureWarning`），CSV 列名保持 `major_axis_length` / `minor_axis_length` 以兼容下游表结构。

### 2.2 `data_prep/extract_features_fluonorm.py`

* 输入：`--patches-dir`（上一步的 `.npz`）、可选 `--meta-dir`（打印归一化前后组间亮度对比）。
* 处理：单细胞内部 `[P1, P99] → [10, 255]` 的 FluoNorm 归一化（背景置 0），再用 3 个冻结骨干提特征：`DINOv2 ViT-S/14 (126 px, 384-D)`、`DINOv3 ViT-S/16 (128 px, 384-D)`、`DINOv3 ConvNeXt-S (128 px, 768-D)`。
* 输出：`Features_{tp}_{backbone}_FluoNorm.npy`（6 个矩阵）。

### 2.3 `data_prep/extract_features_backbones.py`（消融用）

* 与 2.2 相同的 3 个骨干，但输入是原始 `patches_fluo` 与 `patches_silhouette`，输出 `Features_{tp}_{backbone}_Fluo.npy` 与 `..._Silhouette.npy`，用于“纹理 vs 纯剪影”对照。

### 2.4 `training/benchmark_baselines.py`

* 输入：`--data-dir` 下的 `VirtuMac_Metadata_{tp}.csv` 与 `Features_{tp}_<suffix>.npy`（7 组特征：手工形态 + 3 骨干 × Fluo/Silhouette）。
* 处理：M0 锚定 robust 缩放 + 正则化 ZCA；M1 vs M2 单细胞 5 折 `StratifiedGroupKFold`（按 `image_id` 分组）；3 个下游头：LinearProbe、LightGBM、单种子 Gated Attention-MIL；M0 与 BLK 视野作为未见组做零样本打分。
* 输出：`VirtuMac_Benchmark_CV_Metrics.csv`、`VirtuMac_Benchmark_FOV_Predictions.csv`、`VirtuMac_2h_MIL_CellAttention.csv`。

### 2.5 `training/ablation_cross_time.py`

* 处理：10 组特征 × 3 个下游 × 2 个时间点的四阶梯消融（手工形态 → 原始 Fluo → FluoNorm → 剪影）；2h ↔ 6h 跨时间零样本迁移；2h `DINOv3 ViTS16 FluoNorm` 的 PCA-30 → UMAP 潜空间轨迹。
* 输出：`VirtuMac_Final_Ablation_CV_Metrics.csv`、`VirtuMac_Final_FOV_Predictions.csv`、`VirtuMac_CrossTime_Transfer_Results.csv`、`VirtuMac_UMAP_DINOv3_ViTS16_FluoNorm.{csv,png}`。

### 2.6 `training/export_live_assets.py`

* 输入：`--data-dir`（metadata + `Features_{2h,6h}_dinov2_vits14_FluoNorm.npy`）、`--patches-dir`（`VirtuMac_Patches_128x128_6h.npz`）、`--anchors-json`（**默认值为脚本按自身位置解析出的 `<repo>/assets/live_config.json`**：`DEFAULT_ANCHORS = REPO_ROOT / "assets" / "live_config.json"`，其中 `REPO_ROOT = Path(__file__).resolve().parents[2]`，与当前工作目录无关；不再硬编码 18h 锚点）。
* 处理：M0 锚定白化（2h/6h）→ 2h 线性探针 + 5 种子（42/102/202/302/402，70 epoch）Gated Attention-MIL → PCA-30 与 2,400 点 UMAP 参考底图（每组最多 600）→ 6h 扰动方向向量 → 1,200 颗 6h 真实细胞检索库（每组 300）。
* 输出（全脱敏）：`model_bundle.npz`（11 个基础数组 + 5 种子 × 12 个 `mil_{i}_*` = 71 个数组，扰动方向键为 `delta_blockade_shift_6h`）、`gallery_6h.npz`（7 个数组）、`live_config.json`（`BLK` 标签 + `blockade_drop_pct` / `blockade_increase_pct` 键）、`VirtuMac_2h_FOV_Candidates.csv`。
* 与在线端对齐：把生成的三个文件复制到仓库 `assets/`（或设置 `VIRTUMAC_ASSETS_DIR`）即可被 `src/config.py` 读取。**注意：`v1.0.0` Release 中的预计算资产为历史键名版本**（`delta_a2a_shift_6h`、分组键 `A2A`、`a2a_*` 锚点键），由 `src/config.py` 的向后兼容层在加载时映射为 `delta_blockade_shift_6h` / `BLK` / `blockade_*`；重新运行本脚本导出的则是**脱敏新键名**（`delta_blockade_shift_6h`、`BLK`、`blockade_drop_pct` / `blockade_increase_pct`），两者在线端均可直接读取。

### 2.7 `demo/build_demo_fovs.py`

* 输入：`--assets-dir`（上一步的 `model_bundle.npz` + `live_config.json`）、`--raw-dir`（4 组各 1 张 2h F-actin + 1 张 DAPI，默认命名 `<group>_actin.tif` / `<group>_dapi.tif`，也可用 `--pairs-json` 显式指定）。
* 处理：Cellpose 分割 → 128×128 FluoNorm 切片 → DINOv2 ViT-S/14 特征 → 纯 NumPy 推理（白化 → 线性探针 → 5 种子 MIL → PCA/k-NN 投影）→ 每组 15 个数组（`{group}_rgb_disp`、`..._top4_attn` 等）。
* 输出：`demo_fovs.npz`、可选 `--qc-png` 四视野质控图。**注意：4 组原始 2h 原图不在本仓库内**，需自备。

### 2.8 辅助脚本

* `data_prep/quantify_18h_if.py`：18h 单通道（ARG1 / iNOS）定量——DAPI 核分割 + Voronoi 胞质外扩 + 0-255 线性定量 + M0 锚定 z-score 与带符号分子得分 + Mann-Whitney（Bonferroni）+ 可选 18h 128×128 切片导出。产出 `VirtuMac_18h_IF_Unified_Results.xlsx`（`SingleCell_Data / FOV_Summary / Group_Summary / Stats_Tests`）。
* `data_prep/fov_quality_control.py`：无监督视野质控（4 项指标的中位数/MAD 修正 z-score，阈值 2.5，单组最多剔除 25%，保护性降级为 `PASS_BORDERLINE`）。
* `common/pairing_qc.py`：配对 / 位深 / 通道体检。
* `common/io_utils.py`：路径、配对、分组标签归一化（`--group-map-json`）、图像与 Excel 读写等公共函数。

---

## 3. 分组标签口径 / Group label policy

* 全仓库只使用四个泛化标签：`M0 (Unactivated Control)`、`M1 (Pro-inflammatory Control)`、`M2 (Anti-inflammatory Polarized)`、`BLK (M2 + Virtual Pathway Blockade)`。
* 所有脚本只使用多组参数 `--groups`（`argparse` 写法为 `nargs="+"`，默认 `list(CANONICAL_GROUPS)` 即全部四组）：完整写法 `--groups M0 M1 M2 BLK`，只跑单组时写 `--groups BLK`（**代码中不存在单数 `--group` 参数**）。带 `--groups` 的脚本为 `common/pairing_qc.py`、`data_prep/segment_2h_6h_patches.py`、`data_prep/quantify_18h_if.py`、`demo/build_demo_fovs.py`；`training/` 与 `paracrine_gat_ot/` 下的脚本直接读取 metadata / 数据表中的 `group` 列（取值须为上述四个规范名）。**不做任何按文件名猜测分组**的逻辑。
* 外部旧表若仍带历史标签，用 `--group-map-json mapping.json` 传入映射，例如 `{"OLD_LABEL_A": "BLK", "OLD_LABEL_B": "M2"}`；未提供映射且标签不在四个规范名内时脚本会直接报错。
* 原始实验名、药物名、菌株/样本前缀与旧组键已从代码、字符串、示例注释与默认参数中彻底移除。

---

## 4. 关键数字（均来自上游运行日志，未做任何重算）/ Key numbers from upstream logs

> 以下数字是原始笔记本**运行日志**中的读数，仅作追溯与核对；重跑结果会因环境、随机种子与硬件差异略有浮动。

* 细胞规模：2h `5,553` 颗、6h `5,916` 颗；特征维度 ViT 骨干 `384`、ConvNeXt 骨干 `768`。
* 18h 切片导出：ARG1 `37,290` 颗、iNOS `27,994` 颗。
* 18h 湿实验锚点（与 `assets/live_config.json` 一致）：ARG1 M0 `1.20` / M1 `1.98` / M2 `110.53` / BLK `14.64`，阻断后下降 `86.8%`（`p = 3.34e-4`）；iNOS M0 `1.04` / M1 `84.56` / M2 `23.04` / BLK `45.56`，阻断后上升 `97.8%`（`p = 0.038`），iNOS 检测 `Z' = 0.758`。
* 2h 基准示例（5 折 OOF，均为 **LinearProbe 线性探针** 单细胞头）：`DINOv2_ViTS14_FluoNorm` 单细胞 AUC `0.996`，`DINOv3_ViTS16_FluoNorm` 单细胞 AUC `0.998`；手工形态（`Handcrafted_Morph`）单细胞 AUC `0.701`。（原始日志中同表另有 `LinearProbe` / `LightGBM` / `AttentionMIL` 三个下游头，此处数值对应 `CellAUC(Lin)` 一列。）
* 4 个 demo 视野细胞数：M0 `235`、M1 `266`、M2 `87`、BLK `286`；线性/MIL 视野概率分别为 `0.275/0.141`、`0.016/0.011`、`0.963/0.989`、`0.374/0.304`。
* 资产规模：`model_bundle.npz` 71 个数组；`gallery_6h.npz` 1,200 颗（每组 300）；UMAP 参考底图 2,400 点（每组最多 600）。
* **旁分泌-GAT 分支**：日志中 Fold 1/5 的单折读数为 `Paracrine_Full Val AUC = 0.8932`、`LR Val AUC = 0.7756`、学得尺度 `λ = 45.1 µm`。**这是第 1 折的单折日志，不是五折均值**；脚本运行时会打印全部 5 折与汇总表。
* **视野质控**：质控前 `77` 个视野、剔除 `15` 个、保留 `62` 个；细胞数 `15,626 → 11,979`。
* **捷径压力测试**：`Intensity_Only AUC = 0.7290`（整视野严格分折下的亮度捷径强度）。

---

## 5. 独立对照分支 `paracrine_gat_ot/`

该分支来自更早的端到端研究稿，与 DINOv2 + MIL 主线**并行保留**，用于展示“空间图 + 最优传输 + 捷径压力测试”的完整对照：

```text
features_and_truth.py → models.py → train_cv_ablation.py
                                  ↘ stress_test.py
```

* `features_and_truth.py`：2h/6h 单细胞表 → 12 维鬼笔环肽骨架特征（M0 锚定 z-score，无 MPI）+ 18h 双通道分子真值（`log1p` 后 M0 锚定 log-z）+ 视野级 5 折空间块（M1/M2 进训练，M0 与 BLK 全程不进训练）+ 稀疏旁分泌图（半径 100 µm，额外 1 维对数局部密度）。输出 `paracrine_dataset.pt`。
* `models.py`：`SparseParacrineGATLayer`（距离指数衰减的可学习长度尺度 λ）、`VelocityFieldNet`（2h → 6h 连续流场，RK4 积分）、`ParacrineFateModel`（18h 双分子头 + 连续命运头）、`MLPBaseline`、非平衡 Sinkhorn OT、1D 精确 OT 损失、监督对比损失。
* `train_cv_ablation.py`：5 折四路消融（完整 / 断边 / MLP / LogisticRegression），输出 `paracrine_cv_results.xlsx` 与 `paracrine_best_model.pt`。
* `stress_test.py`：整视野严格分折下的单特征 AUC、特征子集捷径拆解（Intensity-only / Density-only / 全 13 维 / 纯 10 维）、架构减法消融（GAT+OT 流场 / 仅 GAT / 纯 MLP，可用 `--skip-neural` 跳过）与逐视野辛普森审计；输出 `paracrine_stress_test.xlsx` 与 `paracrine_stress_dashboard.png`。

---

## 6. 已知边界 / Known limitations

* `build_demo_fovs.py` 需要 4 组原始 2h 原图，本仓库不提供；`demo_fovs.npz` 的键名与在线端 `src/config.py` 完全对齐。
* `export_live_assets.py` 的 `--anchors-json` 默认读取仓库 `assets/live_config.json`，因此重新导出前请确保该文件已存在且含 `gt_18h_fov_anchors`（`ARG1` / `INOS` × `M0/M1/M2/BLK` + `blockade_drop_pct` / `blockade_increase_pct`）。
* UMAP 依赖 `umap-learn` 与 `numba`；如安装失败可加 `--skip-umap`（此时 `model_bundle.npz` 不含 `umap_bg_*`，在线端无法投影轨迹）。
* 旁分泌分支的神经消融训练量较大，CPU 上建议先加 `--skip-neural` 只跑捷径审计。
