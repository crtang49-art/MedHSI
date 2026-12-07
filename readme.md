# MedHSI-Flow

面向医学高光谱图像的标准化连续浸润分析流程

[English](README_EN.md) | 简体中文

> [!IMPORTANT]
> 本项目仅面向科研与方法学验证，不构成医疗器械、临床诊断工具或医疗建议。当前仓库不发布原始 `.hdr/.spe` 影像或 ROI mask。

---

## Overview

MedHSI-Flow 是一套从医学高光谱原始数据到连续评分热图的研究性工作流。项目将 ENVI 格式的 `.hdr/.spe` 数据、交互式 ROI 标注、随机森林波段筛选、patch 级深度学习、探索性阈值选择与可视化整合在同一流程中。当前实现围绕肺组织的磨玻璃成分与实性成分展开；迁移到其他医学高光谱任务前，需要重新训练并进行独立验证。



核心思路是 **Mixup-guided continuous infiltration learning**。模型利用 Mixup 构造两类组织之间的中间样本，以回归头输出 `[0, 1]` 范围的模型评分（称之为光谱表型评分）；投影头用于监督式对比学习。该分数是由训练标签和模型定义得到的研究性输出，不能直接解释为经过临床验证的真实浸润比例。推理时将重叠 patch 的评分聚合为空间热图。病理分组校准使用 ROI 内各 patch 的原始评分，根据患者 ROC AUC 选择区分 IA 与 AIS/MIA 的评分阈值。

```mermaid
flowchart TD
    A[ENVI hyperspectral data<br/>.hdr + .spe] --> B[get_data.py<br/>Three rectangular annotations]
    B --> C[outputs<br/>roi_pixels_all_bands.csv]
    C --> D[data_utils.py<br/>Per-case normal-tissue normalization]
    D --> E[roi_band_selection.py<br/>Random-forest band importance]
    E --> F[Selected band indices]

    A --> G[get_mask.py<br/>Interactive lasso ROI]
    G --> H[dataset/mask/0 and 1<br/>*_roi_mask.npy]
    F --> I[spe_process.py<br/>Band extraction, z-score, patches]
    A --> I
    H --> I
    I --> J[dataset/processed/0 and 1<br/>16 x 16 x 5 patches]
    J --> K[train.py<br/>Patient-level 5-fold training]
    K --> L[outputs<br/>Fold checkpoints + resnet_best_model.pth]

    L --> R[threshold_calibration.py<br/>Pathology groups]
    R --> S[Patch threshold and patient fraction cutoff]
    L --> N[inference.py<br/>Batch inference]
    L --> O[end_to_end_work.py<br/>Interactive end-to-end inference]
    N --> Q[Macro image + ROI heatmap<br/>PNG and PDF]
    O --> Q
```

| 阶段       | 主要方法                      | 输入                    | 输出                 |
| -------- | ------------------------- | --------------------- | ------------------ |
| 波段筛选     | 正常组织参考归一化 + Random Forest | 带像素标签的 CSV            | 波段重要性表和光谱图         |
| ROI 准备   | 交互式套索                     | `.hdr/.spe`           | 二值 `_roi_mask.npy` |
| Patch 生成 | 指定波段 + z-score + 滑窗       | 原始高光谱数据和 mask         | `16×16×5` patch    |
| 模型训练     | ResNet18 + Mixup + SupCon | 按 0/1 分类的 patch       | 5 折权重和最佳总体权重       |
| 病理分组校准   | 按患者 ROC AUC 选择阈值          | 模型、ROI 数据和病理分组表       | 各阈值 AUC、患者占比分界值    |
| 推理与展示    | 重叠 patch 聚合               | 模型、`.hdr/.spe` 和 mask | 连续热图与阈值占比          |

---

## Key Algorithms

### 1. RF-based importance band selection

1. 运行 `get_data.py`，依次标注正常组织（`label=2`）、实性成分（`label=1`）和磨玻璃成分（`label=0`）三个矩形区域。
2. 脚本在本地输出 `outputs/roi_pixels_all_bands.csv`，每行对应一个像素，包含 `filename`、`label`、坐标及 `band_0 ... band_299`。该逐像素数据表体积较大，且可能包含研究数据，不随公开仓库发布。
3. `data_utils.normalize_by_file_and_label2()` 以每个文件的正常组织平均光谱为参考，对该文件的所有像素逐波段归一化，从而减小病例间强度差异。
4. `roi_band_selection.py` 按 `filename` 分组划分训练集和测试集，先进行粗筛，再使用随机森林计算保留波段的重要性。

```bash
python src/get_data.py
python src/roi_band_selection.py
```

当前训练与推理脚本使用 0-based 波段索引 `[21, 20, 97, 98, 96]`。重新筛选波段后，应同步修改 `src/spe_process.py`、`src/inference.py` 和 `src/end_to_end_work.py` 中的 `TARGET_BAND_INDICES`，并保证波段数量与 `src/models.py` 的 `input_channels=5` 一致。如果已有 `outputs/wavelength_feature_importance.csv`，`src/roi_band_selection.py` 会复用该结果而不重新训练；需要重算时请先移走旧结果。

### 2. Train

训练数据准备分为三步：

1. 将 `.hdr/.spe` 文件按病例级标签放入 `dataset/raw_data/0` 或 `dataset/raw_data/1`。
2. 运行 `get_mask.py`，为每幅图像绘制套索 ROI；mask 会按标签保存到 `dataset/mask/0` 或 `dataset/mask/1`。
3. 运行 `spe_process.py`：读取 5 个目标波段，进行全图 z-score 标准化 ,并划分patch。

```bash
python src/get_mask.py
python src/spe_process.py
python src/train.py
```

`train.py` 使用修改后的 ResNet18。预测头输出连续模型评分，投影头用于监督式对比学习；前 30 个 epoch 使用 Mixup，后 20 个 epoch 使用原始样本稳定训练。数据按文件名开头的 8 位病人 ID 进行分组，并在类别内执行 5 折交叉验证，以减少同一病人 patch 泄漏到训练集和验证集的风险。因此，训练文件名必须以稳定且去标识化的病人 ID 开头。



### 3. 基于病理分组的阈值校准

在项目根目录运行以下命令。校准脚本调用 `inference.infer_heatmap_batched()` 生成评分热图，再计算每个样本 ROI 内评分超过各候选阈值的像素比例。

```bash
python src/threshold_calibration.py
```

1. 从 0.05 到 0.95，以 0.05 为步长扫描 patch 评分阈值 `T`。每个样本先计算 ROI 内评分严格大于 `T` 的像素占比，再对同一患者的多个样本占比取等权平均。
2. 以 IA 为阳性、AIS/MIA 为阴性，根据患者占比计算各阈值的 ROC AUC。脚本报告患者 AUC 最高的所有 `T`，并取其中最小的一个绘制患者 ROC 曲线。
3. 在该曲线上按最大 Youden 指数选出患者占比分界值。患者平均占比达到或超过该值时判为 IA。

`outputs/threshold_calibration/threshold_analysis_results.csv` 每行对应一个候选阈值，包含 `pixel_threshold`（patch 评分阈值）、`patient_auc`、`sample_auc` 和 `best`。终端报告最佳阈值、患者占比分界值及对应的敏感度和特异度。

### 4. 热图展示

```bash
python src/inference.py
```

`src/inference.py` 适合固定目录批处理：每个 `.hdr/.spe` 文件需要在 `inference_case/` 中配有同名的 `_roi_mask.npy`。输出包括完整视野的套索轮廓图和 ROI 局部连续热图，每幅图同时保存为 PNG 和 PDF，默认写入 `outputs/`。

`end_to_end_work.py` 提供 GUI 流程，可选择输入目录、输出目录和模型，随后交互绘制套索并直接生成热图：

```bash
python src/end_to_end_work.py
```

---

## Installation

### Step 1 -- Check your Python version

建议使用 **Python 3.13.5**。当前固定依赖组合已在 Python 3.13.5 环境中验证；其他 Python 版本可能可用，但尚未在本项目中系统测试。

```bash
python --version
# On some systems:
python3 --version
```

### Step 2 -- Clone and create a virtual environment

```bash
git clone https://github.com/crtang49-art/MedHSI.git
cd MedHSI
python -m venv .venv
```

激活虚拟环境：

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

### Step 3 -- Install dependencies

python.org 提供的官方 Python 安装程序通常已经包含 pip。激活虚拟环境后，确认并升级其中的 pip，然后安装依赖：

```bash
python -m pip --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果 pip 不可用，可先尝试 `python -m ensurepip --upgrade`。

如需 GPU 加速，请根据本机 CUDA 和操作系统，从 PyTorch 官方安装页面选择兼容的 `torch` 与 `torchvision` 构建；两者版本必须匹配。交互式套索依赖桌面图形环境和 Tk，纯无界面服务器不能直接运行 `get_mask.py` 或 GUI 版端到端脚本。

---

## Data Layout

训练数据按病例级 0/1 标签组织。每个 `.hdr` 必须有同目录、同文件名的 `.spe`。文件名开头应是去标识化且稳定的病人 ID；同一病人的不同图像应使用相同 ID。

```text
dataset/
├── raw_data/
│   ├── 0/
│   │   ├── <patient_id>_<case>.hdr
│   │   └── <patient_id>_<case>.spe
│   └── 1/
│       ├── <patient_id>_<case>.hdr
│       └── <patient_id>_<case>.spe
├── mask/
│   ├── 0/
│   │   └── <patient_id>_<case>_roi_mask.npy
│   └── 1/
│       └── <patient_id>_<case>_roi_mask.npy
└── processed/
    ├── 0/
    │   └── <patient_id>_<case>_y<row>_x<col>.npy
    └── 1/
        └── <patient_id>_<case>_y<row>_x<col>.npy
```

固定目录推理数据：

```text
inference_case/
├── <case>.hdr
├── <case>.spe
└── <case>_roi_mask.npy
```

病理分组校准默认读取 `threshold_calibration/` 下唯一的 `.xlsx`。首个工作表每行一个样本，三列为 `原文件名`、`病案号`、`分组`，也支持 `sample`、`patient_id`、`group`。原文件名填写不带扩展名的样本名。名单须包含 `AIS/MIA` 和 `IA` 两组，同一患者的分组须一致。

```text
threshold_calibration/
├── <roster>.xlsx
└── raw_data/
    ├── <sample>.hdr
    ├── <sample>.spe
    └── <sample>_roi_mask.npy
```

---

## Project Structure

```text
.
├── src/
│   ├── data_utils.py              # Per-case normal-reference normalization
│   ├── get_data.py                # Interactive rectangular ROI collection
│   ├── roi_band_selection.py      # Random-forest band selection
│   ├── get_mask.py                # Interactive lasso mask generation
│   ├── spe_process.py             # Selected-band patch preprocessing
│   ├── models.py                  # ResNet18-based continuous-score model
│   ├── train.py                   # Patient-grouped 5-fold patch training
│   ├── threshold_calibration.py   # Patch threshold by patient ROC AUC
│   ├── inference.py               # Fixed-folder batch inference
│   └── end_to_end_work.py         # GUI end-to-end inference
├── requirements.txt               # Pinned Python dependencies
├── outputs/                       # Published model/figures; pixel CSV is ignored
├── threshold_calibration/         # Pathology roster and ROI calibration data
├── dataset/
└── inference_case/
```

代码和结果应仅用于科研验证；任何临床应用都需要独立验证和相应监管批准。
