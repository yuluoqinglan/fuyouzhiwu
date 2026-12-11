<div align="center">

# 基于深度学习的指纹活体检测与系统实现

**Fingerprint Liveness Detection with Deep Learning — Dataset, Models & Demo System**

![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-11.8-76B900?logo=nvidia&logoColor=white)
![Task](https://img.shields.io/badge/Task-Image%20Classification-1F3864)
![License](https://img.shields.io/badge/License-MIT-green)

**在线作品集（境内可直连）：<https://fingerprint-liveness.pages.dev/>**
· [在线试跑](https://fingerprint-liveness.pages.dev/demo/) ·
[备用镜像（GitHub Pages）](https://yuluoqinglan.github.io/fingerprint-liveness/)

</div>

---

## 目录

- [项目简介](#项目简介)
- [主要结果](#主要结果)
- [项目结构](#项目结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [实验结果复现](#实验结果复现)
- [关键设计](#关键设计)
- [已知局限](#已知局限)
- [文档索引](#文档索引)
- [上传到 GitHub](#上传到-github)
- [数据集与许可](#数据集与许可)

---

## 项目简介

识别一枚指纹是**真人手指**还是**伪造指模**（明胶 / 乳胶 / 木胶 / 硅胶等），并在判定为
伪造时进一步识别**伪造材料类型** —— 这是指纹识别系统走向实用前的第一道防线。

本项目在 **LivDet 2013** 数据库上完成三件事：

1. **扁平 8 类分类**：1 个真人 + 7 种伪造材料，用 3 种标准 CNN（MobileNetV3 / EfficientNet-B0 / ResNet18）
   在同一划分、同一超参下对比；
2. **两级（级联）分类**：先判"真人 / 伪造"，再对伪造样本判材料，直接给出活体检测行业口径的
   **FAR / FRR**；
3. **演示系统**：Flask + 网页界面，上传指纹图即返回活体结论、伪造材料与置信度，
   并用 **Grad-CAM** 给出模型关注区域（判定依据可视化）。

**核心结论**：扁平 8 类 **95.35%**、两级级联端到端 **94.82%**、跨设备（留一传感器）平均 **60.28%**。
同域准确率真实且无泄漏（标签打乱实验验证），但跨设备掉点显著 —— 两者都在本项目中被完整报告。

<div align="center">
  <img src="docs/figures/13_八类样张总览.png" width="88%" alt="8 类样张总览" />
  <div><i>LivDet 2013 八类样张（1 真人 + 7 种伪造材料）</i></div>
</div>

<div align="center">
  <img src="docs/figures/图1-技术路线图.png" width="76%" alt="技术路线图" />
  <div><i>图 1　技术路线图：数据层 → 方法层 → 系统层</i></div>
</div>

---

## 主要结果

### 1. 扁平 8 类分类（测试集 2,085 张，20 轮）

| 模型 | **Top-1** | 精确率(宏) | 召回率(宏) | **F1(宏)** | 参数量 | 训练耗时 |
|---|---:|---:|---:|---:|---:|---:|
| **MobileNetV3-Large** | **95.35%** | 90.12% | 92.35% | 90.96% | **4.21 M** | 11.5 min |
| EfficientNet-B0 | 95.25% | 91.17% | 92.25% | **91.47%** | 4.02 M | 17.0 min |
| ResNet18 | 94.39% | 89.31% | 90.29% | 89.35% | 11.18 M | 12.8 min |

<div align="center">
  <img src="docs/figures/01_扁平8类_三模型指标对比.png" width="72%" />
</div>

**逐类 F1（MobileNetV3-Large）**：真人 0.993 · 改性硅胶 0.970 · 高仿翻模 0.949 · 明胶 0.919 ·
橡皮泥 0.906 · 硅橡胶 0.893 · 木胶 0.850 · **乳胶 0.798（最难）**

乳胶主要被误判成木胶（11.9%）与硅橡胶（6.8%）—— 二者在灰度与纹理上与乳胶高度接近，
这是本任务的**真实难点**，也是准确率停在 95% 而非 99% 的原因。

### 2. 两级（级联）分类

| 阶段 | 任务 | 最优模型 | 指标 |
|---|---|---|---|
| **L1** | 真人 / 伪造（二分类） | EfficientNet-B0 | **Top-1 98.80%**，灵敏度 97.86%，特异度 99.33%，**FAR 2.14%（16/749），FRR 0.67%（9/1336）** |
| **L2** | 7 种伪造材料 | EfficientNet-B0 | **Top-1 88.25%**，F1(宏) 90.54% |
| **端到端** | 8 类最终结论 | 级联 | **94.82%**（较扁平 95.35% **−0.53 点**） |

<div align="center">
  <img src="docs/figures/10_两级_各阶段准确率.png" width="70%" />
</div>

> **为什么端到端反而略低？** 伪造样本必须两级都判对：
> 97.86% × 88.68% ≈ 86.8%，误差逐级累积。但级联换来的是**可解释的决策流程**
> 和**活体检测必需的 FAR / FRR 口径**（FAR 2.14% / FRR 0.67%，且阈值可按安全等级单独调节）——
> 这是面向业务的设计取舍。把 L1 阈值从 0.5 提到 0.9，FAR 可压到 0.93%，代价是 FRR 升到 2.02%。

### 3. 跨设备泛化（留一传感器，ResNet18）

| 留出传感器 | 同设备 val | 跨设备 test | 下降 |
|---|---:|---:|---:|
| Sagem | 94.89% | 64.35% | −30.54 |
| Digital | 93.28% | 63.26% | −30.02 |
| Italdata | 94.65% | **48.72%** | −45.93 |
| Biometrika | 95.08% | 64.78% | −30.30 |
| **平均** | **94.48%** | **60.28%** | **−34.20** |

详见 [`docs/跨设备泛化-LOSO.md`](docs/跨设备泛化-LOSO.md)。

---

## 项目结构

```
fingerprint-liveness/
├─ predict.py                    # 命令行推理（级联 / 扁平，单图 / 批量）
├─ fplib/                        # 共享推理库
│  ├─ __init__.py
│  ├─ predictor.py               # SingleStagePredictor / CascadePredictor
│  └─ gradcam.py                 # Grad-CAM 可解释性（判定依据热力图）
├─ server/                       # 演示系统（Flask 3 + 网页 + SQLite）
│  ├─ app.py                     # 页面路由与 JSON 接口 / Grad-CAM 可视化
│  ├─ db.py                      # 识别记录（SQLite）
│  ├─ templates/                 # index / history / model / about / docs / error
│  ├─ static/                    # style.css / detect.js
│  └─ README.md
├─ scripts/
│  ├─ hf_download_ranges.py      # 分块并行下载（HTTP Range，比逐文件快 20–40 倍）
│  ├─ hf_download_subset.py      # 按前缀下载 HF 子集（多文件并行）
│  ├─ build_livdet_generic.py    # LivDet 2011/2013/2015 通用构建（材料归一化 + 受试者划分）
│  ├─ build_two_stage.py         # 由 8 类派生 L1/L2（硬链接，秒级）
│  ├─ filter_classes.py          # 类别筛选（如只留 4 传感器共有的 5 类）
│  ├─ audit_pipeline.py          # MD5 跨 split 泄漏审计
│  ├─ train_cls.py               # 训练与多模型对比（含标签打乱验证）
│  ├─ eval_models.py            # 测试集评估（指标 / 混淆矩阵 / 图表）
│  ├─ eval_cascade.py            # 级联评估（FAR / FRR / 端到端 / 混淆矩阵）
│  ├─ build_loso.py              # 留一传感器数据集构建
│  ├─ make_loso_figures.py       # LOSO 汇总图
│  ├─ make_fp_overview.py        # 类别样张总览图
│  ├─ make_gradcam_figure.py     # 论文图纸「图7 Grad-CAM 关注区域」
│  └─ build_site_data.py         # 生成作品集页的真实推理数据
├─ docs/
│  ├─ 数据与划分说明.md
│  ├─ 实验报告-扁平8类.md
│  ├─ 实验报告-两级分类.md
│  ├─ 实验报告-LivDet2011五类.md
│  ├─ 跨设备泛化-LOSO.md
│  ├─ figures/                   # 全部结果图（含图7 Grad-CAM、图8 系统界面）
│  ├─ metrics/                   # 测试集指标 JSON
│  └─ site/                      # 在线作品集页（GitHub Pages）
├─ data/demo/                    # 8 张演示样张（每类 1 张）
├─ tests/
│  └─ test_smoke.py              # 冒烟测试（模型前向 / Grad-CAM / Flask 路由）
├─ requirements.txt
├─ LICENSE
└─ README.md
```

> `runs/`（训练产物、权重、日志）与 `data/`（数据集）**不纳入仓库**，见 `.gitignore`。
> 权重每个 15–106 MB，请按下方步骤自行训练生成，或放到 `server/weights/` 后直接启动演示。

---

## 环境要求

| 项 | 版本 |
|---|---|
| Python | 3.10 ~ 3.12（实测 3.12.6） |
| PyTorch | 2.4.1+cu118 / torchvision 0.19.1+cu118（实测；CPU 版亦可跑推理） |
| GPU | 可选。实测 RTX 3050 Laptop **4 GB 显存**可训全部模型（batch 32，OOM 时自动降档） |
| 其它 | Pillow、NumPy、Matplotlib、scikit-learn、pandas、Flask |

安装：

```bash
# 1) 先装匹配 CUDA 的 PyTorch（cu118 适配 RTX 30 系及更早驱动）
pip install torch==2.4.1 torchvision==0.19.1 \
    --index-url https://download.pytorch.org/whl/cu118

# 2) 其余依赖
pip install -r requirements.txt

# CPU-only 环境把 --index-url 换成 .../whl/cpu 即可
```

---

## 快速开始

### 1. 数据准备

```bash
# ① 下载（2.0 GB，HTTP Range 分块并行，比逐文件下载快 20–40 倍）
python scripts/hf_download_ranges.py \
    --repo ThanhQuy78/LivDet13_normalized \
    --file LivDet13_normalized.zip \
    --out data/raw/LivDet13_normalized.zip \
    --chunks 8 --chunk-mb 32 --host hf-mirror.com

# ② 构建 8 类数据集（材料名归一化 + 按受试者重划 + 转 JPEG）
python scripts/build_livdet_generic.py \
    --zip data/raw/LivDet13_normalized.zip \
    --out data/livdet13_cls \
    --split-mode subject

# ③ 泄漏审计（应输出 0 重复）
python scripts/audit_pipeline.py data/livdet13_cls

# ④ 派生两级数据集（硬链接，秒级）
python scripts/build_two_stage.py \
    --src data/livdet13_cls \
    --out1 data/two_stage/stage1 --out2 data/two_stage/stage2
```

> 国内网络请用 `--host hf-mirror.com` 镜像；`huggingface.co` 在部分地区不可达。
> 数据集仅限学术研究使用，仓库不附带。

### 2. 训练

```bash
# 扁平 8 类，三模型对比（约 40 分钟 / RTX 3050 4GB）
python scripts/train_cls.py --data data/livdet13_cls --model mobilenet_v3_large efficientnet_b0 resnet18 \
    --epochs 20 --aug-mode finger --out runs/flat8

# 两级：第一级（二分类）
python scripts/train_cls.py --data data/two_stage/stage1 --model efficientnet_b0 mobilenet_v3_large \
    --epochs 20 --aug-mode finger --out runs/two_stage_L1

# 两级：第二级（7 类材料）
python scripts/train_cls.py --data data/two_stage/stage2 --model efficientnet_b0 \
    --epochs 20 --aug-mode finger --out runs/two_stage_L2
```

`--aug-mode finger` 是本数据集推荐的增强策略：只做轻微旋转与色彩抖动，
**不做随机裁剪、不做水平翻转**（指纹有方向性，翻转等于制造不存在的指纹）。

### 3. 评估

```bash
# 单级评估（指标表 + 混淆矩阵 + 图表）
python scripts/eval_models.py --data data/livdet13_cls/test --runs runs/flat8 --aug-mode finger

# 级联评估（FAR / FRR / 端到端 / 混淆矩阵）
python scripts/eval_cascade.py --l1-runs runs/two_stage_L1 --l2-runs runs/two_stage_L2 \
    --data data/two_stage/stage1/test --aug-mode finger
```

### 4. 命令行推理

```bash
# 两级级联（默认，需先训练 L1/L2）
python predict.py --image data/demo/Live_真人活体.jpg
python predict.py --dir data/demo --csv preds.csv

# 扁平单模型
python predict.py --weights runs/flat8/mobilenet_v3_large/best.pt --image data/demo/Latex_乳胶.jpg

# 只用 CPU / 调高活体判定阈值（更严格，减少误放行）
python predict.py --image x.png --device cpu --live-threshold 0.8
```

输出示例：

```
====================================================================
两级级联  L1=efficientnet_b0(4.01M)  L2=efficientnet_b0(4.02M)
设备=cuda  阈值=0.5  预处理=finger
====================================================================
文件    : Gelatin_明胶.jpg  (312×372)
结论    : 伪造 → 明胶（伪造）
详情    : p(fake)=0.9512, 材料置信度=0.9582
耗时    : 19.6 ms

候选概率：
  明胶（伪造）          95.82%  ████████████████████████████
  硅橡胶（伪造）          1.02%  █
  改性硅胶（伪造）         0.84%  █
```

### 5. 演示系统

```bash
python server/app.py
# 浏览器打开 http://127.0.0.1:8000
```

| 接口 | 说明 |
|---|---|
| `GET /` | 上传界面（拖拽 / 点击选图，实时阈值滑块） |
| `GET /health` | 模型、类别、设备、预处理、加载耗时、Grad-CAM 是否可用 |
| `POST /api/predict` | 上传图片 → `{is_live, pred_zh, conf, stage1, topk, gradcam, latency_ms}` |
| `POST /api/predict/batch` | 批量识别（最多 50 张） |
| `GET /api/records` | 历史记录（分页 / 按标签筛选），可导出 CSV |
| `GET /api/metrics` | 读取测试集指标 |
| `GET /docs` | 接口文档页（含 curl 示例与 Grad-CAM 返回结构） |

`gradcam` 字段返回两个面板，每个含 `gray / heat / overlay` 三张 PNG 的 data URI：
- `liveness`：一级判定的关注区域（真人 / 伪造指模）
- `material`：二级判定的关注区域（具体伪造材料），判为真人时为 `null`

环境变量：`FP_MODE=cascade|flat`（默认 cascade）、`FP_DEVICE=cuda|cpu`、
`FP_LIVE_THRESHOLD=0.5`、`FP_CAM=1`（设为 `0` 关闭热力图以省显存）。

> 权重缺失时服务会报错退出。请先训练，或把权重放到 `server/weights/`
> （`l1_best.pt` / `l2_best.pt` / `best.pt`）。

### 6. Grad-CAM 图纸与系统截图

```bash
python scripts/make_gradcam_figure.py     # → docs/figures/图7-GradCAM关注区域.png
```

<div align="center">
  <img src="docs/figures/图7-GradCAM关注区域.png" width="82%" alt="Grad-CAM 关注区域" />
  <div><i>图 7　Grad-CAM 关注区域：真人样本聚焦脊线中心区，伪造样本被模具边缘、气泡与反光激活</i></div>
</div>

<div align="center">
  <img src="docs/figures/图8-系统运行主界面.png" width="88%" alt="系统运行主界面" />
  <div><i>图 8　系统运行主界面（Flask）：两级判定 + 材料 Top-3 + 两组 Grad-CAM</i></div>
</div>

### 7. 冒烟测试

```bash
python tests/test_smoke.py          # 不需要数据集与权重
```

覆盖：模型构建与前向、checkpoint 加载、Grad-CAM 输出形状与值域、Flask 全部路由注册。

---

## 实验结果复现

| 实验 | 命令 | 产出 |
|---|---|---|
| 扁平 8 类三模型 | `train_cls.py --data .../livdet13_cls --model mobilenet_v3_large efficientnet_b0 resnet18 --epochs 20 --aug-mode finger --out runs/flat8` | `runs/flat8/*/best.pt` |
| 扁平评估 | `eval_models.py --data .../livdet13_cls/test --runs runs/flat8 --aug-mode finger` | `runs/flat8/eval/fig1–4` |
| 两级 L1 / L2 | `train_cls.py --data .../two_stage/stage1`、`.../stage2` | `runs/two_stage_L{1,2}/*` |
| 级联端到端 | `eval_cascade.py --l1-runs runs/two_stage_L1 --l2-runs runs/two_stage_L2 --data .../stage1/test` | `runs/two_stage_eval/` |
| 跨设备 LOSO | `build_loso.py --meta .../metadata.csv --src ... --out ... --holdout <传感器>`，四折后跑 `make_loso_figures.py` | `docs/metrics/loso_summary.json` |
| 泄漏审计 | `audit_pipeline.py <ImageFolder 根目录>` | 终端输出 |
| 标签打乱验证 | `train_cls.py --shuffle-frac 1.0 ...` | val 应 ≈ 随机水平 |

全部超参：AdamW，lr 3e-4，CosineAnnealingLR，AMP 混合精度，label smoothing 0.1，
batch 32（OOM 时自动 32→16→8→4），早停 patience 8，ImageNet 预训练迁移。

---

## 关键设计

**1. 按受试者划分，杜绝"记忆手指"**
LivDet 官方划分不按受试者，同一手指的多次按压会跨 train/test 出现。本项目统一解析受试者 ID
后重划（264 组，train 184 / val 40 / test 40，零重叠），并做 MD5 跨 split 审计（0 重复）。

**2. 标签打乱实验自证清白**
把标签随机重排后重训：train 99.99% / **val 17.11%**（低于随机 1/5）。这说明训练/评估流程
没有泄漏 —— 同域 95% 是诚实的，不是"数据太简单"或"标签泄漏"。

**3. 训练-评估-推理三处预处理严格一致**
指纹图的预处理模式会**影响 3.6 个点**（早期用 `Resize(1.14×)+CenterCrop` 评估，比训练的
`Resize(方形)` 少看 34% 宽度，准确率从 78.8% 掉到 38.0%）。现在：
- `aug_mode` 写入 checkpoint；
- 推理时优先读 checkpoint 的 `aug_mode`，老权重回落到 `finger`；
- `fplib.predictor.build_eval_transform()` 与 `train_cls.py` 的 `eval_tf` 一一对应。

**4. 类别顺序只信 checkpoint**
所有类别名保存在 `checkpoint["classes"]`，推理时直接读取，绝不依赖 ImageFolder 字母序 ——
避免"训练时是 Latex，推理时按字母序变成 Gelatin"这种静默错误。

**5. Grad-CAM 与判定同源**
热力图复用判定的同一次前向（一级用 L1、二级用 L2），勾住 backbone 末层卷积特征，
不是对整图再做一次无关的显著性计算。实测：真人样本的高响应集中在脊线连续的中心区，
伪造样本则集中在模具边缘、气泡与反光处 —— 与人工判活的依据一致，
说明模型学的是判别性线索而非背景偏置。单张热力图 263–295 ms（GPU），
`FP_CAM=0` 可关闭以省显存。

---

## 已知局限

1. **跨设备掉点严重**（60.28%）：同域 95% 无法直接迁移到新采集仪。实际部署需目标设备少量标定，
   或引入域自适应（频域特征 / 直方图归一化 / 随机风格增强）。
2. **乳胶（Latex）识别最弱**（F1 0.798，级联下召回仅 66.5%），主要与木胶混淆。
3. **类别不均衡**：真人 8,874 vs 明胶 800（约 11:1）。已用宏平均 F1 报告，但少数类召回仍偏低。
4. **只看单帧图像**，未利用多帧/多指融合；实际系统常需多指投票。
5. 数据集为竞赛数据集（受控采集），与真实刑侦/门禁场景的噪声分布仍有差距。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [`docs/数据与划分说明.md`](docs/数据与划分说明.md) | 数据来源、类别分布、按受试者划分、泄漏审计、预处理 |
| [`docs/实验报告-扁平8类.md`](docs/实验报告-扁平8类.md) | 8 类三模型完整实验记录 |
| [`docs/实验报告-两级分类.md`](docs/实验报告-两级分类.md) | 级联方案设计、FAR/FRR、误差分析 |
| [`docs/实验报告-LivDet2011五类.md`](docs/实验报告-LivDet2011五类.md) | 5 类难度对照实验（96.17%，说明 2013 更难） |
| [`docs/跨设备泛化-LOSO.md`](docs/跨设备泛化-LOSO.md) | 留一传感器实验与讨论 |
| [`server/README.md`](server/README.md) | 演示系统接口说明 |
| [`docs/site/README.md`](docs/site/README.md) | 在线作品集页、浏览器端 ONNX 试跑与 GitHub Pages 部署说明 |
| [`docs/部署-境内可用方案.md`](docs/部署-境内可用方案.md) | 境内免 VPN 打开：离线演示包 / Cloudflare Pages / 内网穿透 |

---

## 在线作品集（可直接放进简历）

仓库自带一个**纯静态作品集页**，无需构建、无外部依赖，可直接托管为公开链接：

```
docs/site/index.html       单页作品集：在线演示 / 阈值策略 / 实验结果 / 技术方案 / 工程实现
docs/site/data.js          页面数据，由 scripts/build_site_data.py 用最终权重真实推理生成
docs/site/assets/          图表与 8 张示例指纹
docs/site/demo/            浏览器端在线试跑：ONNX + WebAssembly，不用后端也能跑两级模型
```

### 浏览器里直接试跑（无需环境）

`docs/site/demo/` 把两级模型导出成 ONNX，用 ONNX Runtime Web 在**访问者自己的浏览器**里推理：
上传一张指纹图 → 一级判「真人 / 伪造」→ 判定为伪造时二级给出材料 Top-3，
图片不上传服务器。实测与 PyTorch 端结果一致：8 张示例图材料 Top-1 **8/8 相同**，
p(真人) 最大偏差 **0.0013**。

```bash
# 本地预览（浏览器安全策略禁止 file:// 读取 .onnx，需走 http）
python -m http.server 8899 --directory docs/site
# 打开 http://127.0.0.1:8899/demo/
```

模型导出与验证：

```bash
python scripts/export_onnx.py --out-dir docs/site/demo/models   # 导出 + 逐张对齐验证
python scripts/check_demo_web.py                                # 用真实浏览器跑一遍并断言结果
```

> 为什么发 fp32 而不是 int8：int8 量化能把模型从 15 MB 压到 4.7 MB，
> 但二级材料识别的 Top-1 一致率只有 80%，发布出去会和论文数字对不上，所以放弃。

**开启线上链接（一次性配置，约 1 分钟）**

1. 仓库 → **Settings → Pages**
2. **Source** 选 **GitHub Actions**
3. 推送到 `main` 后，工作流 `.github/workflows/pages.yml` 自动发布
4. 地址形如 `https://<你的用户名>.github.io/<仓库名>/`

细节见 [`docs/site/README.md`](docs/site/README.md)（含简历文案模板）。

> 重新训练模型后，执行 `python scripts/build_site_data.py` 即可刷新页面里的
> 演示结果、阈值曲线、概率分布与延迟基准。

---

## 上传到 GitHub

```bash
cd fingerprint-liveness
git init -b main
git add .
git commit -m "feat: 指纹活体检测 8 类分类 + 两级级联实验 + 演示系统"
git remote add origin https://github.com/<你的用户名>/fingerprint-liveness.git
git push -u origin main
```

> `runs/`（权重与日志，约 1.1 GB）和 `data/`（数据集，约 4.3 GB）已被 `.gitignore` 排除，
> 实际入库约 5 MB，不会触发 GitHub 的 100 MB 单文件限制。
> 若要把训练好的权重一起发布，建议走 **GitHub Releases** 上传 `best.pt`，而不是直接提交进仓库。

---

## 数据集与许可

- **代码**：MIT License，见 [LICENSE](LICENSE)。
- **数据集**：LivDet 2013 由 University of Bologna 等发布，**仅限学术研究使用**，
  仓库不包含数据集本体；`data/demo/` 仅 8 张样张用于验证程序可运行。
  请遵循 <https://livdet.org/> 的原始条款。
- 本项目为江西科技学院本科毕业设计（2027 届）。

## 参考

```bibtex
@inproceedings{livdet2013,
  title     = {LivDet 2013 Fingerprint Liveness Detection Competition},
  booktitle = {International Conference on Biometrics (ICB)},
  year      = {2013},
  publisher = {IEEE}
}
```

<div align="center"><sub>如果这个项目对你有帮助，欢迎 Star ⭐</sub></div>
