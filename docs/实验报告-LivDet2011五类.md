# 指纹活体与伪造材料 5 类分类 —— 实验结果报告

**日期**：2026-10-30
**数据集**：LivDet2011（指纹活体检测竞赛基准）
**任务**：同设备条件下的 5 类图像分类
**模型**：ResNet18 / ResNet50 / EfficientNet-B0（**不使用 YOLO**）

---

## 一、数据集

### 来源与规模

| 项目 | 内容 |
|---|---|
| 来源 | LivDet 2011（Liveness Detection Competition，指纹活体检测竞赛）|
| 原始数据 | 4 种采集设备：Sagem / Digital / Italdata / Biometrika |
| 本实验规模 | **13,155 张**（4 个设备共有的 5 个类别）|
| 划分 | train 9,085 / val 2,059 / test 2,011 |
| 图像 | 灰度指纹图（96×103 起），统一转 JPEG |

### 5 个类别

| 英文 | 中文 | 训练 | 测试 | 说明 |
|---|---|---|---|---|
| **Live** | 真人活体 | 4,554 | 1,226 | 真实手指按压，脊线连续、汗孔清晰 |
| **Gelatin** | 明胶 | 1,110 | 209 | 明胶翻模，质地偏软、边缘略糊 |
| **Latex** | 乳胶 | 1,069 | 223 | 乳胶翻模，对比度偏低、易出现气泡 |
| **Silicone** | 硅胶 | 1,173 | 170 | 硅胶翻模（含 Silgum），脊线锐利但反光不同 |
| **WoodGlue** | 木胶 | 1,179 | 183 | 木胶成膜，常出现干裂与不规则纹理 |

不均衡比 **Live : Latex ≈ 4.3 : 1**

### 数据质量审计（三项独立核验）

| 核验 | 方法 | 结果 |
|---|---|---|
| 跨 split 图像重复 | 13,155 张 MD5 比对 | **train∩val=0，train∩test=0，val∩test=0** ✅ |
| 受试者重叠 | 从文件名解析 (设备,受试者) | train 402 组 / val 71 组 / test 200 组，**0 重叠** ✅ |
| 评估诚实性 | 标签 100% 打乱后训练 | train 升到 99.99%，**val 仅 17.11%**（随机水平 20%）✅ |

> 第 3 项是决定性证据：若数据有泄漏，打乱标签后 val 也应很高。

### 为什么必须按受试者重新划分

LivDet2011 的第三方 "normalized" 版本自带 train/val/test，实测**同一受试者同时出现在三个 split**
（train∩test 有 455 个「设备+受试者」组合重叠）。由于假指纹是**用真人手指翻模**的，
同一根手指的真人图与假指模图若分处训练/测试集，模型可"记住纹路"作弊。
本实验已按 (设备, 受试者) 重新划分，彻底断开泄漏。

---

## 二、实验结果

### 表1  三模型测试集对比（2,011 张）

| 排名 | 模型 | **Top-1** | P(宏) | R(宏) | **F1(宏)** | 参数量 | 最佳轮 | 用时 |
|---|---|---|---|---|---|---|---|---|
| 1 | **efficientnet_b0** | **96.17%** | 93.37% | 93.77% | **93.38%** | **4.01 M** | 21 | 19.4 min |
| 2 | resnet18 | 95.92% | 93.24% | 92.63% | 92.85% | 11.18 M | 23 | 12.8 min |
| 3 | resnet50 | 94.78% | 92.18% | 90.31% | 90.73% | 23.52 M | 13 | 22.7 min |

验证集：efficientnet_b0 **96.55%** / resnet18 95.77% / resnet50 94.61%

### 核心结论

**① EfficientNet-B0 最优，且参数最少**
仅 **4.01 M** 参数（ResNet50 的 1/5.9）就达到 **96.17%**，
比 ResNet18 高 0.25 点、比 ResNet50 高 1.39 点 → **推荐作为部署模型**。

**② 模型容量不是瓶颈，过大反而下降**
ResNet50（23.52M）反而最差（94.78%），说明该任务不需要深模型，
浅层残差或轻量网络更合适（可能的过拟合/收敛问题）。

**③ 宏 F1（93.38%）明显低于 Top-1（96.17%）**
因为 Live 占 61%，拉高了总体准确率；小类（170–223 张）拖低了宏平均。
**论文应同时报告两个指标。**

### 表2  逐类指标（efficientnet_b0）

| 类别 | Precision | Recall | F1 | 测试样本 |
|---|---|---|---|---|
| Live 真人活体 | 0.993 | 0.986 | **0.989** | 1,226 |
| Silicone 硅胶 | 0.975 | 0.918 | 0.945 | 170 |
| Gelatin 明胶 | 0.921 | 0.952 | 0.936 | 209 |
| Latex 乳胶 | 0.960 | **0.865** | 0.910 | 223 |
| **WoodGlue 木胶** | **0.819** | 0.967 | 0.887 | 183 |

### 误差分析（论文核心素材）

从混淆矩阵（图3）看，主要错误高度集中：

| 错误类型 | 数量 | 占该真实类比例 |
|---|---|---|
| **Latex → WoodGlue（乳胶误判为木胶）** | **25** | **11.2%** |
| Live → Gelatin（真人误判为明胶） | 14 | 1.1% |
| Gelatin → WoodGlue | 9 | 4.3% |
| Silicone → Latex / → Live | 6 / 6 | 3.5% / 3.5% |
| WoodGlue → Live | 3 | 1.6% |

**关键规律**：
1. **Latex ↔ WoodGlue 是最主要的混淆对**（合计 27 例）——
   两者都是**成膜型材料**，翻模后表面纹理与反光特性相近
2. **WoodGlue 精确率最低（0.819）**——模型倾向把其他材料判成木胶（召回 0.967 但精确率低）
3. **真人识别最可靠（F1 0.989）**——脊线连续性、汗孔等生物特征难以伪造
4. 说明模型确实学到了材料相关的表面特性，但**对成膜类材料区分不足**

---

## 三、产出文件

📁 `D:\毕设代码\fingerprint-liveness\runs\fp5_3models\eval\`

| 文件 | 内容 |
|---|---|
| `test_comparison.csv` | 三模型对比表 |
| **`fig1_metrics.png`** | 图1 四项指标对比（Y 轴放大到 0.87–0.99）|
| **`fig2_accuracy_params.png`** | 图2 精度—参数量权衡 |
| **`fig3_confusion_best.png`** | 图3 最优模型混淆矩阵（计数 + 归一化）|
| **`fig4_summary_table.png`** | 图4 结果总表 |
| `<模型>_test_metrics.json` | 逐类 P/R/F1 + 混淆矩阵 |

📁 `D:\数据集文件\指纹\`

| 文件 | 内容 |
|---|---|
| **`_指纹_五类样张总览.png`** | 5 类真实样张（每类 4 张，含说明）|
| `livdet5\dataset_info.json` | 数据集元数据 |
| `livdet5\metadata.csv` | 每张图的 设备/受试者/材料/类别 |

📁 `D:\毕设代码\fingerprint-liveness\`

| 文件 | 内容 |
|---|---|
| `scripts\build_livdet.py` | LivDet → ImageFolder（含按受试者重划）|
| `scripts\build_loso.py` | 留一传感器数据集构建（跨设备实验备用）|
| `scripts\filter_classes.py` | 类别筛选 |
| `scripts\audit_pipeline.py` | 泄漏审计（MD5 + 类别一致性）|
| `scripts\make_fp_overview.py` | 样张总览生成 |
| `scripts\train_cls.py` | 主训练脚本（含 `--aug-mode finger`）|

---

## 四、复现命令

```powershell
$vpy = "D:\毕设代码\rice_cls\.venv\Scripts\python.exe"
$dst = "D:\毕设代码\fingerprint-liveness"

# 1) 下载（分块并行，单文件必须用这个）
& $vpy "$dst\scripts\hf_download_ranges.py" `
    --repo ThanhQuy78/LivDet11_normalized --file "LivDet2011_normalized.zip" `
    --out "D:\数据集文件\指纹\livdet" --chunks 8 --chunk-mb 32 --host hf-mirror.com

# 2) 构建 8 类（按受试者重划，防泄漏）
& $vpy "$dst\scripts\build_livdet.py" `
    --zip "D:\数据集文件\指纹\livdet\LivDet2011_normalized.zip" `
    --out "D:\数据集文件\指纹\livdet8" --split-mode subject --seed 42

# 3) 筛选 5 类
& $vpy "$dst\scripts\filter_classes.py" `
    --src "D:\数据集文件\指纹\livdet8" --out "D:\数据集文件\指纹\livdet5" `
    --classes "Live_真人活体" "Gelatin_明胶" "Latex_乳胶" "Silicone_硅胶" "WoodGlue_木胶"

# 4) 训练三模型（指纹专用增强：不裁剪、不旋转）
& $vpy "$dst\scripts\train_cls.py" `
    --model resnet18 resnet50 efficientnet_b0 `
    --epochs 30 --batch 32 --workers 4 --lr 1e-3 `
    --label-smoothing 0.1 --patience 10 --aug-mode finger `
    --data "D:\数据集文件\指纹\livdet5" --out "$dst\runs\fp5_3models"

# 5) 评估 + 出图（aug-mode 必须与训练一致）
& $vpy "$dst\scripts\eval_models.py" --runs "$dst\runs\fp5_3models" `
    --data "D:\数据集文件\指纹\livdet5" --aug-mode finger `
    --out "$dst\runs\fp5_3models\eval"
```

---

## 五、关键技术细节（写论文时要用）

### 为什么用 `--aug-mode finger` 而不是默认增强

| 默认增强 | 为什么不能用 |
|---|---|
| `RandomResizedCrop(0.7~1.0)` | **会裁掉指纹边缘**——篡改/材料痕迹常出现在边缘 |
| `RandomHorizontalFlip` | 指纹有方向性，翻转会破坏脊线走向 |
| `RandomRotation(10)` | 会让 Z 形切割等结构方向错乱 |

指纹专用：`Resize(224)` + `RandomAffine(translate 3%, scale 0.97~1.03)` + `ColorJitter`

### 评估时预处理必须与训练一致

实测踩过的坑：训练用 `Resize((224,224))`，而评估若用 `Resize(255)+CenterCrop(224)`，
会裁掉约 34% 的宽度，**准确率从 96% 假掉到 38%**。
所以 `eval_models.py` 增加了 `--aug-mode`，必须与训练一致。

---

## 六、可选的加分实验（若时间允许）

1. **8 类版本**（含 Playdoh 橡皮泥、EcoFlex 硅橡胶）：数据已有（`livdet8`），
   实测 in-domain 95.02%（ResNet18, 10 轮），可作为细粒度更细的对比
2. **跨设备泛化分析**：4 折留一传感器已完成（见 `runs/loso_*`），
   平均 **94.48% → 60.28%**，可作为"局限性"章节，说明单设备训练不可直接部署
3. **不均衡处理**：Live 占 61%，可试类别权重 / Focal Loss，看宏 F1 提升
4. **数据增强消融**：对比 `finger` 与 `default` 增强的效果差

---

## 七、论文题目建议（已查重）

682 条往届题目中，`指纹`、`捺印`、`掌纹`、`虹膜`、`静脉`、`生物特征`、
`身份认证`、`身份识别`、`刑侦`、`痕迹` **全部 0 次命中** ✅

（注意：`人脸` 已占 10 条，但指纹是**完全不同的模态**，学术上是明确区分点）

> **推荐题目：基于深度学习的指纹真伪与伪造材料分类与系统实现**
>
> 备选：
> 1. 基于深度学习的指纹活体检测与伪造材料识别研究
> 2. 基于轻量化卷积网络的指纹防伪识别与系统实现
