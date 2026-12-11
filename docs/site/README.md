# 作品集展示页（GitHub Pages）

这是可以放在简历里的**在线作品链接**：一个纯静态页面，把项目讲清楚——
做什么、怎么做、结果如何、代码在哪。

线上地址（部署后）：`https://<你的用户名>.github.io/fingerprint-liveness/`

## 目录

```
docs/site/
├── index.html     单页作品集（无构建步骤，直接打开即可）
├── data.js        页面数据：来自最终权重的真实推理结果
├── assets/        图表与示例指纹图
└── demo/          浏览器端 ONNX 在线试跑（见下）
```

`index.html` 不依赖任何 CDN 或框架，双击本地文件也能正常浏览；
所有数字（示例图识别结果、阈值-FAR/FRR 曲线、概率分布）都由
`scripts/build_site_data.py` 用最终权重真实推理生成，不是手写的示意值。

---

## `demo/` 浏览器端在线试跑（ONNX + WASM）

`docs/site/demo/` 是一个**纯前端**的推理页：不用后端、不用装 Python，
打开网页就能上传指纹图，模型在访问者自己的浏览器里跑，图片不上传服务器。

```
docs/site/demo/
├── index.html            交互页（上传 / 拖拽 / 8 张示例图 / 阈值滑块）
├── models/
│   ├── l1.onnx           第一级 活体检测（EfficientNet-B0 · 2 类）
│   ├── l2.onnx           第二级 材料识别（EfficientNet-B0 · 7 类）
│   └── manifest.json     类别顺序、输入尺寸、预处理参数、对齐验证结果
└── vendor/
    ├── ort.min.js        onnxruntime-web 1.16.3
    └── ort-wasm-simd.wasm  推理运行时（单线程 SIMD，11 MB）
```

### 导出模型

```bash
python scripts/export_onnx.py --out-dir docs/site/demo/models --n-eval 60
```

脚本会导出 fp32 ONNX，并做**逐张对齐验证**：同一批测试图分别走 PyTorch 与
ONNX Runtime，比较 Top-1 一致率与概率最大偏差（实测一致率 100%，最大偏差 2e-05）。

### 为什么不用 int8 量化

试过 ORT 静态 QDQ 量化（`--try-int8`）：模型从 15.3 MB 降到 4.7 MB，
但 L2 的 Top-1 一致率只有 **80.2%**（L1 96.4%），因为 EfficientNet-B0 的
深度可分离卷积与 SE 模块对逐张量激活量化很敏感。宁可下载大一点，也不能让页面上的
数字和论文对不上，所以最终发布的是 fp32。

### 为什么锁 onnxruntime-web 1.16.3

1.17 之后把 wasm 胶水拆成了 `ort-wasm-simd-threaded.mjs`，由动态 `import()` 加载；
在没有 COOP/COEP 响应头的静态托管（GitHub Pages 就是）上会报
`Failed to fetch dynamically imported module`。1.16.3 的胶水打包在 `ort.min.js` 内、
只额外取一个 `.wasm`，实测稳定。同时代码里固定 `numThreads = 1`：
多线程需要 `SharedArrayBuffer` + 跨源隔离，GitHub Pages 无法提供。

### 验证

```bash
# 1. 起静态服务器
python -m http.server 8899 --directory docs/site
# 2. 用真实浏览器跑一遍，断言页面上的判定与材料 Top-1
python scripts/check_demo_web.py
```

实测结果（同一批 8 张示例图，浏览器 vs PyTorch）：材料 Top-1 **8/8 一致**，
p(真人) 最大偏差 **0.0013**——差异来自 canvas 双线性插值与 PIL 双三次插值。

## 重新生成数据

改了模型或重新训练后，在项目根目录执行：

```bash
python scripts/build_site_data.py
```

脚本会：

1. 在测试集上跑第一级，导出 p(真人) 分布 → 阈值扫描曲线、概率直方图；
2. 对 8 张示例图跑完整级联推理 → 演示区的判定与 Top-3 概率；
3. 做 40 张的顺序延迟基准 → 首屏「单张推理延迟」；
4. 汇总 `docs/metrics/*.json` 的历史指标；
5. 复制所需图表与样例图到 `docs/site/assets/`，写出 `docs/site/data.js`。

## 部署到 GitHub Pages

### 方式一：自动部署（推荐）

仓库已内置工作流 `.github/workflows/pages.yml`。推送到 `main` 后：

1. 打开仓库 **Settings → Pages**；
2. **Source** 选择 **GitHub Actions**；
3. 等待 Actions 里的 `Deploy portfolio site to GitHub Pages` 跑完，
   地址会显示在 workflow 的 deploy 步骤里。

之后每次修改 `docs/site/` 下的文件并推送，页面都会自动更新。

### 方式二：手动指定目录

不用 Actions 的话，在 **Settings → Pages → Source** 选择
**Deploy from a branch**，分支选 `main`、目录选 `/docs/site` 即可
（`docs/site` 里已放 `.nojekyll`，避免 Jekyll 忽略以下划线开头的文件）。

## 放到简历里怎么写

> **基于深度学习的指纹活体检测与系统实现**（[在线演示](https://<用户名>.github.io/fingerprint-liveness/) · [源码](https://github.com/<用户名>/fingerprint-liveness)）
> PyTorch · EfficientNet · Flask · Grad-CAM。基于 LivDet 2013 构建 8 分类活体检测系统，
> 采用两级级联架构，测试集活体检测准确率 98.80%（FAR 2.14% / FRR 0.67%），端到端 94.82%；
> 独立完成数据处理、模型训练、跨设备泛化实验与 Web 推理系统实现。

## 注意

- 页面里的示例图与图表均为公开竞赛数据集（LivDet 2013）的样本，可公开展示；
- 若后续替换为自采数据，注意脱敏后再上传。

## 已部署地址

- 作品集：<https://yuluoqinglan.github.io/fingerprint-liveness/>
- 代码仓库：<https://github.com/yuluoqinglan/fingerprint-liveness>

由 .github/workflows/pages.yml 在 main 分支推送后自动部署。

> 境内可直连入口（Cloudflare Pages）：<https://fingerprint-liveness.pages.dev/>
> 在线试跑：<https://fingerprint-liveness.pages.dev/demo/>
> GitHub Pages 作为镜像保留：<https://yuluoqinglan.github.io/fingerprint-liveness/>
