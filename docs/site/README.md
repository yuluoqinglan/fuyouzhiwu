# 作品集展示页（GitHub Pages）

这是可以放在简历里的**在线作品链接**：一个纯静态页面，把项目讲清楚——
做什么、怎么做、结果如何、代码在哪。

线上地址（部署后）：`https://<你的用户名>.github.io/fuyouzhiwu/`

## 目录

```
docs/site/
├── index.html     单页作品集（无构建步骤，直接打开即可）
├── data.js        页面数据：来自最终权重的真实推理结果
└── assets/        图表与示例指纹图
```

`index.html` 不依赖任何 CDN 或框架，双击本地文件也能正常浏览；
所有数字（示例图识别结果、阈值-FAR/FRR 曲线、概率分布）都由
`scripts/build_site_data.py` 用最终权重真实推理生成，不是手写的示意值。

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

> **基于深度学习的指纹活体检测与系统实现**（[在线演示](https://<用户名>.github.io/fuyouzhiwu/) · [源码](https://github.com/<用户名>/fuyouzhiwu)）
> PyTorch · EfficientNet · Flask · Grad-CAM。基于 LivDet 2013 构建 8 分类活体检测系统，
> 采用两级级联架构，测试集活体检测准确率 98.80%（FAR 2.14% / FRR 0.67%），端到端 94.82%；
> 独立完成数据处理、模型训练、跨设备泛化实验与 Web 推理系统实现。

## 注意

- 页面里的示例图与图表均为公开竞赛数据集（LivDet 2013）的样本，可公开展示；
- 若后续替换为自采数据，注意脱敏后再上传。

## 已部署地址

- 作品集：<https://yuluoqinglan.github.io/fuyouzhiwu/>
- 代码仓库：<https://github.com/yuluoqinglan/fuyouzhiwu>

由 .github/workflows/pages.yml 在 main 分支推送后自动部署。

