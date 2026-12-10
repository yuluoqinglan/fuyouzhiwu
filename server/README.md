# 指纹活体检测演示系统（Flask）

把训练好的两级级联权重封装成 HTTP 服务：网页上传界面 + JSON 接口 + Grad-CAM 可解释性。
这是毕业设计「系统实现」部分。

## 启动

```bash
# 在项目根目录执行
python server/app.py

# 或指定端口
FP_PORT=8010 python server/app.py
```

打开 <http://127.0.0.1:8000>，接口文档页 <http://127.0.0.1:8000/docs>。
PowerShell 设置端口：`$env:FP_PORT=8010; python server/app.py`。

## 两种模式

| 模式 | 说明 | 启用方式 |
|---|---|---|
| `cascade`（默认） | 两级级联：L1 判真人/伪造 → 伪造再走 L2 判材料 | 默认；需 L1、L2 权重存在 |
| `flat` | 单个 8 类模型直接分类 | `FP_MODE=flat` 或缺少 L1/L2 权重时自动回退 |

权重查找顺序：

```
server/weights/l1_best.pt   →  runs/two_stage_L1/<model>/best.pt
server/weights/l2_best.pt   →  runs/two_stage_L2/<model>/best.pt
server/weights/best.pt      →  runs/fp8_3models/mobilenet_v3_large/best.pt   （扁平）
```

把权重放到 `server/weights/` 即可脱离 `runs/` 独立部署。

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `FP_MODE` | `cascade` | `cascade` / `flat` |
| `FP_DEVICE` | 自动 | `cuda` / `cpu` |
| `FP_LIVE_THRESHOLD` | `0.5` | 第一级判「真人」的概率阈值；调高更严格（减少误放行，FRR 升高） |
| `FP_CAM` | `1` | 是否计算 Grad-CAM；设 `0` 关闭以省显存（单张约 +270 ms） |
| `FP_PORT` | `8000` | 监听端口 |

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 上传界面（`index.html`） |
| GET | `/history` | 识别历史（分页 / 按标签筛选 / 导出 CSV） |
| GET | `/model` | 模型与测试集指标 |
| GET | `/about` | 系统说明 |
| GET | `/docs` | 接口文档页 |
| GET | `/health` | 模型、类别、设备、预处理模式、加载耗时、Grad-CAM 开关 |
| GET | `/api/metrics` | 测试集指标（读取 `runs/**/eval/*.json`） |
| GET | `/api/samples` | 列出 `data/demo/` 下的演示图 |
| GET | `/api/sample/{name}` | 取某张演示图 |
| POST | `/api/predict` | 上传图片，返回活体结论 + 伪造材料 + 置信度 + Grad-CAM |
| POST | `/api/predict/batch` | 批量上传（最多 50 张） |
| GET | `/api/records` | 历史记录（`page` / `size` / `label`） |
| DELETE | `/api/records/{id}` | 删除一条记录 |
| GET | `/api/records/export` | 导出 CSV |
| GET | `/api/stats` | 累计识别次数与统计 |

### `POST /api/predict` 示例

```bash
curl -X POST -F "file=@data/demo/Gelatin_明胶.jpg" -F "threshold=0.5" http://127.0.0.1:8000/api/predict
```

```json
{
  "is_live": false,
  "stage1": {"label": "伪造指模", "p_real": 0.0488, "p_fake": 0.9512, "threshold": 0.5},
  "pred": "Gelatin_明胶",
  "pred_zh": "明胶（伪造）",
  "conf": 0.9582,
  "topk": [
    {"label": "Gelatin_明胶", "name_zh": "明胶（伪造）", "prob": 0.9582},
    {"label": "EcoFlex_硅橡胶", "name_zh": "硅橡胶（伪造）", "prob": 0.0102}
  ],
  "gradcam": {
    "available": true,
    "liveness": {"label": "伪造指模", "gray": "data:image/png;base64,…",
                  "heat": "data:image/png;base64,…", "overlay": "data:image/png;base64,…"},
    "material": {"label": "明胶（伪造）", "gray": "…", "heat": "…", "overlay": "…"}
  },
  "latency_ms": 42.1,
  "mode": "cascade",
  "filename": "Gelatin_明胶.jpg",
  "size": [312, 372]
}
```

扁平模式返回结构相同，但没有 `stage1` / `materials` 字段，`pred` 是 8 类之一；
判为真人时 `gradcam.material` 为 `null`（只需要一级解释）。

## 设计要点

1. **模型只加载一次**：首次请求时懒加载并常驻显存（实测 1.1–1.3 s），
   `before_request` 触发，避免每请求重复加载。
2. **预处理与训练严格一致**：从 checkpoint 的 `aug_mode` 读取（`finger` → `Resize((224,224))`），
   杜绝「训练用方形缩放、推理用中心裁剪」这种会让精度静默掉 3 个点的事故。
3. **Grad-CAM 与判定同源**：复用判定的同一次前向，勾住 backbone 末层卷积特征，
   判定类别即解释类别，不做二次推理（263–295 ms/张，`FP_CAM=0` 可关闭）。
4. **一把锁串行化推理**：Flask 多线程环境下用 `threading.Lock()` 包住推理与热力图，
   避免并发请求同时建图导致 4 GB 显存溢出。
5. **推理在 `torch.inference_mode()` 下执行**；类别顺序只信 checkpoint 的 `classes` 字段；
   上传限制 10 MB、超 1600 px 等比缩小。

## 自测

```bash
curl http://127.0.0.1:8000/health
curl -X POST -F "file=@data/demo/Live_真人活体.jpg" http://127.0.0.1:8000/api/predict
python tests/test_smoke.py        # 含 Flask 路由与 Grad-CAM 形状自检
```

> Windows PowerShell 5.1 没有 `Invoke-RestMethod -Form`，请用 `curl.exe`。
