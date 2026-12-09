# 指纹活体检测演示系统（FastAPI）

把训练好的权重封装成 HTTP 服务：网页上传界面 + JSON 接口。这是毕业设计「系统实现」部分。

## 启动

```bash
# 在项目根目录执行
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000

# 或
python server/app.py
```

打开 <http://127.0.0.1:8000>，接口文档 <http://127.0.0.1:8000/docs>。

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
| `FP_LIVE_THRESHOLD` | `0.5` | 第一级判"真人"的概率阈值；调高更严格（减少误放行，FRR 升高） |

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 上传界面（`index.html`） |
| GET | `/health` | 模型、类别、设备、预处理模式、加载耗时 |
| GET | `/api/metrics` | 测试集指标（读取 `runs/**/eval/*.json`） |
| GET | `/api/samples` | 列出 `data/demo/` 下的演示图 |
| GET | `/api/sample/{name}` | 取某张演示图 |
| POST | `/api/predict` | 上传图片，返回活体结论 + 伪造材料 + 置信度 |

### `POST /api/predict` 示例

```bash
curl -X POST -F "file=@data/demo/Gelatin_明胶.jpg" http://127.0.0.1:8000/api/predict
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
  "materials": ["…"],
  "latency_ms": 42.1,
  "mode": "cascade",
  "filename": "Gelatin_明胶.jpg",
  "size": [312, 372]
}
```

扁平模式返回结构相同，但没有 `stage1` / `materials` 字段，`pred` 是 8 类之一。

## 设计要点

1. **模型只加载一次**：FastAPI `startup` 时载入并常驻显存，避免每请求重复加载（实测加载 1.3 s）。
2. **预处理与训练严格一致**：从 checkpoint 的 `aug_mode` 读取（`finger` → `Resize((224,224))`），
   杜绝「训练用方形缩放、推理用中心裁剪」这种会让精度静默掉 3 个点的事故。
3. **推理在 `torch.inference_mode()` 下执行**，关闭梯度以降低显存与耗时（单张 10–40 ms）。
4. **类别顺序只信 checkpoint 的 `classes` 字段**，不依赖目录字母序。
5. 上传限制 10 MB；超 1600 px 的图先等比缩小，防止解码吃内存。

## 自测

```bash
curl http://127.0.0.1:8000/health
curl -X POST -F "file=@data/demo/Live_真人活体.jpg" http://127.0.0.1:8000/api/predict
```
