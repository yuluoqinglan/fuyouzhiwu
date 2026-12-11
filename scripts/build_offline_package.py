"""打包离线演示包：把 docs/site 与 tools/offline 合成一个可双击运行的 zip。

用法:
    python scripts/build_offline_package.py [--out D:\\毕设代码\\_dist]

产物:
    <out>/fingerprint-liveness-离线演示包.zip
    解压后目录结构:
        启动演示.bat / server.ps1 / 使用说明.txt / site/...
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs" / "site"
OFFLINE = ROOT / "tools" / "offline"
PKG_NAME = "fingerprint-liveness-离线演示包"


def build(out_dir: Path) -> Path:
    stage = out_dir / PKG_NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    # 1) 启动脚本与说明
    for name in ("启动演示.bat", "server.ps1", "使用说明.txt"):
        shutil.copy2(OFFLINE / name, stage / name)

    # 2) 站点内容（含 models/vendor，保证完全离线）
    shutil.copytree(SITE, stage / "site")

    # 3) 检查关键文件确实在包里
    must = [
        stage / "site" / "index.html",
        stage / "site" / "data.js",
        stage / "site" / "demo" / "index.html",
        stage / "site" / "demo" / "vendor" / "ort.min.js",
        stage / "site" / "demo" / "vendor" / "ort-wasm-simd.wasm",
        stage / "site" / "demo" / "models" / "l1.onnx",
        stage / "site" / "demo" / "models" / "l2.onnx",
    ]
    missing = [str(p.relative_to(stage)) for p in must if not p.exists()]
    if missing:
        raise SystemExit("打包失败，缺少文件：\n  " + "\n  ".join(missing))

    # 4) 压缩
    zip_path = out_dir / f"{PKG_NAME}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, Path(PKG_NAME) / p.relative_to(stage))

    size_mb = zip_path.stat().st_size / 1024 / 1024
    print(f"已生成 {zip_path}  ({size_mb:.1f} MB，{sum(1 for _ in stage.rglob('*') if _.is_file())} 个文件)")
    return zip_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\毕设代码\_dist")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    build(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
