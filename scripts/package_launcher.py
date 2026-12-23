#!/usr/bin/env python3
"""打包 UAF 便携发布目录（供 uaf-ai.exe 启动器与分发更新包使用）。

用法：
    cargo build --release -p uaf-cli -p uaf-launcher
    python scripts/package_launcher.py --out dist/uaf-ai
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REQUIRED_DATA = ["scenario_uaf.json", "uaf_config.toml"]
OPTIONAL_DATA = ["distilled_apex.toml"]


def main() -> None:
    parser = argparse.ArgumentParser(description="打包 UAF 便携启动器目录")
    parser.add_argument("--target-dir", type=Path, default=Path("target/release"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("dist/uaf-ai"))
    args = parser.parse_args()

    out_dir: Path = args.out
    bin_dir = out_dir / "bin"
    data_out = out_dir / "data"
    bin_dir.mkdir(parents=True, exist_ok=True)
    data_out.mkdir(parents=True, exist_ok=True)

    launcher_src = args.target_dir / "uaf-ai.exe"
    core_src = args.target_dir / "uaf.exe"
    for src, dst in [(launcher_src, out_dir / "uaf-ai.exe"), (core_src, bin_dir / "uaf.exe")]:
        if not src.exists():
            raise FileNotFoundError(f"缺少构建产物: {src}（请先运行 cargo build --release -p uaf-cli -p uaf-launcher）")
        shutil.copy2(src, dst)

    for name in REQUIRED_DATA:
        src = args.data_dir / name
        if not src.exists():
            raise FileNotFoundError(f"缺少必需数据文件: {src}")
        shutil.copy2(src, data_out / name)

    for name in OPTIONAL_DATA:
        src = args.data_dir / name
        if src.exists():
            shutil.copy2(src, data_out / name)
        else:
            print(f"[提示] 可选文件不存在，已跳过: {src}")

    print(f"打包完成: {out_dir}")


if __name__ == "__main__":
    main()
