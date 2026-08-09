#!/usr/bin/env bash
# 功能测试：MOCK 模式下跑通全部单测，无需 GPU/大模型。
set -euo pipefail
cd "$(dirname "$0")/.."
export QC_MOCK=1
python -m pytest tests/ "$@"
