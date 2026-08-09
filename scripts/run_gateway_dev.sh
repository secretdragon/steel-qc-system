#!/usr/bin/env bash
# 本地起网关（MOCK 模式），用于功能联调与压测验证。
set -euo pipefail
cd "$(dirname "$0")/.."
export QC_MOCK=1
uvicorn gateway.main:app --host 0.0.0.0 --port 8000 --reload
