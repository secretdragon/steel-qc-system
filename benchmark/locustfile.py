"""性能/并发压测：locust。

用法：
  # 1) 先起服务（MOCK 模式即可压网关与级联逻辑）
  QC_MOCK=1 uvicorn gateway.main:app --host 0.0.0.0 --port 8000
  # 2) 跑压测（无头模式，50 并发，跑 60s）
  locust -f benchmark/locustfile.py --host http://localhost:8000 \
         --headless -u 50 -r 10 -t 60s --csv=benchmark/report

产出 CSV 含 QPS、P50/P95/P99 延迟、失败率，用于简历指标与对比图。
"""
from __future__ import annotations

import hashlib
import random

from locust import HttpUser, between, task


def _img(i: int) -> bytes:
    return b"bench_%d_" % i + hashlib.sha256(str(i).encode()).digest()


class InspectUser(HttpUser):
    wait_time = between(0.0, 0.1)

    @task(5)
    def inspect_single(self):
        i = random.randint(0, 9999)
        self.client.post(
            "/inspect",
            files={"file": (f"{i}.png", _img(i), "image/png")},
            name="/inspect",
        )

    @task(1)
    def inspect_batch(self):
        files = [
            ("files", (f"{j}.png", _img(j), "image/png"))
            for j in random.sample(range(10000), 8)
        ]
        self.client.post("/inspect/batch", files=files, name="/inspect/batch")

    @task(1)
    def healthz(self):
        self.client.get("/healthz", name="/healthz")
