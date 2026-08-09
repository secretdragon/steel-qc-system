"""轻量并发压测：httpx + asyncio，无需 locust。

两种模式：
  1) 进程内 ASGI（默认）：直接压 gateway.main:app，无需起服务，CI/本地即可出数。
     python benchmark/load_test.py --requests 2000 --concurrency 50
  2) 远程 URL：压已起的网关（容器/远端）。
     python benchmark/load_test.py --url http://localhost:8000 --requests 2000 -c 50

产出：QPS、P50/P95/P99 延迟、失败率，以及级联降本率（/metrics）。
默认走 MOCK，衡量的是编排吞吐与级联逻辑，非真实 GPU 推理上限。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
import statistics
import time


def _img(i: int) -> bytes:
    return b"bench_%d_" % i + hashlib.sha256(str(i).encode()).digest()


async def _worker(client, n_each: int, base_idx: int, lat: list, errs: list):
    for k in range(n_each):
        i = base_idx + k
        files = {"file": (f"{i}.png", _img(i), "image/png")}
        t0 = time.perf_counter()
        try:
            r = await client.post("/inspect", files=files)
            dt = (time.perf_counter() - t0) * 1000.0
            if r.status_code == 200:
                lat.append(dt)
            else:
                errs.append(r.status_code)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))


def _pct(sorted_ms: list, p: float) -> float:
    if not sorted_ms:
        return 0.0
    idx = min(len(sorted_ms) - 1, int(len(sorted_ms) * p))
    return round(sorted_ms[idx], 2)


async def run(args):
    import httpx

    headers = {}
    if args.api_key:
        headers["X-API-Key"] = args.api_key

    if args.url:
        transport = None
        base_url = args.url
        ctx = httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30.0)
    else:
        # 进程内 ASGI：强制 MOCK，免起服务
        os.environ.setdefault("QC_MOCK", "1")
        from gateway.main import app
        transport = httpx.ASGITransport(app=app)
        ctx = httpx.AsyncClient(transport=transport, base_url="http://test",
                                headers=headers, timeout=30.0)

    lat: list = []
    errs: list = []
    n_each = args.requests // args.concurrency
    total = n_each * args.concurrency

    async with ctx as client:
        t0 = time.perf_counter()
        tasks = [
            _worker(client, n_each, w * n_each, lat, errs)
            for w in range(args.concurrency)
        ]
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

        # 级联降本率
        saved = None
        try:
            m = (await client.get("/metrics")).json()
            saved = m.get("vlm_saved_rate")
        except Exception:  # noqa: BLE001
            pass

    lat.sort()
    qps = round(total / wall, 1) if wall > 0 else 0.0
    print("\n=== 网关压测结果 ===")
    print(f"模式            : {'远程 ' + args.url if args.url else '进程内 ASGI (MOCK)'}")
    print(f"总请求          : {total}  并发: {args.concurrency}")
    print(f"耗时            : {wall:.2f}s")
    print(f"QPS             : {qps}")
    print(f"成功/失败       : {len(lat)} / {len(errs)}")
    if lat:
        print(f"延迟 mean       : {round(statistics.fmean(lat), 2)} ms")
        print(f"延迟 P50        : {_pct(lat, 0.50)} ms")
        print(f"延迟 P95        : {_pct(lat, 0.95)} ms")
        print(f"延迟 P99        : {_pct(lat, 0.99)} ms")
    if saved is not None:
        print(f"级联降本率      : {saved}  (被过滤、未调 VLM 的比例)")
    if errs:
        print(f"错误样例        : {errs[:5]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="", help="远程网关 URL；留空=进程内 ASGI")
    ap.add_argument("--requests", type=int, default=2000, help="总请求数")
    ap.add_argument("-c", "--concurrency", type=int, default=50, help="并发协程数")
    ap.add_argument("--api-key", default="", help="X-API-Key（网关配了鉴权时）")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
