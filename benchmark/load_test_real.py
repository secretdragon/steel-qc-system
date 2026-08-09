"""真实图并发压测：用真实 val 图压 QC_LOCAL 真后端网关。

与 load_test.py 的区别：load_test.py 用合成字节（cv2 解码失败 → 500），
仅适合 MOCK 编排压测；本脚本读真实 NEU-DET val JPG，能压真实端到端级联
（TRT 检测 + transformers VLM），量化真实端到端延迟、降本率与限流(429)行为。

用法:
  python benchmark/load_test_real.py --url http://localhost:8000 --requests 40 -c 8
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import random
import statistics
import time


def _load_images(val_glob: str, n: int) -> list[tuple[str, bytes]]:
    paths = sorted(glob.glob(val_glob))
    if not paths:
        raise SystemExit(f"无 val 图: {val_glob}")
    random.seed(0)
    random.shuffle(paths)
    out = []
    i = 0
    while len(out) < n:
        p = paths[i % len(paths)]
        with open(p, "rb") as f:
            out.append((p.split("/")[-1], f.read()))
        i += 1
    return out


async def _worker(client, jobs, lat, codes, triggered_flags):
    for name, data in jobs:
        files = {"file": (name, data, "image/jpeg")}
        t0 = time.perf_counter()
        try:
            r = await client.post("/inspect", files=files)
            dt = (time.perf_counter() - t0) * 1000.0
            codes.append(r.status_code)
            if r.status_code == 200:
                lat.append(dt)
                try:
                    triggered_flags.append(bool(r.json().get("vlm_triggered")))
                except Exception:  # noqa: BLE001
                    pass
        except Exception as e:  # noqa: BLE001
            codes.append(repr(e))


def _pct(s, p):
    if not s:
        return 0.0
    return round(s[min(len(s) - 1, int(len(s) * p))], 2)


async def run(args):
    import httpx

    headers = {}
    if args.api_key:
        headers["X-API-Key"] = args.api_key

    imgs = _load_images(args.val_glob, args.requests)
    n_each = args.requests // args.concurrency
    total = n_each * args.concurrency
    chunks = [imgs[w * n_each:(w + 1) * n_each] for w in range(args.concurrency)]

    lat, codes, trig = [], [], []
    async with httpx.AsyncClient(base_url=args.url, headers=headers,
                                 timeout=120.0) as client:
        t0 = time.perf_counter()
        await asyncio.gather(*(_worker(client, chunks[w], lat, codes, trig)
                               for w in range(args.concurrency)))
        wall = time.perf_counter() - t0
        try:
            m = (await client.get("/metrics")).json()
        except Exception:  # noqa: BLE001
            m = {}

    lat.sort()
    ok = sum(1 for c in codes if c == 200)
    n429 = sum(1 for c in codes if c == 429)
    n504 = sum(1 for c in codes if c == 504)
    n500 = sum(1 for c in codes if c == 500)
    qps = round(total / wall, 1) if wall > 0 else 0.0
    n_trig = sum(1 for t in trig if t)

    print("\n=== 真实图端到端压测结果 ===")
    print(f"模式            : 真实后端 QC_LOCAL @ {args.url}")
    print(f"总请求          : {total}  并发: {args.concurrency}")
    print(f"耗时            : {wall:.2f}s")
    print(f"QPS             : {qps}")
    print(f"成功(200)       : {ok}")
    print(f"限流(429)       : {n429}   超时(504): {n504}   错误(500): {n500}")
    if lat:
        print(f"延迟 mean       : {round(statistics.fmean(lat), 1)} ms")
        print(f"延迟 P50        : {_pct(lat, 0.50)} ms")
        print(f"延迟 P95        : {_pct(lat, 0.95)} ms")
        print(f"延迟 P99        : {_pct(lat, 0.99)} ms")
        print(f"延迟 min/max    : {round(lat[0],1)} / {round(lat[-1],1)} ms")
    if trig:
        print(f"触发 VLM        : {n_trig}/{len(trig)} ({n_trig/len(trig)*100:.0f}%)")
        print(f"降本(跳过 VLM)  : {len(trig)-n_trig}/{len(trig)} "
              f"({(len(trig)-n_trig)/len(trig)*100:.0f}%)")
    if m:
        print(f"网关 /metrics   : vlm_saved_rate={m.get('vlm_saved_rate')}, "
              f"vlm_rejected={m.get('vlm_rejected')}, "
              f"vlm_timeout={m.get('vlm_timeout')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--val-glob", default="data/neu_yolo/images/val/*.jpg")
    ap.add_argument("--requests", type=int, default=40)
    ap.add_argument("-c", "--concurrency", type=int, default=8)
    ap.add_argument("--api-key", default="")
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
