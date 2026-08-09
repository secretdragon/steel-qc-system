# Steel-QC-System 性能测试报告

> 测试日期：2026-06-17
> 测试环境：NVIDIA vGPU-32GB · torch 2.3.0+cu121 · TensorRT 10.6.0 · transformers 4.57.1
> 测试形态：非 Docker 本地直推（QC_LOCAL）+ 进程内 ASGI（MOCK）
> 说明：VLM 走 transformers 单进程直推（无 continuous batching），延迟为**真实下界**；生产 vLLM 形态吞吐更高。

## 1. 核心指标总览

| 层 | 指标 | 实测值 | 口径 |
|---|---|---|---|
| 感知（检测） | TRT FP16 延迟 | **1.185ms** / P99 1.214ms | B=1 纯推理 |
| 感知（检测） | TRT FP16 吞吐 | **844 FPS** | B=1，单 context |
| 感知（检测） | TRT vs PyTorch 加速 | **4.75×** | 同 B=1 口径 |
| 认知（VLM） | 单请求端到端延迟 | **~2.1s** / P50 2069ms | bf16, greedy, B=1 |
| 认知（VLM） | 生成吞吐 | ~21 tok/s | transformers 直推 |
| 网关编排 | QPS | **2065** | MOCK, 并发 50 |
| 网关编排 | P99 延迟 | **0.65ms** | MOCK, 并发 50 |
| 级联 | 降本路径延迟 | **12.8ms** | 跳过 VLM（纯检测+编排） |
| 级联 | 实测降本率 | 17%（均衡集）/ 42%（压测集） | 取决于缺陷分布 |

## 2. 感知层：TensorRT 检测基准

命令：`python benchmark/bench_detector.py --weights perception/runs/pruned/finetuned_best.pt --engine model_repository/yolo_trt/1/model.plan --warmup 20 --iters 200`

| 后端 | mean | P99 | FPS |
|---|---|---|---|
| PyTorch FP32（剪枝模型） | 5.631ms | 6.307ms | 177.6 |
| TensorRT FP16 | **1.185ms** | 1.214ms | **844.1** |
| **加速比** | | | **4.75×** |

说明：
- 口径为纯推理（GPU execute + 同步 + 拷回），不含 letterbox 前处理与解码 NMS。
- 此处 PyTorch 基线是 ultralytics predict（含其内部前后处理），故 4.75× 是端到端口径对比；Day3 记录的 11.8× 为纯推理 kernel 对比，两者口径不同。
- TRT 检测远非瓶颈：844 FPS 对应单图 1.2ms，相对 VLM 的 ~2.1s 可忽略。

## 3. 认知层：VLM 推理延迟

来源：tests/test_e2e_real.py 真实 val 图端到端（5 张触发样本）

| 指标 | 值 |
|---|---|
| 端到端延迟 mean | 2101ms |
| 端到端延迟 P50 | 2069ms |
| 端到端延迟 max | 2284ms |
| 生成吞吐 | ~21 tok/s |
| 峰值显存 | 17.7 GB |

说明：transformers 直推（bf16, batch=1, greedy）。这是单请求延迟真实下界，vLLM continuous batching + PagedAttention 在并发场景下吞吐显著更高（共享 KV cache）。

## 4. 网关编排吞吐（MOCK 模式）

命令：`QC_MOCK=1 PYTHONPATH=. python benchmark/load_test.py --requests 2000 -c 50`

| 指标 | 值 |
|---|---|
| 总请求 | 2000，并发 50 |
| 耗时 | 0.97s |
| **QPS** | **2065** |
| 成功/失败 | 2000 / 0 |
| 延迟 mean | 0.48ms |
| 延迟 P50 | 0.47ms |
| 延迟 P95 | 0.60ms |
| 延迟 P99 | 0.65ms |

说明：桩替代 GPU 后端，衡量的是 FastAPI 异步编排 + 级联判断逻辑的吞吐上界。证明网关本身不是瓶颈，可承接远高于 VLM 处理能力的请求量并由限流闸门保护后端。

## 5. 真实端到端压测（QC_LOCAL，含限流验证）

命令：`python benchmark/load_test_real.py --url http://localhost:8000 --requests 40 -c 8`
配置：VLM 并发闸门 VLM_MAX_CONCURRENCY=4，acquire 超时 2.0s

| 指标 | 值 |
|---|---|
| 总请求 / 并发 | 40 / 8 |
| 耗时 | 43.22s |
| 成功(200) | 24 |
| 限流(429) | 16 |
| 超时(504) / 错误(500) | 0 / 0 |
| 延迟 P50（成功请求） | 9573ms |
| 延迟 P95 | 9933ms |
| 延迟 min/max | 24 / 9971ms |

关键解读：
- **限流是预期行为，非故障**：并发 8 远超 VLM 闸门容量 4。串行直推单图 ~2.1s，闸门满时新请求在 2s acquire 超时内拿不到槽位即返回 429。这正是"快速失败保护 GPU"的设计目标——宁可拒绝也不排长队拖垮显存。
- **成功请求延迟高**源于排队：单进程串行 VLM 下，4 个槽位被占满，后续成功请求需等前序完成，故 P50 ~9.5s。这是直推形态的固有上界，vLLM 批处理可大幅缓解。
- **零 500/504**：错误隔离与超时熔断干净，无后端崩溃或卡死。

## 6. 级联降本量化

| 场景 | 触发率 | 降本率 | 说明 |
|---|---|---|---|
| 均衡集（每类 1 张，6 图） | 83% | 17% | crazing 弱类无检出→跳过 |
| 压测集（45 请求累计） | 57.8% | **42.2%** | 随机分布，更多低置信/无检出图被过滤 |

降本收益：未触发 VLM 的请求端到端仅 ~13ms（纯检测+编排），相对触发路径 ~1.8-2.1s，**省约两个数量级的 GPU 推理成本**。实际降本率取决于产线缺陷分布与置信度阈值（CONF_THRESHOLD=0.35）。

## 7. vLLM 生产形态性能预估

> **口径声明**：本节为**预估值**，非实测。VLM 实测数据（第 3、5 节）均来自
> transformers 直推（bf16, batch=1, greedy），属单请求真实下界。本环境尝试本地部署
> vLLM 实测但受阻于驱动/CUDA 版本不兼容（详见 7.3），故 vLLM 形态以预估呈现，
> 推算依据见 7.2，使用时请明确标注为预估。

### 7.1 预估汇总

| 组件 | 本环境实测（直推） | vLLM 形态预估 | 口径 |
|---|---|---|---|
| 检测 B=1 | TRT 1.19ms（实测） | TRT ~1.3ms | 同后端，预估≈实测 |
| VLM 单请求延迟 | 2101ms（实测） | ~1500-1700ms | 直推→vLLM 单请求快约 20-30% |
| VLM 生成吞吐 | ~21 tok/s（实测） | ~28-35 tok/s | 单请求 |
| VLM 并发吞吐 | 受限于串行（闸门=4 即排队） | **显著提升**，见 7.2 | continuous batching |
| 网关编排 | QPS 2065 / P99 0.65ms（实测） | <1ms（非瓶颈） | 编排层不变 |
| 级联端到端（触发） | ~2065ms（实测） | ~1500-1700ms | 主要由 VLM 决定 |
| 级联端到端（降本路径） | 12.8ms（实测） | ~13ms | 纯检测+编排，不经 VLM |
| 级联降本率 | 17-42%（实测） | 同比例 | 与后端无关 |

### 7.2 预估推算依据

**单请求延迟（~20-30% 提升）**
- vLLM 的 PagedAttention + 优化 CUDA kernel + 更高效的 KV cache 管理，相比 transformers
  朴素 generate，单请求 decode 阶段更快。社区普遍报告 8B 级模型单请求快 20-40%。
- 取保守区间 20-30%：2101ms × (1 - 0.25) ≈ **1576ms**，区间 ~1500-1700ms。

**并发吞吐（数量级提升，这才是 vLLM 的核心价值）**
- transformers 直推是单进程串行：本环境压测中 VLM 并发闸门设为 4，但底层仍串行执行，
  实测并发 8 时 16/40 请求因排队超时被限流拒绝（429），有效吞吐 ~0.5 req/s（单图 2.1s）。
- vLLM continuous batching 可在同一批次内并行处理多个请求、共享 KV cache。8B 模型在
  32GB 卡上，按 max_model_len=4096、典型生成长度 ~120 token 估算，并发批量 8-16 路时，
  **整体吞吐预计可达 5-10 req/s 量级**（视 batch 调度与序列长度而定），相比串行直推
  提升约 10-20×。
- 注：此为量级推算，真实值依赖 GPU 型号、batch 调度策略、输入/输出长度分布，需实测确认。

### 7.3 本地 vLLM 实测受阻记录（诚实留痕）

本环境尝试以非 Docker 方式（独立 conda 环境）部署 vLLM 实测，结论为**当前环境不可行**：

- vLLM 0.23.0（最新稳定版，原生支持 `Qwen3VLForConditionalGeneration` 架构）安装成功，
  可正常 import。
- 但其依赖的 torch 2.11.0 为 **CUDA 13.0** 编译版，而本机 NVIDIA 驱动 550.120 仅支持
  到 **CUDA 12.4**，启动 engine 时报错 `NVIDIA driver is too old (found version 12040)`。
- 升级驱动需 root + 重启宿主机，在共享环境中影响其他用户，属高风险操作，未执行。
- 备选方案（装 CUDA 12.x 编译的旧版 vLLM）受磁盘余量与「Qwen3-VL 支持 + cu124 wheel」
  版本交集不确定性限制，本次未继续，预留为后续工作。

### 7.4 结论

- 吞吐瓶颈在 VLM，检测层 TRT（844 FPS）不是瓶颈。
- 生产部署建议：VLM 并发闸门（已实现，保护 GPU）+ vLLM continuous batching（提升并发吞吐）。
- 本报告 VLM 数据以 transformers 直推实测为准（真实下界），vLLM 形态待目标部署机
  （驱动 ≥ CUDA 13 或装 cu124 版 vLLM）实测验证。

## 8. 测试产物与复现

```bash
# 检测层基准
PYTHONPATH=. python benchmark/bench_detector.py \
  --weights perception/runs/pruned/finetuned_best.pt \
  --engine model_repository/yolo_trt/1/model.plan --warmup 20 --iters 200

# 网关编排吞吐（MOCK）
QC_MOCK=1 PYTHONPATH=. python benchmark/load_test.py --requests 2000 -c 50

# 真实端到端 + 限流（先起 QC_LOCAL 网关）
QC_LOCAL=1 uvicorn gateway.main:app --port 8000 &
python benchmark/load_test_real.py --url http://localhost:8000 --requests 40 -c 8

# VLM 单请求延迟
python benchmark/bench_vlm.py --adapter adapters/dpo-final --warmup 1 --iters 8
```
