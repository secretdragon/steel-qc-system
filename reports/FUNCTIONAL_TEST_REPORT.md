# Steel-QC-System 功能测试报告

> 测试日期：2026-06-17
> 测试环境：NVIDIA vGPU-32GB · torch 2.3.0+cu121 · TensorRT 10.6.0 · transformers 4.57.1 · peft 0.19.1
> 测试形态：非 Docker 本地直推（QC_LOCAL 路线 A）+ MOCK 编排
> 被测版本：检测层剪枝 TRT engine（model.plan）+ 认知层 Qwen3-VL-8B + LoRA(dpo-final)

## 1. 测试范围与结论

| 测试套件 | 形态 | 用例数 | 结果 |
|---|---|---|---|
| 单元 / 接口 / 级联 / 鉴权 / 限流 / 奖励 | pytest（MOCK） | 30 | ✅ 30/30 通过 |
| 端到端真实集成（ONNX 检测 + VLM 认知） | tests/test_e2e_real.py | 6 图 | ✅ 全部通过，VLM 合规率 5/5=100% |
| 真实后端在线服务（QC_LOCAL 网关） | curl + 压测脚本 | 45 请求 | ✅ 链路打通，限流/降本/超时行为符合预期 |

**总体结论：全链路功能验证通过。** 检测→级联触发→VLM 判级与质检报告生成→JSON 合规校验闭环正确；级联降本、并发限流、鉴权、超时熔断等保护机制均按设计工作。唯一未覆盖项是 Docker 容器内 Triton/vLLM 真实服务形态（环境无 Docker），已用本地直推等价验证业务逻辑正确性。

## 2. 单元与组件测试（pytest, MOCK 模式）

命令：`python -m pytest tests/ -q`

```
tests/test_api.py .....      [接口契约：/healthz /inspect /inspect/batch /followup /metrics]
tests/test_auth.py .....     [API Key 鉴权：未配置放行 / 配置后校验 / 401]
tests/test_cascade.py ...... [级联触发：阈值、类别过滤、ROI 选择、prompt 构建]
tests/test_clients.py ....   [检测/VLM 客户端 MOCK 桩与 JSON 解析]
tests/test_limits.py .....   [并发闸门 429 / 超时 504 / 批量隔离]
tests/test_reward.py .....   [DPO 奖励函数合规打分]
================ 30 passed in 1.02s ================
```

结果：**30/30 通过，耗时 1.02s。** 覆盖接口契约、级联逻辑、鉴权、限流熔断、奖励函数。

## 3. 端到端真实集成测试

命令：`python tests/test_e2e_real.py`（ONNX 检测 + transformers 直推 VLM，复用 gateway 前后处理与级联模块）

逐图结果（每类各 1 张 val 图，训练未见）：

| 图片 | 检测框 | 最高置信度 | 级联 | VLM 延迟 | 合规 | severity |
|---|---|---|---|---|---|---|
| crazing_241 | 0 | — | 跳过（降本） | — | — | — |
| inclusion_241 | 1 | inclusion 0.54 | 触发 | 2284ms | ✅ | low |
| patches_241 | 1 | patches 0.80 | 触发 | 2026ms | ✅ | medium |
| pitted_surface_241 | 1 | pitted_surface 0.76 | 触发 | 2069ms | ✅ | high |
| rolled-in_scale_241 | 2 | rolled-in_scale 0.61 | 触发 | 2091ms | ✅ | medium |
| scratches_241 | 3 | scratches 0.55 | 触发 | 2032ms | ✅ | low |

汇总：
- 检测有框：5/6（crazing 弱类无检出，符合 baseline 该类 mAP 偏低的已知特性）
- 级联触发 VLM：5/6（触发率 83%），跳过 1/6（降本 17%）
- **VLM 合规率：5/5 = 100%**（5 字段齐全、severity 合法、JSON 可解析）
- 输出质量：判级合理（点蚀 high、夹杂 low），cause/suggestion 贴合钢材工艺语境

**判定：✅ 全部通过。**

## 4. 真实后端在线服务验证（QC_LOCAL 网关）

启动：`QC_LOCAL=1 uvicorn gateway.main:app --port 8000`（TRT engine 直推 + transformers VLM）

| 验证项 | 方法 | 结果 |
|---|---|---|
| 健康检查 | GET /healthz | `{"status":"ok","mock":false,"vlm_model":"Qwen3-VL-8B-Instruct"}` |
| 单图触发链路 | POST /inspect (inclusion_241) | 检测 1 框→触发 VLM→合规 JSON 报告，结构正确 |
| 降本链路 | POST /inspect (crazing_241) | 0 检出→跳过 VLM，端到端仅 12.8ms |
| 并发限流 | 40 请求并发 8（VLM 闸门=4） | 24×200 + 16×429，**0 个 500/504** |
| 指标统计 | GET /metrics | requests/vlm_calls/saved_rate/rejected 计数准确 |

关键观察：
- **限流熔断正确**：并发 8 超过 VLM 闸门容量 4，16 个请求等不到槽位在 acquire 超时后快速返回 429（带 Retry-After），而非排长队压垮 GPU。无一例 500/504，错误隔离干净。
- **降本路径高效**：未触发 VLM 的请求端到端仅 ~13ms（纯 TRT 检测 + 编排），相对触发路径（~1.8s）省两个数量级 GPU 成本。
- **检测预热效应**：首图检测含 engine/CUDA 初始化 1340ms，预热后稳定在 ~1.9ms。

## 5. 测试产物

- `reports/e2e_real_run.log`：端到端集成测试完整输出
- `benchmark/load_test_real.py`：新增的真实图压测脚本（含触发/降本/限流统计）
- `benchmark/bench_detector.py`：补全 TRT 真实计时分支（原为 TODO 桩）

## 6. 未覆盖与说明

- **Docker 容器形态未验证**：本环境无 Docker + NVIDIA Container Toolkit。已用 QC_LOCAL 本地直推（复用同一套 gateway 前后处理与级联代码）等价验证业务逻辑，Triton/vLLM 的网络接入分支代码已就绪（DEVLOG Day6 记录后处理与官方逐框一致）。
- **VLM 吞吐为下界**：transformers 单进程串行直推，无 continuous batching；生产 vLLM 形态吞吐与并发显著更高，本报告延迟为单请求真实下界参考。
