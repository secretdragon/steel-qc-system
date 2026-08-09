# 工业质检多模态级联系统 — 系统架构方案 v1.0

## 0. 项目定位

**一句话**：轻量检测器做高频感知（定位缺陷），LoRA+DPO 微调的 Qwen3-VL 做语义认知
（判级 + 生成质检报告），级联触发降本，全链路容器化高并发部署。

**覆盖岗位线**：模型压缩（研究）/ 推理部署（工程）/ 多模态大模型应用与对齐（算法）。

### 关键技术决策（已锁定）

| 项 | 选型 |
|---|---|
| 硬件 | 单张 RTX 4090 (24G) |
| 数据集 | NEU-DET（钢材表面缺陷，6 类，1800 张） |
| 检测模型 | YOLOv11n + Network Slimming 结构化剪枝 |
| 加速 | ONNX → TensorRT FP16/INT8 + Triton Dynamic Batching |
| 多模态模型 | Qwen3-VL-8B-Instruct（ModelScope 下载量第一） |
| 微调 | LoRA SFT → DPO 偏好对齐（可选 GRPO 可验证奖励） |
| 训练框架 | ms-swift |
| 部署引擎 | vLLM（高并发，非 llama.cpp） |
| 编排 | FastAPI 异步网关 + 级联触发 |
| 交付 | Docker Compose 多容器一键拉起 |
| 验证 | locust 压测（QPS/P99/GPU 利用率） |

---

## 1. 整体架构

```
                ┌────────────────────────────────────────┐
   HTTP 请求      →  │   API Gateway (FastAPI, async)          │
   (单张/批量)       │   请求队列 + 攒批 + 级联编排逻辑          │
                     └──────────────────┬─────────────────────┘
                                        │
              ┌─────────────────────────┴───────────────────────┐
              ▼  ① 高频感知                                       ▼  ② 按需认知
   ┌────────────────────────┐        触发     ┌────────────────────────────┐
   │ 感知层服务               │  ───命中───→    │ 认知层服务                    │
   │ Triton + TensorRT(剪枝后) │                │ vLLM + Qwen3-VL-8B            │
   │ Dynamic Batching / 多实例 │                │ +LoRA Adapter, Cont. Batch    │
   │ 输出 box+class+conf       │                │ 输出 结构化质检 JSON          │
   └───────────┬─────────────┘                └──────────────┬─────────────┘
               │                                              │
               └──────────────────┬───────────────────────────┘
                                  ▼
                     Redis(缓存/队列) + SQLite(结果落库)
                                  ▼
                  结构化 JSON 返回 / 自然语言追问接口
```

**核心设计原则**：感知层高速过滤，只有命中触发条件（置信度 / 特定类别）的请求才上送
昂贵的 VLM —— 从源头降低最贵计算的调用量，这是"提速 + 降本"的根。

---

## 2. 数据流（单次请求生命周期）

```
1. 客户端 POST 图像 → Gateway
2. Gateway 入队，异步攒批
3. 批量请求 → Triton 检测服务(Dynamic Batching) → 返回缺陷框
4. 级联判断: conf≥阈值 或 命中关注类别 ?
     ├─ 否 → 直接返回检测结果(不调 VLM)
     └─ 是 → 裁剪 ROI + 拼接检测上下文 + Prompt
5.       → vLLM(Qwen3-VL+LoRA) → 生成质检 JSON
6. 结果落库 Redis/SQLite，返回客户端
7.(可选)客户端对该结果发起自然语言追问 → vLLM 多轮
```

---

## 3. 模型训练流水线（离线，产出制品供部署加载）

### 3.1 感知层

```
NEU-DET → YOLO 格式转换
   │
   ▼ ① Baseline 训练          → yolov11n_baseline.pt  (mAP@0.5 基线)
   ▼ ② BN 层 γ 加 L1 稀疏训练
   ▼ ③ 按 γ 阈值结构化剪通道    → 剪枝率 vs mAP vs FLOPs 曲线
   ▼ ④ fine-tune 恢复精度       → yolov11n_pruned.pt
   ▼ ⑤ export ONNX(EfficientNMS 插件)
   ▼ ⑥ trtexec → TensorRT      → model.plan (FP16 / INT8+校准)
```

**关键约束**：必须结构化剪枝（通道级），非结构化稀疏在 GPU 上不真正加速。

### 3.2 认知层（微调 + 对齐）

```
① 造 SFT 数据(300-500 条多模态指令对)
   {image, instruction:"分析缺陷并输出JSON质检报告", output:{类型,位置,等级,成因,建议}}
   │
   ▼ LoRA SFT (ms-swift, rank 8-16, 冻结 ViT)  → sft_adapter
   │
② 造偏好对(200-300 对 chosen/rejected)
   │
   ▼ DPO 对齐 (ms-swift)                 → dpo_adapter (主线产物)
   │
③(可选)GRPO + 可验证奖励
   reward = JSON 可解析率 + 类别与 YOLO 一致性 + 字段完整性
   │
   ▼                                     → grpo_adapter (亮点/future work)
```

**对齐范式叙事**：SFT（学会做）→ DPO（做得符合人类偏好）→ GRPO（用可自动验证的奖励强化）。

---

## 4. 部署与容器化

### 4.1 容器编排（docker-compose，职责分离）

见根目录 `docker-compose.yml`。四个服务：`detector`(Triton+TRT)、`vlm`(vLLM+Qwen3-VL+LoRA)、
`gateway`(FastAPI 编排)、`redis`(缓存/队列)。

### 4.2 单卡 24G 显存编排（核心难点）

| 服务 | 显存预算 | 说明 |
|---|---|---|
| vLLM Qwen3-VL-8B FP16 | ~16G | 限 `--gpu-memory-utilization 0.6` 含 KV cache |
| Triton 检测(剪枝+FP16) | ~2-3G | 剪枝后很小 |
| 余量 | 缓冲 | 防 OOM |

**预案**：显存吃紧时 vLLM 换 `Qwen3-VL-8B-Instruct-FP8`（省一半），或检测层放弃 Triton
改 FastAPI 内嵌 TRT 推理。

### 4.3 GPU 访问

- 依赖 **NVIDIA Container Toolkit**，容器 `--gpus all` 访问 4090。
- 镜像优化：多阶段构建、`.dockerignore`、分层缓存。

---

## 5. 并发提速设计（部署岗核心）

| 手段 | 作用层 | 收益 |
|---|---|---|
| Triton Dynamic Batching | 检测 | 并发请求自动攒批，吞吐成倍 |
| Triton 多 instance_group | 检测 | 单卡多实例并行 |
| FastAPI async + 批量接口 | 网关 | I/O 不阻塞，攒批送推理 |
| vLLM Continuous Batching + PagedAttention | VLM | 多请求并发共享 GPU |
| 级联触发 | 全局 | 减少最贵的 VLM 调用量 |

---

## 6. 目录结构

```
steel-qc-system/
├── data/                  # NEU-DET 原始 + YOLO 格式
├── perception/            # 感知层
│   ├── train_baseline.py
│   ├── prune_slim.py      # Network Slimming
│   ├── finetune.py
│   ├── export_onnx.py
│   └── build_trt.sh
├── cognition/             # 认知层
│   ├── make_sft_data.py
│   ├── make_dpo_data.py
│   ├── train_lora_sft.sh  # ms-swift
│   ├── train_dpo.sh
│   └── train_grpo.sh      # 可选
├── model_repository/      # Triton 模型仓库(model.plan + config.pbtxt)
├── adapters/              # LoRA 权重
├── gateway/               # FastAPI 网关
│   ├── main.py
│   ├── cascade.py         # 级联触发逻辑
│   └── Dockerfile
├── tests/                 # 功能测试 (pytest)
├── benchmark/             # 性能/压测 (locust)
├── scripts/               # 一键脚本
├── docker-compose.yml
└── README.md
```

---

## 7. 一周实施计划

| Day | 任务 | 产出 |
|---|---|---|
| 1 | 环境 + NEU-DET 转换 + YOLOv11n baseline | mAP 基线、可视化 |
| 2 | Network Slimming 剪枝 + fine-tune | 压缩对比表 |
| 3 | ONNX → TensorRT FP16/INT8 | 延迟对比表 |
| 4 | 造 SFT 数据 + LoRA SFT 微调 | sft_adapter、训练曲线 |
| 5 | 造偏好对 + DPO 对齐 + vLLM 加载验证 | dpo_adapter |
| 6 | Triton/vLLM 服务 + FastAPI 级联 + Docker Compose | 一键拉起的容器栈 |
| 7 | locust 压测 + (可选)GRPO mini + README | 吞吐报告、完整项目 |

**降级预案**：剪枝/INT8/GRPO 若卡住，降级为"实验结果展示"；底线是主链路 FP16 + SFT
跑通 + Docker 起得来。

---

## 8. 简历可写指标

- 检测：mAP@0.5 ≈ 0.7+，6 类缺陷
- 剪枝：压缩 50%，参数/FLOPs ↓40%+，mAP 损失 <2%
- 加速：TRT FP16 vs PyTorch ↑3-5×，端到端 <10ms
- 微调：DPO 后 JSON 合规率/判级准确率较 base 提升 X%
- 并发：Triton Dynamic Batching 后 QPS ↑N×，P99 延迟
- 级联：VLM 调用量 ↓X%，单图成本 ↓Y%

---

## 9. 高频面试问题清单

1. 结构化 vs 非结构化剪枝，为什么用前者？
2. INT8 量化怎么校准、怎么补精度？
3. LoRA 为什么省显存？rank 怎么选？为什么冻结 ViT？
4. DPO 相比 PPO 省在哪？为什么不训 reward model？
5. 什么是可验证奖励(RLVR)？你的场景哪些 reward 可验证？
6. Triton Dynamic Batching 原理？batch size 与排队延迟怎么权衡？
7. vLLM 的 Continuous Batching / PagedAttention 为什么快？
8. 单卡上检测+VLM 怎么做显存分配？多容器共享 GPU 的坑？
9. 为什么部署选 vLLM 不选 llama.cpp？
10. 级联触发阈值怎么定？收益怎么量化？
