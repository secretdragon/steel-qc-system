# 简历描述 · 钢材表面缺陷质检多模态级联系统（通用版）

> 三个版本按面试场合取用：精简版（一页简历）、标准版（项目经历主体）、详细版（深度技术面试自述）。
> 所有数字均来自本项目实测，未注水。使用前请按个人实际情况核对口径。

---

## 版本一：精简版（适合一页简历，3-4 行）

**工业钢材表面缺陷质检多模态级联系统（个人项目）**

设计并实现“轻量检测器高频感知 + 大模型语义认知”的级联质检系统：YOLOv11n 经
Network Slimming 结构化剪枝（参数↓59%、MACs↓63%）后导出 TensorRT FP16，单图推理
1.19ms / 844 FPS；对 Qwen3-VL-8B 做 LoRA SFT + DPO 偏好对齐，质检报告 JSON 合规率
100%；FastAPI 异步网关做级联触发，仅高置信缺陷上送大模型，实测降本 17-42%，网关编排
吞吐 QPS 2065 / P99 0.65ms。全链路 Docker Compose（Triton + vLLM + Redis）编排。

---

## 版本二：标准版（项目经历主体，推荐）

**钢材表面缺陷质检多模态级联系统**  ·  个人项目  ·  Python / PyTorch / TensorRT / vLLM

**项目背景**

工业质检场景中，单纯用检测模型只能定位缺陷却无法给出判级与处置建议，而对每张图都调用
多模态大模型成本极高。本项目设计“感知-认知”两级级联架构：轻量检测器做高频初筛，只有
命中条件的缺陷才触发大模型做语义判级与质检报告生成，在保证质检质量的同时大幅降低 GPU
成本。

**技术栈**

YOLOv11n · Network Slimming 剪枝 · ONNX · TensorRT FP16 · Triton · Qwen3-VL-8B ·
ms-swift LoRA SFT · DPO · vLLM · FastAPI · Redis · Docker Compose · pytest / locust

**核心工作与成果**

- 感知层：基于 NEU-DET 六类缺陷训练 YOLOv11n 检测 baseline（mAP@0.5=0.754），用
  torch-pruning 的 BNScaleImportance 做 Network Slimming 结构化剪枝，参数量
  2.59M→1.05M（↓59%）、MACs 3.19G→1.17G（↓63%），微调后 mAP@0.5=0.716（仅降 3.8pt）。
- 推理加速：剪枝模型导出 ONNX（raw 输出、NMS 移至客户端）后构建 TensorRT FP16 engine
  （6.3MB），单图纯推理延迟 1.19ms / 844 FPS，相对 PyTorch 4.75× 加速；部署至 Triton
  Inference Server。
- 认知层：用 ms-swift 对 Qwen3-VL-8B 做 LoRA SFT（rank16/alpha32，loss 2.36→0.015），
  再用 DPO 做偏好对齐，质检报告 JSON 合规率 100%（5 字段齐全、判级合法、可解析）。
- 服务编排：FastAPI 异步网关实现级联触发逻辑（置信度阈值 + 类别过滤），高置信缺陷才
  上送大模型，实测降本 17-42%；内置 VLM 并发闸门（信号量限流）、超时熔断、API Key 鉴权、
  批量隔离等生产保护机制。
- 部署与验证：全链路 Docker Compose 编排（Triton + vLLM + Redis + Gateway）；设计 MOCK
  桩模式与本地直推模式，使系统在无 GPU/无 Docker 环境也能验证编排逻辑；pytest 功能测试
  30/30 通过，端到端集成测试合规率 5/5，网关压测 QPS 2065 / P99 0.65ms。

---

## 版本三：详细版（用于深度技术面试自述 / 项目文档）

### 一、项目概述

设计并独立实现一套面向工业产线的钢材表面缺陷质检系统，采用**多模态级联架构**：用轻量
目标检测器（YOLOv11n）做高频、低成本的缺陷感知，用多模态大模型（Qwen3-VL-8B）做语义
认知（缺陷判级 + 结构化质检报告生成）。两级之间通过**级联触发机制**衔接——只有检测器
命中高置信缺陷的图像才上送大模型，从而在保证质检质量的前提下显著降低昂贵的大模型 GPU
推理成本。全链路支持 Docker Compose 高并发部署。

数据集：NEU-DET 钢材表面缺陷数据集（crazing、inclusion、patches、pitted_surface、
rolled-in_scale、scratches 六类）。

### 二、技术架构（三层）

1. **感知层**：YOLOv11n → Network Slimming 结构化剪枝 → ONNX → TensorRT FP16 → Triton
2. **认知层**：Qwen3-VL-8B-Instruct → LoRA SFT → DPO 偏好对齐 → vLLM（OpenAI 兼容服务）
3. **服务层**：FastAPI 异步网关（级联编排 + 限流熔断 + 鉴权）+ Redis

### 三、关键技术点与解决的难题

**1. 检测模型剪枝压缩**

- 用 torch-pruning 的 BNScaleImportance（Network Slimming，基于 BN 缩放因子的通道
  重要性）做结构化剪枝，prune_ratio=0.5。
- 踩坑：torch-pruning 不支持 YOLO11 的 C2f/C3k2 模块的 chunk-concat 结构，通过将 cv1
  加入 ignored_layers 绕开；ultralytics 的 train() 会重建剪枝后的网络结构，改为直接
  驱动 DetectionTrainer 注入剪枝后的 nn.Module 微调。
- 成果：参数 2.59M→1.05M（↓59.3%）、MACs 3.19G→1.17G（↓63.2%），微调后 mAP@0.5 仅从
  0.754 降至 0.716。

**2. TensorRT 推理优化**

- 导出 ONNX 时设 nms=False 输出 raw 张量 [1,10,8400]，将 letterbox 前处理与解码 + NMS
  后处理迁移到客户端纯函数实现——因为端到端 NMS 子图在 TRT FP16 下编译失败。
- 用 onnxruntime 跑 val 图与 ultralytics 官方 predict 逐框比对，验证前后处理迁移完全
  一致（类别/置信度/坐标）。
- 成果：TRT FP16 engine 6.3MB，单图纯推理 1.19ms / 844 FPS，相对 PyTorch 4.75×
  （端到端口径）。

**3. 大模型微调对齐**

- LoRA SFT：基于规则模板生成 480 条质检报告 JSON 训练数据（六类均衡），ms-swift
  rank16/alpha32、freeze ViT、bf16、3 epoch；loss 2.36→0.015、token_acc 71%→99%。
- DPO 偏好对齐：这里走了弯路也是亮点——v1 用单一负例 + beta=0.1 + 2epoch 导致**过优化**，
  reward margin 飙到 29 但实测合规率反降到 4/10（退化成单词截断/啰嗦）。诊断后 v2 改用
  6 种负例模式均衡（啰嗦/缺字段/单词截断/纯文本/判级非法/JSON 损坏）+ beta=0.3 +
  1epoch + lr 3e-5，合规率恢复到 100%。
- 建立“训完必复测合规率、不达标则回退 SFT adapter”的流程纪律。
- 踩坑：ms-swift 4.3.0 依赖 torch≥2.4 的 init_device_mesh / FSDP2，通过给老版本 torch
  2.3 打 shim 垫片绕开，避免升级 torch 引发连锁兼容问题；qwen3_vl 架构需 transformers≥4.57。

**4. 级联触发与服务编排**

- 级联逻辑：检测结果按置信度阈值（0.35）+ 关注类别过滤决定是否上送大模型，选最高置信
  框作为 ROI 上下文构建 prompt 引导大模型聚焦并强制 JSON 输出。
- 生产保护机制：VLM 并发闸门（asyncio.Semaphore 限流，满则快速返回 429 而非排队压垮
  GPU）、推理超时熔断（504）、API Key 鉴权（compare_digest 防时序侧信道）、批量端点
  单图异常隔离。
- 工程巧思：设计 MOCK 桩模式（QC_MOCK）和本地直推模式（QC_LOCAL，TRT Python API +
  transformers 直推），使系统在无 GPU、无 Docker 的 CI/本地环境也能验证编排逻辑正确性。

### 四、量化成果

| 维度 | 指标 |
|---|---|
| 检测精度 | mAP@0.5=0.754（baseline）/ 0.716（剪枝后） |
| 模型压缩 | 参数 ↓59%、MACs ↓63% |
| 检测推理 | TRT FP16 1.19ms / 844 FPS，4.75× 加速 |
| 大模型对齐 | 质检报告 JSON 合规率 100% |
| 大模型延迟 | 单请求 ~2.1s / 21 tok·s⁻¹（直推下界） |
| 网关吞吐 | QPS 2065 / P99 0.65ms（编排层） |
| 级联降本 | 17-42%（取决于缺陷分布），降本路径延迟仅 13ms |
| 测试覆盖 | pytest 30/30、端到端合规 5/5、限流压测零崩溃 |

### 五、可在面试中展开的亮点

- **成本意识的架构设计**：级联触发把“对每张图都调大模型”的成本砍掉 17-42%，这是工程
  价值最直接的体现。
- **DPO 过优化的诊断与修复**：能讲清楚 reward hacking 现象、如何通过负例多样化和超参
  收紧解决，体现对 RLHF/偏好对齐的真实理解。
- **大量真实踩坑**：剪枝结构兼容、TRT 算子编译、框架版本依赖冲突等，体现工程落地能力
  而非只会调 API。
- **可验证性设计**：MOCK / 本地直推 / Docker 三种形态，体现对 CI 与分级测试的工程素养。

---

## 使用提醒（口径诚实性）

- **“个人项目”的定位**：如果这是学习/作品集项目，建议如实标注，不要写成生产落地项目。
  mAP=0.716、合规率基于小样本验证集这类数字在深挖时要能讲清楚口径。
- **降本率 17-42% 的口径**：这是按 val 图分布实测的，实际产线降本率取决于真实缺陷出现
  频率，面试被追问时要说明。
- **VLM 延迟 2.1s** 是 transformers 直推的下界，vLLM 生产形态会更快——简历里可以不强调
  这个数字，因为它不是亮点。
- **Docker 端到端**目前是本地直推等价验证 + 配置就绪，还没在真实 Docker 环境跑过。如果
  面试官问“部署过吗”，建议如实说“compose 已编排、本地直推验证了业务逻辑，容器形态待真机”。
