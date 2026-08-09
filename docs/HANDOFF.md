# 项目交接文档（HANDOFF）

> 用途：随时接续开发的"当前状态 + 下一步"速查。
> 详细踩坑过程见 `docs/DEVLOG.md`，整体设计见 `docs/ARCHITECTURE.md`。
> 最后更新：Day7 DPO v2 重训成功（合规 8/8=100%），compose 已切 dpo-final；仅剩 Docker 真机验证。

## 一句话进度

Day1-7 核心全部完成。Day5 DPO v2 重训成功（负例多样化 + beta 0.3 + 1epoch），
合规率 8/8=100%（≥ SFT 10/10），延迟 P50 2356ms / 21 tok·s⁻¹，已正式采用。
docker-compose 已切换至 dpo-final adapter。
唯一缺口：Docker + GPU 真机端到端级联验证（本环境无 Docker）。

## 进度表

| Day | 任务 | 状态 | 关键产出 |
|---|---|---|---|
| 1 | YOLO11n 检测 baseline | ✅ 完成 | mAP@0.5=0.7541 |
| 2 | Network Slimming 剪枝 + 微调 | ✅ 完成 | params↓59% MACs↓63%, mAP@0.5=0.7164 |
| 3 | ONNX → TensorRT FP16 | ✅ 完成 | engine 6.28MB, GPU吞吐~1333FPS(B=16) |
| 4 | LoRA SFT (Qwen3-VL-8B) | ✅ 完成 | loss 2.36→0.015, val 6/6 合规JSON, adapter 167MB |
| 5 | DPO 偏好对齐 | ✅ 完成 | v2 重训成功: 合规8/8=100%, margin~22, 延迟正常 |
| 6 | 真实客户端 + Docker | 🔄 代码就绪待真机 | 客户端/镜像依赖/鉴权/限流/adapter导出/compose 全就绪, Docker 真机待验 |
| 7 | 压测 + 收尾 | 🔄 部分实测 | 网关压测 QPS~2200/P99 0.62ms(MOCK); VLM延迟实测 2.3s/21.6tok·s⁻¹(SFT) |

## 关键产物清单

| 产物 | 路径 | 说明 |
|---|---|---|
| baseline 权重 | `runs/detect/perception/runs/baseline-3/weights/best.pt` | 2.59M params |
| 剪枝微调权重 | `perception/runs/pruned/finetuned_best.pt` | 1.05M params, 训练用 |
| 剪枝后 ONNX | `perception/runs/pruned/finetuned_best.onnx` | nms=False, FP32, 动态batch |
| TRT engine | `model_repository/yolo_trt/1/model.plan` | FP16, 6.28MB, batch 1/8/16 |
| baseline 对比 engine | `runs/cmp/baseline.plan` | 8.99MB, 用于剪枝加速对比 |
| SFT 数据 | `cognition/data/sft.jsonl` | 480 条, 六类各 80, 已校验 |
| Qwen3-VL-8B | `/root/autodl-tmp/models/modelscope/Qwen/Qwen3-VL-8B-Instruct` | 17GB, 已下完 |
| swift 启动垫片 | `cognition/_swift_launcher.py` | 补 torch 2.3 兼容 |

## 已完成成果速览

### Day1 检测 baseline
- YOLO11n + NEU-DET（6 类钢材缺陷），mAP@0.5=0.7541、mAP@0.5:0.95=0.4105。
- 弱类：crazing 0.516、rolled-in_scale 0.603。

### Day2 剪枝
- torch-pruning BNScaleImportance（Network Slimming），prune_ratio=0.5。
- params 2.59M→1.05M（-59.3%），MACs 3.19G→1.17G（-63.2%）。
- 微调后 mAP@0.5=0.7164（-3.77pt，相对 -5%）。
- 易检类无损微升，难类（scratches -11.8pt）掉得多。

### Day3 TensorRT
- engine FP16 6.28MB，动态 batch（profile 1/8/16）。
- 延迟（B=1）：TRT FP16 1.26ms vs PyTorch FP32 14.9ms，~11.8×。
- 全量 FPS（360 图，GPU 计算管线，推理+GPU-NMS）：B=16 达 ~1333 FPS；
  含 CPU 前处理 ~200+ FPS。
- 剪枝 vs 未剪枝（同 TRT 后端）：大 batch 才显现，B=16 剪枝额外 +24% 吞吐。

### Day4 SFT（已完成）
- SFT 数据 480 条（六类均衡，分层采样），规则模板生成质检报告 JSON。
- LoRA rank16/alpha32、freeze_vit、bf16、3 epoch，379s 完成。
- loss 2.36→0.015，token_acc 71%→99%；val 集 6/6 输出合规 JSON。
- adapter -> `adapters/sft/v0-*/checkpoint-180`（167MB）。

### Day5 DPO（✅ v2 重训成功）
- v1：300 对单一负例、beta=0.1、2epoch → reward margin 飙到 29（过优化信号）。
- v1 实测翻车：合规率仅 4/10，退化成单词/啰嗦，反不如 SFT 的 10/10。
- **v2 修复重训（2026-06-16）**：负例 6 模式均衡 + beta 0.3 + 1epoch + lr 3e-5。
  - 训练 38 步 / 130s，reward margin ~22，accuracy 1.0，loss→0。
  - **复测合规率 8/8 = 100%**，全部输出完整合规 JSON（5 字段齐全）。
  - 延迟正常：P50 2356ms、21 tok/s，无退化。
- **部署已切换至 dpo-final**（docker-compose.yml 已更新）。
- 旧产物保留 `adapters/dpo-v1-overfit` 作对照。

### Day6 客户端实现（已完成代码，待容器验证）
- `gateway/detection_postproc.py`：letterbox + raw[10,8400] 解码 + NMS，
  已与 ultralytics 官方输出逐框比对一致。
- `DetectorClient._triton`：惰性 import tritonclient，前处理→推理→后处理→BBox。
- `VLMClient._vllm` / `followup`：接 vLLM OpenAI 兼容接口，强制 JSON 解析。
- 限流/超时/批量并发 + API Key 鉴权已落地，测试 30/30 全绿。

### Day7 实测（不依赖 Docker 部分）
- 网关压测（MOCK, httpx）：QPS~2200、P99 0.62ms。
- VLM 延迟（SFT adapter, transformers 直推 bf16/B1/greedy）：
  端到端 2.3s、21.6 tok/s、峰值显存 17.9GB。注：vLLM 服务会更快，此为下界参考。
- 真实端到端级联（检测→VLM）延迟、真实降本率：待 Docker 真机。

## 下一步（按优先级）

### ~~① DPO 重训~~ ✅ 已完成（2026-06-16）
- v2 重训成功：beta=0.3, 1epoch, 负例6模式均衡, margin~22, 合规率 8/8=100%。
- adapter 已导出到 `adapters/dpo-final`，docker-compose 已切换到 dpo-final。

### ① Day6 容器化端到端验证（当前最高优先级）
- docker-compose 已写好（triton + vllm + gateway + redis），本环境无 Docker。
  需在有 Docker + NVIDIA Container Toolkit 的机器上验证。
- vLLM 挂 LoRA 已切换为 `qc=/adapters/dpo-final`。
- config.pbtxt 输出已对齐 `output0=[10,8400]`。
- 客户端代码已就绪，容器内只需装 tritonclient[http] 即可联通。

### ② Day7 收尾
- bench_detector.py 的 TRT 计时分支待补（Day3 已有可复用代码）。
- 真实端到端级联延迟 + 真实降本率：待真机（含 CPU 前处理后检测吞吐会降）。
- 可选 GRPO（`cognition/train_grpo.sh`，照搬 Day4/5 launcher 修法）。

## 环境 & 已知坑位备忘

### 版本
- torch 2.3.0+cu121、tensorrt 10.6.0、ultralytics 8.4.67、ms-swift 4.3.0、
  transformers 4.57.1（已升级，支持 qwen3_vl）、tokenizers 0.22.2、
  qwen_vl_utils 0.0.14、decord 0.6.0、tensorboard 2.20.0、
  onnx 1.21、onnxruntime-gpu 1.26。
- GPU：vGPU 32GB（共享，注意他人进程 `eval.run_risk_eval` 间歇占 ~17.5GB）。
- 磁盘：`/root/autodl-tmp` 50G，剩 ~14G。

### 已踩坑（详见 DEVLOG）
1. **torch-pruning 不支持 YOLO11 C2f/C3k2 的 chunk-concat** → 把 cv1 加入
   ignored_layers 绕开（1.4/1.6 都有此坑）。
2. **ultralytics train() 会重建剪枝结构** → 直接驱动 DetectionTrainer 注入 nn.Module。
3. **离线 AMP 自检下载失败** → finetune 设 amp=False。
4. **端到端 NMS 子图在 TRT FP16 下编译失败** → nms=False 导出 raw 输出，NMS 移客户端。
5. **pip 装的 tensorrt 无 trtexec** → 用 Python API（`build_engine.py`）构建。
6. **ms-swift 4.3.0 需 torch≥2.4 的 init_device_mesh** → launcher 打 shim，不升 torch。
7. **ms-swift 4.3.0 参数改名**：train_type → tuner_type。
8. **qwen3_vl 需 transformers≥4.57** → 升 4.57.1（4.46.3 不识别架构）。同时补
   `qwen_vl_utils≥0.0.14`、`decord`。ultralytics 顶层不 import transformers，感知层无碍。
9. **swift 4.3.0 callback import torch≥2.4 的 FSDPModule(FSDP2)** → launcher 再补
   占位类 shim（单卡 LoRA 不走 FSDP2，isinstance 恒 False）。
10. **tensorboard 2.16 不兼容 numpy 2.x**（`np.string_` 已删）→ 升 tensorboard 2.20。
11. **swift 4.3.0 DPO 数据格式**：`messages` 含完整对话（末条 assistant=chosen）+
    `rejected_response` 字段；非 `chosen`/`rejected` 平级写法。
12. **推理加载整模型用 device_map="auto"**（非 "cuda"），溢出自动 offload，避免加载期 OOM。

### 常用命令
```bash
# 重建 TRT engine（换 GPU/TRT 版本后必须）
python perception/export_onnx.py --weights perception/runs/pruned/finetuned_best.pt
bash perception/build_trt.sh perception/runs/pruned/finetuned_best.onnx

# 重新生成 SFT 数据
python cognition/make_sft_data.py --limit 480

# 查 GPU 占用进程
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
```



