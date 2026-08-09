# Steel-QC-System · 工业质检多模态级联系统

> 轻量检测器做高频感知（YOLOv11n + Network Slimming + TensorRT），LoRA/DPO 微调的
> Qwen3-VL-8B 做语义认知（判级 + 质检报告），级联触发降本，全链路 Docker 高并发部署。

完整设计见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

## 技术栈

| 层 | 技术 |
|---|---|
| 感知 | YOLOv11n · Network Slimming 结构化剪枝 · ONNX · TensorRT FP16/INT8 · Triton |
| 认知 | Qwen3-VL-8B-Instruct · ms-swift LoRA SFT · DPO · (可选)GRPO |
| 服务 | FastAPI 异步网关 · 级联触发 · vLLM Continuous Batching · Redis |
| 交付 | Docker Compose · NVIDIA Container Toolkit |
| 验证 | pytest 功能测试 · locust 压测 |

## 业务域切换（钢材 / 道路缝隙）

系统支持 `steel`（默认）与 `road` 两套业务域，共用级联流水线，按域切换检测类别、
Prompt 话术与 Triton 模型。

```bash
# 准备道路数据（RDD VOC 或已有 YOLO）
python scripts/prepare_road_crack.py --source voc --src data/RDD2022 --dst data/road_yolo

# 训练道路检测模型
python perception/train_baseline.py --data data/road_yolo/data.yaml --name road-baseline

# API 调用时传 domain 参数
curl -F "file=@road.jpg" "http://localhost:8000/inspect?domain=road"

# 或设置默认域
export QC_DEFAULT_DOMAIN=road
```

| 域 | 类别数 | 检测模型 | 数据目录 |
|---|---|---|---|
| `steel` | 6 类钢材缺陷 | `yolo_trt` | `data/neu_yolo` |
| `road` | 4 类路面缝隙/病害 | `yolo_trt_road` | `data/road_yolo` |

道路域需单独训练并导出 TRT engine 到 `model_repository/yolo_trt_road/1/model.plan`。
认知层 SFT/DPO 用 `--domain road` 生成：`cognition/data/sft_road.jsonl`。

## 快速开始

```bash
# 0. 装依赖
pip install -r requirements.txt

# 1. 准备数据：下载 NEU-DET 到 data/NEU-DET 后转 YOLO 格式
python scripts/prepare_neu_det.py --src data/NEU-DET --dst data/neu_yolo

# 2. 训练检测 baseline
python perception/train_baseline.py --data data/neu_yolo/data.yaml

# 3. 剪枝 + fine-tune
python perception/prune_slim.py --weights runs/detect/perception/runs/baseline-3/weights/best.pt
python perception/finetune.py   --weights perception/runs/pruned/pruned.pt

# 4. 导出 ONNX(raw,无NMS) + 构建 FP16 TensorRT engine
python perception/export_onnx.py --weights perception/runs/pruned/finetuned_best.pt
bash   perception/build_trt.sh   perception/runs/pruned/finetuned_best.onnx

# 5. 微调认知层（需先下载 Qwen3-VL-8B-Instruct）
python cognition/make_sft_data.py
bash   cognition/train_lora_sft.sh
python cognition/make_dpo_data.py
bash   cognition/train_dpo.sh

# 6. 起服务（Docker）
docker compose up -d --build

# 7. 测试与压测
pytest tests/ -v                      # 功能测试
locust -f benchmark/locustfile.py     # 性能压测
```

## 不依赖 GPU/大模型也能跑通的“烟雾测试”

为保证 **任何环境都能验证项目骨架可跑通**，网关内置 `MOCK` 模式
（`export QC_MOCK=1`），用桩函数替代 Triton/vLLM，pytest 全绿即代表
编排逻辑、级联触发、接口契约正确。详见 `tests/README.md`。

## 目录

见 `docs/ARCHITECTURE.md` 第 6 节。

## 实施进度（一周计划）

- [x] Day1 baseline (官方NEU-DET, mAP@0.5=0.754)   - [x] Day2 剪枝 (params↓59%/MACs↓63%, mAP@0.5=0.716)   - [x] Day3 TensorRT (FP16, B=1 推理 1.26ms, ~11.8×)
- [x] Day4 LoRA SFT (loss 2.36→0.015, val 6/6 合规JSON)   - [x] Day5 DPO (v2重训: 合规8/8=100%, margin~22)
- [x] Day6 真实客户端 (Triton/vLLM 接入, 后处理与官方逐框一致)   - [ ] Day6 Docker 真机验证   - [x] Day7 压测 (网关QPS~2200, VLM 2.3s/21tok·s⁻¹)
