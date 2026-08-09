# 开发日志（DEVLOG）

记录每天的实际执行过程、遇到的坑、根因与解法。与 `ARCHITECTURE.md`（设计）
和 `README.md`（用法）互补，专注"踩坑与决策"，方便回溯、防遗忘。

---

## Day1 · 检测 baseline

- 数据：NEU-DET（6 类钢材表面缺陷）转 YOLO 格式 -> `data/neu_yolo`，val 360 张。
- 训练：`perception/train_baseline.py`，YOLO11n。
- 结果（`baseline-3`）：
  - **mAP@0.5 = 0.7541，mAP@0.5:0.95 = 0.4105**
  - 各类：patches 0.92（最好），inclusion 0.81，pitted_surface 0.81，
    scratches 0.867，rolled-in_scale 0.603，crazing 0.516（最弱）。
- 权重：`runs/detect/perception/runs/baseline-3/weights/best.pt`（2.591M 参数，6.3 GFLOPs）。

---

## Day2 · Network Slimming 结构化剪枝 + fine-tune

目标：BN γ 重要度做通道级结构化剪枝，真正减 FLOPs，再微调恢复精度。

### 最终结果

| 指标 | baseline | 剪枝+微调 | 变化 |
|---|---|---|---|
| params | 2.591M | 1.055M | **-59.3%** |
| MACs | 3.19G | 1.17G | **-63.2%** |
| mAP@0.5 | 0.7541 | 0.7164 | -3.77pt（相对 -5.0%） |
| mAP@0.5:0.95 | 0.4105 | 0.3756 | -3.49pt |

剪枝率扫描（params↓ / MACs↓）：0.3 → 41%/48%，0.4 → 51%/56%，
0.5 → 59%/63%，0.6 → 67%/70%。本次取 **0.5**。

逐类 mAP@0.5（看剪枝对哪类影响大）：

| 类别 | baseline | 剪枝后 | 变化 |
|---|---|---|---|
| patches | 0.920 | 0.927 | +0.7pt |
| pitted_surface | 0.810 | 0.825 | +1.5pt |
| inclusion | 0.810 | 0.804 | -0.6pt |
| scratches | 0.867 | 0.749 | -11.8pt |
| rolled-in_scale | 0.603 | 0.515 | -8.8pt |
| crazing | 0.516 | 0.479 | -3.7pt |

规律：易检类（patches/pitted_surface）剪枝后无损甚至微升；难类
（scratches/rolled-in_scale）掉得明显。通道剪枝先牺牲弱特征的表达能力。

产物：
- 剪枝后（未微调）：`perception/runs/pruned/pruned.pt`
- 微调后最佳：`perception/runs/pruned/finetuned_best.pt`（供 Day3 导出）

> 注：README 原目标"压缩 50%、mAP 损失 <2%"。实际剪得更狠（params -59%），
> 精度损失约 5%（相对）。这是压缩率↔精度的正常权衡。若要卡 <2% 损失，
> 把 `--prune-ratio` 降到 0.3 再微调即可。当前 0.5 突出"压缩力度"。

### 坑 1：torch-pruning 无法处理 YOLO11 C2f/C3k2 的 split-concat

现象：`prune_slim.py` 在 `pruner.step()` 报
`IndexError: index 192 is out of bounds for dimension 0 with size 64`。
全部集中在 C2f/C3k2 块的 `cv1.bn`（model.2/4/13/16/19）。

根因：C2f/C3k2 的 `forward` 用 `cv1(x).chunk(2,1)` 切分，一半进 bottleneck、
一半直连，最后 `concat`。被切出的 `y[1]` 同时被多个消费者使用（bottleneck +
最终 concat），该 split 节点的 `outputs` 边数 > `split_sizes` 长度（2），
torch-pruning 的 `split_sizes[i]` 越界 / BN 重要度索引越界。这是库对
"split 切片多消费者"的结构性局限。

试过但无效的两条路：
1. 升级 torch-pruning 1.4.1 → 1.6.1：同样的两个崩溃点，未修。
2. 切到 ultralytics 自带的 `forward_split`（用 `split()` 替代 `chunk()`）：
   依赖图构建阶段直接崩（`split_sizes[i]` 越界），更早失败。

**解法（已落地）**：把 C2f/C3k2 的 `cv1`（chunk 发生处）整块加入
`ignored_layers`，固定其输出通道，绕开整个 split-concat 耦合。其余
backbone/neck 的 Conv、各 bottleneck、cv2 仍正常参与全局剪枝。
见 `perception/prune_slim.py::_ignored_layers`（第 3 条）。

其它本就需跳过的层：Detect 头的 cv2/cv3 末层 + DFL（输出语义绑定）、
C2PSA 注意力（含 qkv split，同类不兼容）。

依赖图追踪的两个前提（已在 `prune_model` 处理）：
- 必须 `model.train()`：eval 模式 Detect 头会解码 anchor/stride，切断 grad_fn。
- 必须解冻参数（`requires_grad_(True)`）：推理权重默认冻结，forward 不建图。

### 坑 2：fine-tune 时剪枝结构被 ultralytics 重建丢失

现象：`YOLO(pruned.pt).train()` 启动后日志显示 `2,591,010 parameters`
（退回 baseline 大小）、`Transferred 187/499 items`。等于白剪。

根因：`ultralytics.engine.model.Model.train` 在建好 trainer 后会执行
`trainer.model = trainer.get_model(cfg=self.model.yaml, weights=...)`，
用**原始架构 YAML**（通道数仍是未剪枝的）重建网络，只迁移形状匹配的层。
`BaseTrainer.setup_model` 里"已是 nn.Module 就早退"的分支根本没机会触发。

**解法（已落地）**：绕开 `Model.train`，直接构造 `DetectionTrainer`，
把剪枝后的 nn.Module 赋给 `trainer.model` 再 `trainer.train()`。
此时 `setup_model` 见到 `self.model` 已是 nn.Module 即早退、不重建，
剪枝结构（1.055M）得以保留。见 `perception/finetune.py`。

### 坑 3：离线环境 AMP 自检下载参考模型失败

现象：训练启动即 `RuntimeError: PytorchStreamReader failed reading zip
archive`，调用栈在 `check_amp` → `YOLO("yolo26n.pt")`。

根因：AMP 自检要下载参考模型 `yolo26n.pt`，本机外网不通，下载残缺，
torch.load 读 zip 失败。

**解法（已落地）**：finetune 的 trainer overrides 里设 `amp=False`，
跳过自检。剪枝微调不依赖该自检。

### 环境备注

- torch-pruning 已升级到 **1.6.1**（升级未解决坑 1，但保留新版无妨）。
- 剪枝在 CPU 上做（不占显存），fine-tune 上 GPU（RTX 4090D）。

---

## Day3 · ONNX → TensorRT（进行中）

### 环境探测（起点）

- GPU：RTX 4090D 24GB；CUDA 12.1；torch 2.3.0+cu121。
- 缺失：trtexec、TensorRT、onnx、onnxruntime 全未装。
- pip 可装 TensorRT 10.x（对应 CUDA 12.1）。

### 步骤 1：ONNX 导出（已完成）

- 装 onnx 1.21 / onnxruntime-gpu 1.26 / onnxslim 0.1.94（清华镜像，pypi 默认源超时）。
  - 副作用：sympy 1.12→1.14，已验证 torch/ultralytics 仍正常。
- `export_onnx.py` 默认权重改为剪枝微调后的 `finetuned_best.pt`。
- 导出 `perception/runs/pruned/finetuned_best.onnx`（FP16，2.2MB，opset 17）。
- onnxruntime 实跑通过。真实 I/O：
  - 输入 `images`：[1,3,640,640]，**float32**（FP16 engine 内部 cast，喂 fp16 会报类型错）。
  - 输出 `output0`：[1,300,6]，每框 `[x1,y1,x2,y2,conf,cls]`，最多 300 框。
- **这是 ultralytics `nms=True` 的端到端单输出格式**，不是 config.pbtxt 原先假设的
  EfficientNMS 四输出（num_dets/det_boxes/det_scores/det_classes）。
  已据实更新 `model_repository/yolo_trt/config.pbtxt` 为单输出 `output0`。
- onnx.checker 报"拓扑排序"错 —— onnxslim+FP16 转换的良性产物（cast 节点顺序），
  不影响 onnxruntime/TRT 加载，可忽略。

### 待解问题（已解决）

- **动态 batch**：`nms=False` + `dynamic=True` + `batch=16` 重导出，输入
  `images=[batch,3,height,width]`、输出 `output0=[batch,10,anchors]`，
  batch 维动态，配合 Triton dynamic_batching。已落地到 `export_onnx.py`。

### 步骤 2：TensorRT engine（已完成）

- 装 `tensorrt==10.6.0`（清华镜像）。**关键发现：pip 包不含 trtexec**，
  只有 Python API + 运行库（libnvinfer.so.10 等）。原 `build_trt.sh`
  依赖 trtexec，走不通。
- **改方案**：新写 `perception/build_engine.py`，用 TensorRT Python API
  构建（OnnxParser + Builder + FP16 flag + optimization profile 设动态
  batch min=1/opt=8/max=16）。`build_trt.sh` 改为薄封装调它。

#### 坑 4：端到端 NMS 子图在 TRT FP16 下编译失败（换路两次）

现象：用 `nms=True` 导出的 ONNX 构建 engine，FP16 下秒崩：
```
Error 9: Skipping tactic 0x0 ... Stride order set illegally on intermediate tensor(s).
Error 10: Could not find any implementation for node {ForeignNode[...graph_output_cast0]}
```
排查：
1. ONNX 预转 FP16（`half=True`）→ 失败（cast 节点冲突）。
2. ONNX 保持 FP32 → FP16 构建仍失败（同样 stride 错，位置移到 Slice_83）。
3. 纯 FP32 构建 → **成功**（14.5MB）。证明是 NMS 子图 + FP16 的组合问题，
   不是 FP16 本身。

根因：ultralytics 端到端 NMS（nms=True）内嵌的 TopK/Slice/NMS 子图，
TRT 10.6 的 myelin 图编译器在 FP16 下对其 stride 处理非法，无法生成 kernel。

**解法（已落地）**：`nms=False` 导出 raw 输出 `[batch,4+nc,anchors]=
[batch,10,8400]`，engine 只含纯卷积网络（FP16 加速主要来源），NMS 移到
gateway 客户端后处理。这也是更标准的 Triton 模式。config.pbtxt 输出已改为
`output0=[10,8400]`。

#### 结果

- engine：`model_repository/yolo_trt/1/model.plan`（6.28MB，FP16，动态 batch）。
- 加载/推理验证：用 torch CUDA 指针绑定（环境无 pycuda）跑通，输出 `[1,10,8400]`。
- **延迟对比（B=1，纯推理，RTX 4090D）**：

  | 引擎 | 延迟 | 加速 |
  |---|---|---|
  | PyTorch FP32 | 14.92 ms | 1× |
  | PyTorch FP16 | 17.72 ms | 0.84×（cudnn 回退反而慢） |
  | **TRT FP16** | **1.26 ms** | **~11.8×** |

  注：B=1 小模型下 PyTorch 的 kernel launch 开销占主导，TRT 算子融合优势被放大，
  故加速比高于 README 写的 3-5× 通用经验值。如实标注测量条件即可。

### 补充：剪枝 vs 未剪枝的 TRT 加速对比

对 baseline（未剪枝）也走同样 nms=False ONNX → FP16 engine 流程
（`runs/cmp/baseline.plan`，8.99MB vs 剪枝 6.28MB），同一脚本统一测延迟。

纯推理延迟（ms，RTX 4090D，FP32 ONNX 构 FP16 engine）：

| batch | base PT-FP32 | 剪枝 PT-FP32 | base TRT-FP16 | 剪枝 TRT-FP16 |
|---|---|---|---|---|
| 1 | 7.64 | 7.65 | 0.739 | 0.728 |
| 4 | 7.79 | 7.83 | 0.958 | 0.838 |
| 8 | 7.83 | 7.70 | 1.320 | 1.208 |
| 16 | 7.74 | 7.96 | 2.548 | 2.057 |

吞吐（B=16）：base TRT 6279 img/s → 剪枝 TRT 7778 img/s（**+24%**）。

两个结论：
1. **加速主要来自 TRT，不是剪枝**。TRT FP16 vs PyTorch 提速 3~10×（B=1 约 10×，
   B=16 约 3×），baseline 和剪枝模型都能拿到。
2. **剪枝价值在大 batch / 计算受限时才显现**。PyTorch FP32 下剪枝前后延迟几乎
   一样（小模型在 4090 上 launch-bound，少算 FLOPs 无感）；TRT FP16 下剪枝额外
   提速随 batch 放大：B=1 仅 1.5%，B=16 达 23.9%。

定位：TRT 负责单图低延迟，剪枝负责高并发吞吐 + 更小体积/显存，两者正交互补。

### 补充：推理显存对比（剪枝前后 × 后端）

PyTorch 后端（FP16，峰值张量显存 max_memory_allocated）：

| batch | baseline | 剪枝 | 节省 |
|---|---|---|---|
| 1 | 182.8 MB | 179.3 MB | -1.9% |
| 16 | 360.8 MB | 317.3 MB | -12.1% |

TRT 后端（进程总占用 mem_get_info，含 ~500MB CUDA context 公共开销）：

| batch | baseline | 剪枝 | 节省 |
|---|---|---|---|
| 1 | 701.6 MB | 634.5 MB | -67 MB |
| 16 | 779.2 MB | 712.1 MB | -67 MB |

结论：
- 省显存效果同样大 batch 更明显（PyTorch B=16 省 12%）；小 batch 看不出，
  因权重只占小头，激活才是大头、随 batch 线性增长。
- TRT 进程占用里约 500MB 是 CUDA context 固定开销（与模型无关），扣掉后剪枝
  稳定省约 67MB（engine 体积 8.99→6.28MB + workspace/激活）。
- 加上 engine 落盘体积 -30%，剪枝在边缘部署 / 多模型共卡场景省显存价值更突出。

### 补充：单卡 4090 全量端到端 FPS

数据集：NEU-DET val 360 张。流水线：letterbox 前处理 + TRT FP16 推理 +
解码 + torchvision NMS（剪枝后 engine）。

注：本环境无 Docker、无法起嵌套 GPU 容器，多容器编排未实测；FPS 由推理本身
决定，容器仅封装层，故直接做端到端实测。

GPU 计算管线 FPS（推理 + GPU-NMS，图已预载显存，隔离磁盘 IO 与 CPU 前处理）：

| batch | FPS | 全量耗时 |
|---|---|---|
| 1 | 493 | 0.73s |
| 8 | 1265 | 0.28s |
| 16 | **1333** | 0.27s |

（检测框数 692，batch 1/8/16 一致；batch=32 超出 engine profile 上限 16，无效。）

口径与瓶颈：
- 上表含 TRT 推理 + 解码 + NMS（全程 GPU）。
- **NMS 实现影响巨大**：首版逐图 GPU↔CPU 来回拷贝，B=1 仅 108 FPS；改 GPU
  批处理 NMS 后 B=16 达 1333 FPS。
- 若含 CPU letterbox 前处理，端到端降到 ~200-220 FPS（前处理成瓶颈）。
  生产用 DALI / CUDA 前处理 / 多 worker 并行解决。
- 结论：单 4090 检测器 GPU 计算吞吐 ~1300 FPS（B=16）；含 CPU 前处理 ~200+ FPS。


### 遗留（Day6 部署阶段处理）

- gateway 的 `DetectorClient._triton` 仍是桩。真实接入时需：
  1) 前处理 letterbox resize 到 640、归一化、CHW；
  2) tritonclient 调用 yolo_trt；
  3) 后处理 raw `[10,8400]` → 解码 + NMS → BBox 列表。
- INT8（可选）：需校准集，当前未做。

### 环境备注（Day3 新增）

- onnx 1.21 / onnxruntime-gpu 1.26 / onnxslim 0.1.94 / tensorrt 10.6.0。
- engine 与 GPU 型号 + TRT 版本绑定，换环境需用 build_engine.py 重建。


## Day4 · LoRA SFT（Qwen3-VL-8B）

### 结果

- 数据：480 条（六类均衡），规则模板生成 JSON 质检报告，0 缺图。
- LoRA rank16/alpha32、freeze_vit、bf16、grad_ckpt、max_length=1024、
  bs1×累积8、3 epoch。
- 收敛：loss 2.36 → 0.015，token_acc 0.71 → 0.99，用时 379s，峰值显存 17.7GB。
- 产出：`adapters/sft/v0-*/checkpoint-180`（adapter 167MB，43.6M 可训参数 0.50%）。
- 验收：val 集（训练未见）6/6 张全部输出合规 JSON + 正确缺陷类别。

### 踩坑（继 Day1-3 之后）

8. **transformers 4.46.3 不认 qwen3_vl 架构** → 升级到 4.57.1（ms-swift 4.3.0
   要求 `transformers>=4.57` + `qwen_vl_utils>=0.0.14` + `decord`）。升级后复测
   ultralytics/torch 2.3/TRT engine 反序列化全部正常（ultralytics 顶层不 import
   transformers，无连带影响）。
9. **swift callback 从 torch.distributed.fsdp import FSDPModule（FSDP2，torch
   2.4+ 才有）** → 同 init_device_mesh 思路，在 `_swift_launcher.py` 注入占位类型，
   使 isinstance 判断恒 False（单卡 LoRA 不走 FSDP2 路径，逻辑等价）。
10. **tensorboard 2.16.2 用 np.string_（NumPy 2.0 已删）致训练收尾画图崩溃** →
    升 tensorboard 到 2.20.0（adapter 已先落盘，训练本身不受影响）。降 numpy 风险
    大（torch/ultralytics 依赖），故升 tensorboard。

### 升级前版本快照（回退用）

- transformers 4.46.3 / tokenizers 0.20.3 / tensorboard 2.16.2。
- 升级后：transformers 4.57.1 / tokenizers 0.22.2 / tensorboard 2.20.0 /
  qwen_vl_utils 0.0.14 / decord 0.6.0 / av 17.1.0。


## Day5 · DPO 偏好对齐

### 结果

- 数据：300 对，chosen=规范 JSON，rejected=啰嗦+缺字段+包裹自然语言。
- 在 SFT adapter（checkpoint-180）基础上继续，beta 0.1、lr 5e-5、2 epoch。
- 收敛：reward margin 6 → 29（chosen 11.9 ≫ rejected -17.2），accuracy 1.0，
  用时 256s，峰值显存 18.8GB。
- 产出：`adapters/dpo/v0-*/checkpoint-76`（adapter 167MB）。

### 踩坑

11. **swift 4.3.0 DPO 数据格式与直觉不同**：不是 chosen/rejected 平级字段，而是
    `messages` 含完整对话（末条 assistant=chosen）+ 顶层 `rejected_response` 字段。
    原 make_dpo_data.py 的 chosen/rejected 写法报 `inputs.rejected is None`，已改。
12. **train_dpo.sh 旧写法**：照 Day4 修法过 launcher、train_type→tuner_type、
    模型用本地路径、adapters 指向具体 checkpoint-180。

### ⚠️ 重要复盘：DPO 过优化（reward hacking）—— 训练指标好≠效果好

**现象**：DPO 训练指标极漂亮（reward margin 6→29、accuracy 1.0、loss→0），
但实测输出质量**反而比 SFT 退化**。同 10 张 val 图（greedy，差异只来自 adapter）：

| Adapter | 合规 JSON 率 | 失败表现 |
|---|---|---|
| SFT (sft-final) | **10/10** | 全部完整合规 |
| DPO v1 (dpo-final) | **4/10** | 退化成只吐一个词（"斑块"/"划痕"）或啰嗦无结构文本 |

**怎么发现的**：Day7 用 `benchmark/bench_vlm.py` 测 VLM 延迟时，发现部分图只生成
3 token（"斑块"），延迟统计被异常拉乱（P50 被压到 159ms）。顺藤摸瓜对比 SFT
vs DPO 才定位到是 DPO 损坏了模型，而非延迟脚本问题。
**教训：没有这次效果实测，一个退化的模型会被当成"最终版"部署上线。**

**根因**：
1. **负例太单一**：rejected 只有"啰嗦+缺字段"一种模式，DPO 把它当捷径过度优化，
   模型学到的是"变短/偏离 SFT"而非"输出合规 JSON"。
2. **beta 太小**：beta=0.1 对参考模型（SFT）的 KL 约束太弱，policy 跑偏。
3. **训得过头**：2 epoch + lr 5e-5，reward margin 飙到 29 正是过优化信号
   （健康的 DPO margin 通常个位数）。

**修复（已落地代码，待显存重训）**：
1. `make_dpo_data.py` 负例多样化：6 种坏模式各 50 条均衡（啰嗦包裹/缺字段/
   **单词截断**/纯文本/判级非法/JSON 损坏）。其中"单词截断"专门对抗观察到的退化。
2. `train_dpo.sh` 超参收紧：beta 0.1→0.3、epoch 2→1、lr 5e-5→3e-5、
   max_length 2048→768（样本短，省显存）。
3. **流程纪律**：训完必须用 `bench_vlm.py` 复测合规率，**只有 ≥ SFT 才采用**，
   否则部署回退 SFT adapter。

**当前状态**：
- 部署默认**回退到 SFT adapter**（sft-final，10/10 合规），不用 dpo-final。
- 旧过优化产物保留为 `adapters/dpo-v1-overfit` 作对照。
- DPO 重训受阻于**共享 GPU**：他人进程 `eval.run_risk_eval` 占 17.5GB，
  剩 ~15GB 放不下 DPO 的 policy+reference 两份 8B 基座。等显存空出后
  `bash cognition/train_dpo.sh` 一键重训 + 复测。


## Day6 · 真实客户端接入（gateway）

### 检测后处理迁移与验证

- 新增 `gateway/detection_postproc.py`：letterbox 前处理 + raw `[1,10,8400]`
  解码 + NMS（纯函数，可独立测试）。
- **正确性验证**：用 ONNX(onnxruntime, CPU) 跑 val 图，与 ultralytics 官方
  predict 逐框对比，类别/置信度/坐标完全一致（3/3 框）。证明前后处理迁移正确。
- `DetectorClient._triton` 实接 tritonclient（惰性导入，不破坏 MOCK）：
  letterbox → infer yolo_trt → 解码+NMS → BBox。

### VLM 客户端

- `VLMClient._vllm` 接 vLLM OpenAI 兼容 /chat/completions，传 base64 图 + prompt，
  model=LoRA 名，容错解析强制 JSON。
- `VLMClient.followup` 多轮追问、main.py 的 /followup 真实分支接通。
- MOCK 测试改动后仍 20/20 全绿。

### 待真机验证（本环境无 Docker）

- tritonclient/openai 真实连通需 Triton + vLLM 起服务（docker-compose 已就绪）。
- 当前环境无 Docker + NVIDIA Container Toolkit，需在目标部署机验证端到端。


