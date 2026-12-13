# wGInfer

## Overview

`wGInfer` 是一个面向大模型本地部署与高性能 GPU 推理的轻量级多平台推理引擎，核心运行时、张量系统、内存复用、模型前向与高性能 CUDA 算子均基于 **C++17 / CUDA** 实现，并通过 `pybind11` 提供统一 Python 接口以及 CLI / OpenAI 兼容聊天服务 / Web 示例。当前默认支持 `CPU + NVIDIA` 双平台，`MetaX` 通过显式编译开关启用。

### 核心能力

- **跨平台 C++ 推理运行时**：统一的设备运行时抽象、张量/存储管理、推理工作区复用与前向调度，支持 `CPU`、`NVIDIA CUDA` 与 `MetaX`。
- **双主力模型家族深度优化（纯文本主链 + KV / 状态管理 + 完整采样）**：
  - **`Qwen2`（以 `DeepSeek-R1-Distill-Qwen-1.5B` 验证）**：完整 C++ 推理主链、单请求 **Paged KV Cache**、自研 Tensor Core **FlashAttention Prefill**（`dh=64/128`）、**Paged Split-KV Flash-Decoding**、**Persistent CUDA Graph Decode**，以及 greedy / top-k / top-p / temperature 采样与 `Transformers` token 对齐。
  - **`Qwen3.5`（`text-only` 路径，已验证 `Qwen3.5-2B` / `Qwen3.5-4B`）**：原生支持 `Gated DeltaNet (linear_attention)` 与 `Full Attention (dh=256, partial RoPE)` 混合架构（自动跳过多模态 `vision_tower` 与 `mtp` 权重）；自研 **Chunked Tensor Core GDN Prefill**、融合 **GDN Decode**（`conv1d + QK-L2Norm + 递推状态更新 + Gated RMSNorm`）、4-warp `cp.async` Tensor Core **FlashAttention (`dh=256`)**、融合 **Decode GEMV 算子族**（`gate+up+SwiGLU` / `proj+Add+RMSNorm` / 单阶段 `lm_head+argmax`），以及 **Persistent CUDA Graph Decode**（将单步内核启动数由 `252` 压减至 `134`）。
- **SM89 实测达到工业级引擎水平**：在 **RTX 4060 Laptop（SM 8.9, BF16, concurrency=1）** 上，Decode 端到端有效显存带宽利用率达 **91.9%–94.2%**（硬件理论峰值 `256.03 GB/s`）；在 `1k/1k`、`1k/8k`、`8k/1k` 三个典型场景下，`Qwen3.5-2B` 全面超越 `SGLang 0.5.23`（3-0 领先）并相比 `Hugging Face Transformers` 获得 **2.39x–2.40x** 加速，`DeepSeek-R1-Distill-Qwen-1.5B` 吞吐、TPOT 与 P99 ITL 均超越或追平 `SGLang 0.5.23` 并相比 `Transformers` 获得 **1.80x–2.08x** 加速。
- **工程与服务生态**：内置高精度 token 对齐测试、C++ 单元测试（CTest）、Serving 风格延迟/吞吐基准脚本（`E2EL / TTFT / TPOT / P99 ITL`）以及基于 FastAPI 的本地 Web 聊天服务与 CLI 客户端。

---

## 核心算子硬件利用率（RTX 4060 Laptop, SM 8.9）

测试平台与硬件天花板：

- **GPU**：`NVIDIA GeForce RTX 4060 Laptop GPU`（Ada Lovelace **SM 8.9**，24 SMs，8188 MiB GDDR6 @ `8001 MHz` 有效显存频率，128-bit 位宽）
- **理论 DRAM 峰值带宽**：`256.03 GB/s`（`8001e6 × 2 × 16 B`）
- **工具链**：NVIDIA Driver `610.88`、`CUDA 13.0.88`、Nsight Compute (`ncu`)、`Release + SM89` 构建

> 职责划分说明：Prefill 阶段的常规稠密 GEMM 与 `Qwen2` Dense Linear 复用 `cuBLASLt` / `cuBLAS`；其余核心注意力、Gated DeltaNet 状态递推以及 `Qwen3.5` 全链路 Decode GEMV / Argmax 融合算子均为 `wGInfer` 自研 CUDA Kernel。

### 1. 自研核心 CUDA Kernel 实测硬件利用率（`ncu`）

| 算子 Kernel | 适用路径与典型 Workload | DRAM 利用率 (% Peak) | SM / Tensor Core HMMA (%) | Local Spill (ld / st) | Regs / Thread |
|---|---|---:|---:|---:|---:|
| `decode_gemv_argmax_1stage_kernel` | `Qwen3.5` 融合 `lm_head + argmax`（`248320×2048` BF16，单阶段，grid `288×256`） | **97.90%** | — | `0 / 0` | `48` |
| `decode_gemv_swiglu_kernel` | `Qwen3.5` 融合 `gate_proj + up_proj + SwiGLU`（`12288×2048` BF16，grid `768×128`） | **96.95%** | — | `0 / 0` | `44` |
| `decode_gemv_plain_kernel` | `Qwen3.5` 线性注意力输入投影 `in_proj`（`8224×2048` BF16，grid `1028×128`） | **95.92%** | — | `0 / 0` | `44` |
| `decode_gemv_add_rms_norm_kernel` | `Qwen3.5` 融合 `out_proj + Residual Add + RMSNorm`（`mlp_down 2048×6144` / `attn_o 2048×2048`） | **87.26%** / **81.81%** | — | `0 / 0` | `46` |
| `tensor_decode_attention_splits` | `Qwen3.5` `dh=256` Split-KV Tensor Core Flash-Decoding（`KV=8192`，grid `(2,48,1)×128`） | **91.02%** | `16.75%` / `7.70%` | `0 / 0` | `92` |
| `linear_attn_decode_fused_k128_v128_kernel` | `Qwen3.5` 融合 `conv1d + QK-L2Norm + GDN 状态更新 + Gated RMSNorm`（`16×128×128` FP32 state） | **45.61%**（L2 命中 `49.53%`） | `8.07%` / — | `0 / 0` | `56` |
| `prefill_query_tiles_256` | `Qwen3.5` `dh=256` 4-warp `cp.async + mma.sync` FlashAttention Prefill（`ISL=8192`） | `1.94%`（L2 命中 `98.99%`） | `37.56%` / **`37.67%`** | `22.06M / 15.27M` sectors | `255` |
| `gdn_chunk_recurrence_kernel` | `Qwen3.5` 分块 Tensor Core Gated DeltaNet 状态递推（`ISL=1024`，grid `(16,4,1)×128`） | `32.81%` | `31.03%` / **`32.13%`** | `0 / 0` | `145` |
| `gdn_chunk_prepare_wu_kernel` | `Qwen3.5` 分块 GDN WY 变换预处理（`ISL=1024`，grid `(16,16,1)×128`） | `12.57%` | `33.63%` / `6.32%` | `0 / 0` | `82` |

> 说明：
> 1. **Decode 融合 GEMV 家族全部无寄存器溢出（0 local spills）**，最高达到 **97.90% DRAM Peak**；`linear_attn_decode_fused_k128_v128_kernel` 的 ~`2.17 MB` 状态+卷积历史约一半命中 L2 Cache（命中率 `49.39%–49.53%`），单层状态读写在约 `8.30 us` 内完成。
> 2. **Attention 与线性注意力 Prefill**：`prefill_query_tiles_256` 在 `dh=256` 下通过 `98.99%` L2 命中把 DRAM 流量压低至 `1.94%` 并达到 `37.67%` HMMA 活跃度（受 `16×256` MMA 输出片段常驻寄存器约束为 `255 regs/thread` 并伴随 local spill，单层 `8K` 耗时 `14.57 ms`）；同源的 `Qwen2`（`dh=128`）自研 Tensor Core 核 `prefill_query_tiles<__nv_bfloat16, 128>` 在 `ISL=8192` 下 28 层总耗时 `281.93 ms`（单层均耗 `10.07 ms`）。

### 2. 端到端 Decode 有效显存带宽利用率（Persistent CUDA Graph）

按 Safetensors 模型权重与运行时状态/KV 缓存精确字节数统计（单 token Decode 活跃读取量 = 文本模型权重 + Tied/Untied `lm_head` + 1 行 Embedding + 中点序列 KV 缓存 + 线性注意力状态读写）：

| 模型 | 活跃权重 / Token | 状态 / KV 流量（中点） | 场景 | 实测 Mean TPOT | 有效显存带宽 | 占理论峰值 (`256.03 GB/s`) |
|---|---:|---:|---|---:|---:|---:|
| **`Qwen3.5-2B`** | `3.764 GB` | GDN/Conv R+W `39.08 MB` + KV `18.9 MB` | `1k/1k` | `15.84 ms` | **`241.26 GB/s`** | **94.2%** |
| **`Qwen3.5-2B`** | `3.764 GB` | GDN/Conv R+W `39.08 MB` + KV `62.9 MB` | `1k/8k` | `16.04 ms` | **`241.00 GB/s`** | **94.1%** |
| **`Qwen3.5-2B`** | `3.764 GB` | GDN/Conv R+W `39.08 MB` + KV `107.0 MB` | `8k/1k` | `16.21 ms` | **`241.19 GB/s`** | **94.2%** |
| **`DeepSeek-R1-Distill-Qwen-1.5B`** | `3.087 GB` | Full-Attn KV `44.0 MB` | `1k/1k` | `13.31 ms` | **`235.27 GB/s`** | **91.9%** |
| **`DeepSeek-R1-Distill-Qwen-1.5B`** | `3.087 GB` | Full-Attn KV `146.8 MB` | `1k/8k` | `13.70 ms` | **`236.08 GB/s`** | **92.2%** |
| **`DeepSeek-R1-Distill-Qwen-1.5B`** | `3.087 GB` | Full-Attn KV `249.6 MB` | `8k/1k` | `14.10 ms` | **`236.67 GB/s`** | **92.4%** |

> 在当前硬件上，两款 BF16 模型在单并发 Decode 阶段均已逼近物理 DRAM 带宽天花板（**91.9%–94.2%**）。`Qwen3.5-2B` 的 Persistent CUDA Graph 亦将单步 Kernel 数量从 `252` 压缩至 `134`。

---

## NVIDIA Benchmark（`wGInfer` vs `SGLang` vs `Transformers`）

### 测试环境与测试口径

- **硬件**：`NVIDIA GeForce RTX 4060 Laptop GPU`（8 GiB GDDR6, SM 8.9, 256.03 GB/s）
- **软件版本**：`CUDA 13.0.88`、`PyTorch 2.14.1+cu130`、`Transformers 5.19.0`、`SGLang 0.5.23`（`--attention-backend flashinfer --sampling-backend flashinfer`）
- **测试参数**：BF16 精度、单并发（`concurrency=1`）、Greedy 解码（`top_k=1, top_p=1.0, temperature=1.0`）、固定随机输入（`--dataset random --seed 42 --ignore-eos`）
- **测试用例**：`1k/1k`（`ISL=1024, OSL=1024`）、`1k/8k`（`ISL=1024, OSL=8192`）、`8k/1k`（`ISL=8192, OSL=1024`）
- **公平性备注**：
  - `wGInfer` 与 `SGLang 0.5.23` 在三个场景上均采用相同的 `--warmup 1 --repeat 2` 全长预热与两次测量。
  - `Transformers` 基线使用相同 `seed=42` 输入：在 `1k/1k` 与 `8k/1k` 上执行 `osl=16` 短预热 + `--repeat 2` 测量；在耗时较长的 `1k/8k` 上执行 `osl=16` 短预热 + `--repeat 1` 完整 `8192` 步采样。另注当前环境中未安装 `causal_conv1d` 与 `flash-linear-attention`，故 `Transformers` 的 `Qwen3.5` 线性注意力层回退至其 PyTorch 参考实现。

### 1. `Qwen3.5-2B` 三方对比结果（BF16）

| Case (`ISL / OSL`) | 推理引擎 | Output (tok/s) | Mean E2E (ms) | Mean TTFT (ms) | Mean TPOT (ms) | P99 ITL (ms) | `wGInfer` 对比加速 / 降延 |
|---|---|---:|---:|---:|---:|---:|---|
| **`1024 / 1024`** | **`wGInfer`** | **62.73** | **16323.46** | **115.46** | **15.84** | **16.02** | — |
| `1024 / 1024` | `SGLang 0.5.23` | 61.99 | 16515.09 | 124.52 | 16.02 | 16.71 | 吞吐 **+1.19%**，TTFT **-7.28%**，P99 ITL **-4.13%** |
| `1024 / 1024` | `Transformers` | 26.12 | 39208.49 | 192.85 | 38.14 | 44.75 | **2.40x** 吞吐，P99 ITL **2.79x** 更低 |
| **`1024 / 8192`** | **`wGInfer`** | **62.31** | **131481.20** | **117.31** | **16.04** | **16.31** | — |
| `1024 / 8192` | `SGLang 0.5.23` | 61.64 | 132899.84 | 124.29 | 16.21 | 16.96 | 吞吐 **+1.09%**，TTFT **-5.62%**，P99 ITL **-3.83%** |
| `1024 / 8192` | `Transformers` | 26.06 | 314373.14 | 195.44 | 38.36 | 67.04 | **2.39x** 吞吐，P99 ITL **4.11x** 更低 |
| **`8192 / 1024`** | **`wGInfer`** | **58.35** | **17548.51** | **960.87** | **16.21** | **16.40** | — |
| `8192 / 1024` | `SGLang 0.5.23` | 57.51 | 17802.43 | 982.81 | 16.44 | 17.19 | 吞吐 **+1.46%**，TTFT **-2.23%**，P99 ITL **-4.60%** |
| `8192 / 1024` | `Transformers` | 24.34 | 42067.95 | 1805.47 | 39.36 | 66.11 | **2.40x** 吞吐，TTFT **1.88x** 更快，P99 ITL **4.03x** 更低 |

> 小结：`wGInfer` 在 `Qwen3.5-2B` 的全部三个测试点、五项核心指标上实现 **3-0 全面领先 `SGLang 0.5.23`**，相对 `Transformers` 达到 **2.39x–2.40x** 端到端加速。

### 2. `DeepSeek-R1-Distill-Qwen-1.5B`（`Qwen2`）三方对比结果（BF16）

| Case (`ISL / OSL`) | 推理引擎 | Output (tok/s) | Mean E2E (ms) | Mean TTFT (ms) | Mean TPOT (ms) | P99 ITL (ms) | `wGInfer` 对比加速 / 降延 |
|---|---|---:|---:|---:|---:|---:|---|
| **`1024 / 1024`** | **`wGInfer`** | **74.61** | **13725.11** | **106.36** | **13.31** | **13.54** | — |
| `1024 / 1024` | `SGLang 0.5.23` | 74.07 | 13820.87 | 115.25 | 13.40 | 13.87 | 吞吐 **+0.73%**，TTFT **-7.71%**，P99 ITL **-2.38%** |
| `1024 / 1024` | `Transformers` | 35.85 | 28565.11 | 117.57 | 27.81 | 40.18 | **2.08x** 吞吐，P99 ITL **2.97x** 更低 |
| **`1024 / 8192`** | **`wGInfer`** | **72.92** | **112348.09** | **107.19** | **13.70** | **14.18** | — |
| `1024 / 8192` | `SGLang 0.5.23` | 72.45 | 113061.58 | 115.98 | 13.79 | 14.70 | 吞吐 **+0.65%**，TTFT **-7.58%**，P99 ITL **-3.54%** |
| `1024 / 8192` | `Transformers` | 39.75 | 206072.15 | 117.41 | 25.14 | 41.71 | **1.83x** 吞吐，P99 ITL **2.94x** 更低 |
| **`8192 / 1024`** | **`wGInfer`** | **66.08** | **15495.47** | 1068.57 | **14.10** | **14.45** | — |
| `8192 / 1024` | `SGLang 0.5.23` | 65.95 | 15523.30 | **1026.87** | 14.17 | 14.71 | 吞吐 **+0.20%**，TPOT **-0.49%**，P99 ITL **-1.77%**（TTFT `+4.06%`） |
| `8192 / 1024` | `Transformers` | 36.75 | 27866.35 | 1160.75 | 26.11 | 39.20 | **1.80x** 吞吐，P99 ITL **2.71x** 更低 |

> 小结：`wGInfer` 在 `DeepSeek-R1-Distill-Qwen-1.5B` 上全场景吞吐、E2E、TPOT 与 P99 ITL 稳定领先 `SGLang 0.5.23`，相对 `Transformers` 达到 **1.80x–2.08x** 端到端加速。

### 基准复现命令

```bash
# 运行 wGInfer 对比 Transformers（脚本自动识别 Qwen2 / Qwen3.5）
PYTHONPATH=python python test/benchmark_infer.py \
  --device nvidia --model ~/models/Qwen3.5-2B \
  --isl 1024 --osl 1024 --ignore-eos --warmup 1 --repeat 2 --seed 42

# 单独评测 wGInfer（1k/1k, 1k/8k, 8k/1k）
PYTHONPATH=python python test/benchmark_infer.py --backend-only wginfer --device nvidia --model ~/models/Qwen3.5-2B --isl 1024 --osl 1024 --ignore-eos --warmup 1 --repeat 2 --seed 42
PYTHONPATH=python python test/benchmark_infer.py --backend-only wginfer --device nvidia --model ~/models/Qwen3.5-2B --isl 1024 --osl 8192 --ignore-eos --warmup 1 --repeat 2 --seed 42
PYTHONPATH=python python test/benchmark_infer.py --backend-only wginfer --device nvidia --model ~/models/Qwen3.5-2B --isl 8192 --osl 1024 --ignore-eos --warmup 1 --repeat 2 --seed 42
```

---

## Roadmap

当前长期维护和持续优化两条模型路线：`Qwen2`（`DeepSeek-R1-Distill-Qwen-1.5B`）与 `Qwen3.5`（`Qwen3.5-2B` / `Qwen3.5-4B` `text-only` 推理路径）。

优先级：`P0` 核心主链与正确性 / `P1` 调度与服务能力 / `P2` 中长期演进。
状态：`✅` 已具备 / `△` 部分具备，仍需补齐 / `❌` 尚未开始或当前未落地。

### 框架基础

| Topic | Priority | Status | Notes |
|---|---|:---:|---|
| Runtime abstraction | P0 | ✅ | CPU / NVIDIA / MetaX runtime API |
| Tensor / Storage / Allocator | P0 | ✅ | 统一张量、切片与设备内存抽象 |
| Python bindings | P0 | ✅ | `pybind11` 接口，支持流式生成与采样参数 |
| 自动化测试体系 | P0 | ✅ | CTest / Runtime / 算子单测 / Paged Attention / 模型对齐测试完备 |
| Memory reuse / workspace | P0 | ✅ | Qwen2 / Qwen3.5 静态 workspace 复用 + Persistent CUDA Graph |
| Benchmark / CLI / Web / Chat Server | P1 | ✅ | 离线基准脚本、OpenAI 兼容服务、Web 与 CLI 已具备 |
| Paged Attention | P2 | △ | 单请求 Paged KV Cache 与 Paged Flash-Decoding 已落地，多请求块调度待服务引擎接入 |
| Engine / Scheduler abstraction | P1 | ❌ | 后续可对齐 `vLLM` / `SGLang` 风格的请求调度与执行引擎 |
| Request state management | P1 | ❌ | 需要为多请求并发、暂停 / 恢复、流式输出维护统一状态 |
| Continuous batching | P1 | ❌ | 服务化高并发吞吐的核心能力 |
| Chunked prefill | P1 | ❌ | 长上下文与并发请求下的显存与 TTFT 优化点 |
| 多用户 Async 服务 | P1 | ❌ | 后续服务引擎能力建设的一部分 |
| Prefix cache / prompt reuse | P2 | ❌ | 适合在服务层引入，提高重复 prompt 吞吐与时延 |
| Quantized inference runtime support | P2 | ❌ | 后续支持权重量化加载、管理与量化推理路径 |

### 算子层

| Topic | Priority | Status | Notes |
|---|---|:---:|---|
| Embedding / Linear / Add / Argmax | P0 | ✅ | CPU / NVIDIA / MetaX 基础算子完备（NVIDIA 稠密矩阵复用 cuBLASLt） |
| RMSNorm / RoPE / SwiGLU | P0 | ✅ | 已覆盖 `Qwen2` 与 `Qwen3.5`（含 partial mRoPE）主路径 |
| Self-Attention / GQA | P0 | ✅ | Tensor Core FlashAttention Prefill & Split-KV / Paged Flash-Decoding |
| Qwen3.5 相关算子 | P0 | ✅ | Causal Conv1D / Chunked GDN Prefill / 融合 GDN Decode / Gated RMSNorm |
| 更高阶 Fused Ops | P1 | ✅ | Decode 阶段融合 GEMV（SwiGLU / Add+RMSNorm / 1-stage Argmax）与线性注意力融合已落地 |
| CUDA Kernel 持续优化 | P1 | △ | SM89 单并发已达 91.9%–94.2% DRAM 峰值；多并发批处理及 `dh=256` Prefill 寄存器压力仍可继续优化 |
| Quantization format support | P1 | △ | 已接入第一版离线量化模块 |
| Quantized linear kernels | P1 | ❌ | 建议优先补齐 `W4A16` / `INT8` / `FP8` Decode GEMV，突破 BF16 带宽瓶颈 |
| Quantized inference operators | P2 | ❌ | 后续让量化权重直接参与计算 |

### 模型层

| 模型路线 | Topic | Priority | Status | Notes |
|---|---|---|:---:|---|
| `Qwen2` | Config 解析与权重加载 | P0 | ✅ | safetensors -> internal weights |
| `Qwen2` | C++ 主推理路径与采样 | P0 | ✅ | 完整 C++ 前向 + greedy / top-k / top-p / temperature |
| `Qwen2` | Transformers 对齐 | P0 | ✅ | 与 Hugging Face Transformers 严格对齐输出 token |
| `Qwen2` | KV Cache Decode（Paged） | P0 | ✅ | Paged KV Cache + Paged Flash-Decoding + CUDA Graph |
| `Qwen2` | SM89 性能优化 | P1 | ✅ | `1k/1k`、`1k/8k`、`8k/1k` 吞吐全面追平/超越 `SGLang` |
| `Qwen3.5` | Config 解析与层类型识别 | P0 | ✅ | `linear_attention` / `full_attention` 混合结构，自动跳过 `vision` 与 `mtp` |
| `Qwen3.5` | C++ 主推理链路与对齐 | P0 | ✅ | 全 C++ 后端 + CUDA Graph，`Qwen3.5-2B/4B` 多步 greedy 与 HF 严格对齐 |
| `Qwen3.5` | Cache / 状态管理 | P0 | ✅ | full-attention KV cache 与 linear-attention conv/recurrent state 管理 |
| `Qwen3.5` | SM89 性能优化 | P1 | ✅ | `1k/1k`、`1k/8k`、`8k/1k` 全部指标 3-0 超越 `SGLang 0.5.23` |
| `Qwen3.5` | 量化推理 / 多模态支持 | P2 | ❌ | 当前专注于纯文本高性价比 BF16 推理，暂不接入量化与 vision tower |

---

## MetaX Benchmark

下面是一组在 `MetaX` 环境上使用 `DeepSeek-R1-Distill-Qwen-1.5B` 跑出的历史示例基准结果，对比对象为 `Hugging Face Transformers（PyTorch backend）` 基线：

```bash
PYTHONPATH=python python test/benchmark_infer.py --device metax --model ~/model_pkg/DeepSeek-R1-Distill-Qwen-1.5B/
```

总体吞吐结果：

- `Transformers (PyTorch backend)`：`37.94 tok/s`
- `wGInfer`：`59.74 tok/s`
- 总体加速比：`1.57x`

分场景结果：

| Case | Transformers (PyTorch backend) mean(ms) | Transformers (PyTorch backend) tok/s | wGInfer mean(ms) | wGInfer tok/s | speedup |
|---|---:|---:|---:|---:|---:|
| short/32 | 871.47 | 36.72 | 356.79 | 89.69 | 2.44x |
| short/64 | 1683.05 | 38.03 | 820.93 | 77.96 | 2.05x |
| short/128 | 2122.60 | 38.16 | 1115.02 | 72.64 | 1.90x |
| medium/32 | 844.13 | 37.91 | 439.44 | 72.82 | 1.92x |
| medium/64 | 1682.15 | 38.05 | 979.90 | 65.31 | 1.72x |
| medium/128 | 3360.48 | 38.09 | 2390.00 | 53.56 | 1.41x |
| long/32 | 839.00 | 38.14 | 516.82 | 61.92 | 1.62x |
| long/64 | 1680.58 | 38.08 | 1135.69 | 56.35 | 1.48x |
| long/128 | 3389.59 | 37.76 | 2707.13 | 47.28 | 1.25x |

---

## Build

### Default

默认构建 `CPU + NVIDIA` 双平台；当环境中检测到 `Python3` 与 `pybind11` 时，CMake 会同步构建 `pybind11` 扩展 `_wginfer` 并输出到 `python/wginfer/`（本机 RTX 4060 Laptop 测试采用 `Release + SM89` 构建）。

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j

# 针对 RTX 40 系列（SM 8.9）定向编译 C++ 核心库 + Python 扩展：
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j4
```

### CPU Only

若只有 CPU，则关闭显卡选项：

```bash
cmake -S . -B build-cmake-cpu -DWGINFER_ENABLE_NVIDIA=OFF -DWGINFER_ENABLE_METAX=OFF
cmake --build build-cmake-cpu -j
```

### MetaX

```bash
cmake -S . -B build-cmake-metax -DWGINFER_ENABLE_METAX=ON
cmake --build build-cmake-metax -j
```

## Python Binding

通过 `cmake --build` 默认已自动生成 `python/wginfer/_wginfer*.so`；若需使用 setuptools 独立打包或安装 wheel，也可执行：

```bash
cd python
python setup.py build_ext --inplace
cd ..
```

## Test

### CTest / C++ 单元测试

```bash
ctest --test-dir build --output-on-failure
```

### CPU

```bash
PYTHONPATH=python python test/test_runtime.py --device cpu
PYTHONPATH=python python test/test_tensor.py --device cpu
PYTHONPATH=python python test/ops/linear.py --device cpu --dtype f32
```

### NVIDIA

```bash
PYTHONPATH=python python test/ops/linear.py --device nvidia
PYTHONPATH=python python test/test_qwen2_runtime.py --device nvidia
PYTHONPATH=python python test/test_qwen3_5_runtime.py --device nvidia
```

### METAX

```bash
PYTHONPATH=python python test/ops/linear.py --device metax
```

### Inference verification

**不推荐使用 CPU 验证**，目前 CPU 端未针对矩阵进行向量化优化，推理速度极度缓慢。

使用 `test_infer.py --test` 可以对比 `Hugging Face Transformers` 与 `wGInfer` 的输出 token 是否一致：

```bash
PYTHONPATH=python python test/test_infer.py --model-type qwen2 --device nvidia --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B --test
```

如果在 `MetaX` 环境中运行，则使用：

```bash
PYTHONPATH=python python test/test_infer.py --model-type qwen2 --device metax --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B --test
```

### Qwen3.5 text-only verification

当前 `Qwen3.5` 主要支持 `text-only` 路径，验证命令示例：

```bash
PYTHONPATH=python python test/test_infer.py --model-type qwen3_5 --device nvidia --model ~/models/Qwen3.5-2B --prompt "你好，请简单介绍一下你自己" --max_steps 32 --test
```

## Web Demo

先安装服务端依赖：

```bash
python -m pip install fastapi uvicorn
```

启动本地聊天服务：

```bash
PYTHONPATH=python python app/chat_server.py --model-type qwen2 --device nvidia --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B
```

然后在浏览器中打开：

```text
http://127.0.0.1:8000/
```

如果需要命令行客户端访问同一个服务，也可以执行：

```bash
PYTHONPATH=python python app/chat_cli.py --url http://127.0.0.1:8000/v1/chat/completions --model wginfer-qwen2
```
