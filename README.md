# wGInfer

## Overview

`wGInfer` 是一个面向大模型本地部署与高性能 GPU 推理的轻量级多平台推理引擎，核心运行时、张量系统、内存复用、模型前向与高性能 CUDA 算子均基于 **C++17 / CUDA** 实现，并通过 `pybind11` 提供统一 Python 接口以及 CLI / OpenAI 兼容聊天服务 / Web 示例。当前默认支持 `CPU + NVIDIA` 双平台，`MetaX` 通过显式编译开关启用。

### 核心能力

- **跨平台 C++ 推理运行时**：统一的设备运行时抽象、张量/存储管理、推理工作区复用与前向调度，支持 `CPU`、`NVIDIA CUDA` 与 `MetaX`。
- **双主力模型家族深度优化（纯文本主链 + `Qwen3.5` 原生多模态）**：
  - **`Qwen2`（以 `DeepSeek-R1-Distill-Qwen-1.5B` 验证）**：完整 C++ 推理主链、多请求**共享 Paged KV Cache 池**、**Ragged/Mixed 批处理前向（`infer_batch`，保留 `B=1` Persistent CUDA Graph 极速路径）**、**Iteration-level Continuous Batching 调度器（Chunked Prefill + KV 水位准入 + LIFO Recompute 抢占）**、自研 Tensor Core **FlashAttention Prefill**（`dh=64/128`）、**Batched Paged Split-KV Flash-Decoding** 与融合 **Paged KV Scatter RoPE**，以及 greedy / top-k / top-p / temperature 采样与 `Transformers` token 对齐。
  - **`Qwen3.5`（支持纯文本 `Qwen3.5-2B` / `Qwen3.5-4B` 与原生多模态 `Qwen3.5-2B`）**：原生支持 `Gated DeltaNet (linear_attention)` 与 `Full Attention (dh=256, partial RoPE)` 混合架构；自研 24 层 C++/CUDA ViT（SM89 Tensor Core `16×64` 变长 FlashAttention + PatchMerger + GPU Embed Scatter）与 **3D interleaved M-RoPE / `rope_delta` Persistent CUDA Graph Decode**，支持单图、多图与视频推理（保留 `load_vision=False` 纯文本模式，自动跳过 `mtp` 权重）；自研 **Chunked Tensor Core GDN Prefill**、融合 **GDN Decode**（`conv1d + QK-L2Norm + 递推状态更新 + Gated RMSNorm`）、4-warp `cp.async` Tensor Core **FlashAttention (`dh=256`)**、融合 **Decode GEMV 算子族**（`gate+up+SwiGLU` / `proj+Add+RMSNorm` / 单阶段 `lm_head+argmax`），Persistent CUDA Graph 将 Decode 单步内核启动数由 `252` 压减至 `134`。
- **SM89 实测达到工业级引擎水平**：在 **RTX 4060 Laptop（SM 8.9, BF16, concurrency=1）** 上，Decode 端到端有效显存带宽利用率达 **91.9%–94.2%**（硬件理论峰值 `256.03 GB/s`）；在 `1k/1k`、`1k/8k`、`8k/1k` 三个典型场景下，`Qwen3.5-2B` 全面超越 `SGLang 0.5.23`（3-0 领先）并相比 `Hugging Face Transformers` 获得 **2.39x–2.40x** 加速，`DeepSeek-R1-Distill-Qwen-1.5B` 吞吐、TPOT 与 P99 ITL 均超越或追平 `SGLang 0.5.23` 并相比 `Transformers` 获得 **1.80x–2.08x** 加速。
- **工程与服务生态**：内置高精度 token 对齐测试、多模态 L2 数值对齐与 SGLang 官方套件（`gsm8k` / `mmmu`）L4 精度验证、C++ 单元测试（CTest）、Serving 风格延迟/吞吐基准脚本（`E2EL / TTFT / TPOT / P99 ITL`）以及 OpenAI 兼容多模态聊天服务（`/v1/chat/completions` + `/v1/models` + `/v1/engine/stats`，`Qwen2` 默认支持多用户异步并发 SSE 流式输出）与 CLI / Web 客户端。

### 多模态能力与服务范围

- **原生 C++/CUDA 视觉路径**：完整实现 24 层 Qwen3.5 ViT（PatchEmbed、2D Vision RoPE、SM89 Tensor Core `16×64` 变长 FlashAttention、2×2 PatchMerger、GPU Embed Scatter）、3D interleaved M-RoPE 索引以及基于 `rope_delta` 的 Persistent CUDA Graph Decode。
- **支持输入模态**：单图、多图及视频（帧列表、numpy `[T, H, W, 3]` 或 `GIF / WebP / APNG` 动图）。
- **OpenAI 兼容多模态服务（[`app/chat_server.py`](app/chat_server.py)）**：
  - 提供 `POST /v1/chat/completions`（流式 / 非流式，支持 `temperature=0.0` 自动映射为 greedy、`chat_template_kwargs`）、`GET /v1/models` 与 `GET /v1/engine/stats`；`Qwen2` 默认启用多用户 Continuous Batching（异步并发 SSE 流式输出、断连自动回收 KV 页）。
  - 支持 `image_url`（`data:` base64 / `file://` / 本地路径 / `http(s)`）、`image`、`video`、`video_url`；对纯文本模型发送多模态请求会返回 HTTP `400`。
  - 默认 `--max-image-pixels 1003520` 对超大分辨率图像按总像素等比限幅，避免在 8 GiB 显存上 OOM（设为 `0` 可关闭）。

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

## NVIDIA Benchmark（RTX 4060 SM 8.9）

- **硬件**：`NVIDIA GeForce RTX 4060 Laptop GPU`（8 GiB GDDR6, SM 8.9, 256.03 GB/s）
- **软件版本**：`CUDA 13.0.88`、`PyTorch 2.14.1+cu130`、`Transformers 5.19.0`、`SGLang 0.5.23`

### 1. 性能测试

#### 1.1 纯文本（`wGInfer` vs `SGLang` vs `Transformers`）

- **测试口径**：BF16 精度、单并发（`concurrency=1`）、Greedy 解码（`top_k=1, top_p=1.0, temperature=1.0`）、固定随机输入（`--dataset random --seed 42 --ignore-eos`），`SGLang 0.5.23` 启用 `--attention-backend flashinfer --sampling-backend flashinfer`。
- **测试用例**：`1k/1k`（`ISL=1024, OSL=1024`）、`1k/8k`（`ISL=1024, OSL=8192`）、`8k/1k`（`ISL=8192, OSL=1024`）。
- **公平性备注**：
  - `wGInfer` 与 `SGLang 0.5.23` 在三个场景上均采用相同的 `--warmup 1 --repeat 2` 全长预热与两次测量。
  - `Transformers` 基线使用相同 `seed=42` 输入：在 `1k/1k` 与 `8k/1k` 上执行 `osl=16` 短预热 + `--repeat 2` 测量；在耗时较长的 `1k/8k` 上执行 `osl=16` 短预热 + `--repeat 1` 完整 `8192` 步采样。另注当前环境中未安装 `causal_conv1d` 与 `flash-linear-attention`，故 `Transformers` 的 `Qwen3.5` 线性注意力层回退至其 PyTorch 参考实现。

##### `Qwen3.5-2B` 三方对比结果（BF16）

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

##### `DeepSeek-R1-Distill-Qwen-1.5B`（`Qwen2`）三方对比结果（BF16）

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

纯文本基准复现命令：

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

#### 1.2 多模态（`Qwen3.5-2B`, `wGInfer` vs `SGLang` vs `Transformers`）

- **测试口径**：BF16 精度、单并发（`concurrency=1`）、Greedy 解码、固定生成 `OSL=128`（`--warmup 1 --repeat 3 --ignore-eos --include-preprocess`）；三方均从内存 `PIL.Image` / `np.ndarray` 起计并包含 `AutoProcessor` 预处理耗时（无 HTTP 与 base64 编解码开销）。
- **引擎配置与硬件状态**：`SGLang 0.5.23` 使用 `sglang.Engine`（`disable_radix_cache=True`、`stream_interval=1`、`attention_backend=flashinfer`、`sampling_backend=flashinfer`、`cuda_graph_max_bs_decode=1`）。三轮引擎之间均冷却 **`60 s`**，实测全部处于 **`P0 @ 8001 MHz`**（`wGInfer` 起始 `41°C` / 负载 `51–59°C`；`SGLang` 起始 `43°C` / 负载 `60–66°C`；`Transformers` 起始 `45°C` / 负载 `53–64°C`）。

| Case (`Vis / Prompt`) | 推理引擎 | Output (tok/s) | Mean E2E (ms) | Mean TTFT (ms) | Mean TPOT (ms) | P99 ITL (ms) | `wGInfer` 对比加速 / 降延 |
|---|---|---:|---:|---:|---:|---:|---|
| **`img_448x336`** (`140 / 162`) | **`wGInfer`** | **62.00** | **2064.60** | 66.16 | **15.74** | **15.88** | — |
| `img_448x336` (`140 / 162`) | `SGLang 0.5.23` | 56.83 | 2252.25 | **63.06** | 17.24 | 18.07 | 吞吐 **+9.09%**，TPOT **-8.71%**，P99 ITL **-12.13%**（TTFT `+4.91%`） |
| `img_448x336` (`140 / 162`) | `Transformers` | 23.04 | 5554.52 | 125.76 | 42.75 | 49.29 | **2.69x** 吞吐，TTFT **1.90x** 更快，P99 ITL **3.10x** 更低 |
| **`img_1024x768`** (`768 / 791`) | **`wGInfer`** | **55.54** | **2304.66** | 303.00 | **15.76** | **15.91** | — |
| `img_1024x768` (`768 / 791`) | `SGLang 0.5.23` | 54.93 | 2330.39 | **142.03** | 17.23 | 18.04 | 吞吐 **+1.12%**，TPOT **-8.53%**，P99 ITL **-11.77%**（TTFT `+113.33%`） |
| `img_1024x768` (`768 / 791`) | `Transformers` | 15.53 | 8244.04 | 384.19 | 61.89 | 75.21 | **3.58x** 吞吐，TTFT **1.27x** 更快，P99 ITL **4.73x** 更低 |
| **`multi_img_2`** (`236 / 265`) | **`wGInfer`** | **61.00** | **2098.49** | 102.79 | **15.71** | **15.86** | — |
| `multi_img_2` (`236 / 265`) | `SGLang 0.5.23` | 56.52 | 2264.51 | **81.67** | 17.19 | 17.89 | 吞吐 **+7.91%**，TPOT **-8.57%**，P99 ITL **-11.35%**（TTFT `+25.86%`） |
| `multi_img_2` (`236 / 265`) | `Transformers` | 23.16 | 5527.94 | 143.40 | 42.40 | 63.53 | **2.63x** 吞吐，TTFT **1.39x** 更快，P99 ITL **4.01x** 更低 |
| **`video_8f`** (`98 / 138`) | **`wGInfer`** | **62.26** | **2056.01** | **61.30** | **15.71** | **15.82** | — |
| `video_8f` (`98 / 138`) | `SGLang 0.5.23` | `N/A*` | `N/A*` | `N/A*` | `N/A*` | `N/A*` | — |
| `video_8f` (`98 / 138`) | `Transformers` | 22.04 | 5807.89 | 120.60 | 44.78 | 68.11 | **2.82x** 吞吐，TTFT **1.97x** 更快，P99 ITL **4.31x** 更低 |

`wGInfer` 多模态 TTFT 阶段耗时拆解（`P0 @ 8001 MHz`）：

| Case (`Vis / Prompt`) | `prep` (ms) | `ViT` (ms) | `scatter` (ms) | `Prefill` (ms) | TTFT 合计 (ms) |
|---|---:|---:|---:|---:|---:|
| `img_448x336` (`140 / 162`) | 13.93 | 21.09 | 0.18 | 30.62 | 66.16 |
| `img_1024x768` (`768 / 791`) | 22.65 | 180.56 | 0.84 | 98.20 | 303.00 |
| `multi_img_2` (`236 / 265`) | 27.88 | 32.85 | 0.29 | 41.43 | 102.79 |
| `video_8f` (`98 / 138`) | 15.62 | 15.63 | 0.33 | 29.44 | 61.30 |

> 注：
> 1. `*` `video_8f` 说明：当前环境中 `SGLang 0.5.23`（`qwen_vl.py`）对内存 `np.ndarray` 视频返回 `video_metadata=[None]`，会被 `Transformers 5.19.0` 的 `StrictDataclassFieldValidationError` 拒绝，故 `video_8f` 仅对比 `wGInfer` 与 `Transformers`（未改写第三方库或改用 `.mp4` 路径以保持三方输入口径一致）。
> 2. **多模态对比结论**：`wGInfer` 在全部三个可比图像场景的 **Output 吞吐（`+1.12%`–`+9.09%`）、E2E、TPOT（`-8.53%`–`-8.71%`）与 P99 ITL（`-11.35%`–`-12.13%`）上领先 `SGLang 0.5.23`**，显存占用仅 `4448–4602 MiB`（`SGLang` 为 `6207–6299 MiB`）；高分辨率 `img_1024x768`（`3072` ViT patches）的首字延迟 `TTFT` 上 `SGLang` 更快（`142.03 ms` vs `303.00 ms`）。
> 3. **SM89 Tensor Core ViT FlashAttention 收益**：引入 4-warp `16×64` Tensor Core `vision_varlen_attention_tc64_kernel` 后，高分辨率 `img_1024x768` ViT 耗时在早先 `P4 @ 6001 MHz` 状态下即由标量版 `2368.45 ms` 降至 `357.46 ms`（`6.63x`）；而在本节 `P0 @ 8001 MHz` 下进一步达到 `180.56 ms`。
> 4. **纯文本零回退验证**：同一 `P4 @ 6001 MHz` 状态下运行纯文本 `1k/1k`，`load_vision=False`（`TPOT = 21.15 ms`）与 `load_vision=True`（`TPOT = 21.22 ms`）几乎一致，维持当时活跃 DRAM 峰值（`192.03 GB/s`）的 **94.1%**。

多模态基准复现命令（建议不同引擎间间隔冷却 `60 s`）：

```bash
PYTHONPATH=python python test/benchmark_multimodal.py --backend-only wginfer --device nvidia --model ~/models/Qwen3.5-2B --osl 128 --warmup 1 --repeat 3 --ignore-eos --include-preprocess
# 若 FlashInfer JIT 编译需查找 libcuda stub，可追加 LIBRARY_PATH=$CONDA_PREFIX/lib/stubs
PYTHONPATH=python python test/benchmark_multimodal.py --backend-only sglang --device nvidia --model ~/models/Qwen3.5-2B --cases img_448x336 img_1024x768 multi_img_2 --osl 128 --warmup 1 --repeat 3 --ignore-eos --include-preprocess
PYTHONPATH=python python test/benchmark_multimodal.py --backend-only hf --device nvidia --model ~/models/Qwen3.5-2B --osl 128 --warmup 1 --repeat 3 --ignore-eos --include-preprocess
```

#### 1.3 多用户并发吞吐（Qwen2 Continuous Batching vs SGLang 0.5.23）

- **统一测试口径**：`DeepSeek-R1-Distill-Qwen-1.5B`（BF16）、`ISL=256, OSL=128`、相同 `seed=42` 随机 prompt、Greedy（`ignore_eos=True`）、`max_batch_size=32, max_num_batched_tokens=1024, chunked_prefill_size=512`，两引擎之间冷却 **`60 s`**。
- **引擎配置与硬件状态**：
  - `wGInfer`：`kv_page_size=16, kv_pool_pages=2048`（`896.0 MiB` 共享 KV 池）；实测 **`P0 @ 8001 MHz`**，加载显存 `4515/8188 MiB`（`41°C`），压测结束 `4617/8188 MiB`（`56°C`）。
  - `SGLang 0.5.23`：`sglang.Engine`（`attention_backend=flashinfer`、`sampling_backend=flashinfer`、`disable_radix_cache=True`、`stream_interval=1`、`mem_fraction_static=0.72`、`max_running_requests=32`、`chunked_prefill_size=512`、`max_prefill_tokens=1024`、`context_length=8192`、`cuda_graph_max_bs_decode=32`）；实测 **`P0 @ 8001 MHz`**，加载显存 `6127/8188 MiB`（`48°C`），压测结束 `6151/8188 MiB`（`61°C`）。

| Concurrency | Engine | Output (tok/s) | Speedup vs C=1 | Wall (ms) | Mean TTFT (ms) | P95 TTFT (ms) | Mean TPOT (ms) | P95 TPOT (ms) | wGInfer vs SGLang |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | **wGInfer** | **71.81** | **1.00x** | 1782.5 | 29.1 | 29.1 | 13.80 | 13.80 | — |
| 1 | SGLang 0.5.23 | 72.89 | 1.00x | 1756.0 | 33.5 | 33.5 | 13.56 | 13.56 | 0.99x (-1.5%), TPOT +0.24ms |
| **2** | **wGInfer** | **137.77** | **1.92x** | 1858.2 | 53.7 | 53.7 | 14.21 | 14.21 | — |
| 2 | SGLang 0.5.23 | 145.85 | 2.00x | 1755.3 | 56.0 | 56.2 | 13.38 | 13.38 | 0.94x (-5.5%), TPOT +0.83ms |
| **4** | **wGInfer** | **265.36** | **3.70x** | 1929.5 | 108.7 | 108.8 | 14.33 | 14.33 | — |
| 4 | SGLang 0.5.23 | 279.08 | 3.83x | 1834.6 | 85.5 | 112.6 | 13.77 | 14.07 | 0.95x (-4.9%), TPOT +0.57ms |
| **8** | **wGInfer** | **470.01** | **6.55x** | 2178.7 | 179.5 | 262.6 | 15.59 | 16.11 | — |
| 8 | SGLang 0.5.23 | 520.24 | 7.14x | 1968.3 | 141.2 | 215.3 | 14.38 | 15.00 | 0.90x (-9.7%), TPOT +1.20ms |
| **16** | **wGInfer** | **846.14** | **11.78x** | 2420.4 | 296.5 | 463.1 | 16.45 | 17.76 | — |
| 16 | SGLang 0.5.23 | 910.19 | 12.49x | 2250.1 | 248.6 | 438.8 | 15.75 | 17.22 | 0.93x (-7.0%), TPOT +0.70ms |
| **32** | **wGInfer** | **1310.81** | **18.25x** | 3124.8 | 541.8 | 932.6 | 19.81 | 22.76 | — |
| 32 | SGLang 0.5.23 | 1459.92 | 20.03x | 2805.6 | 464.2 | 835.5 | 18.42 | 21.35 | 0.90x (-10.2%), TPOT +1.39ms |

> 说明：
> 1. 在 `C=1..32` 全档位上，`wGInfer`（无抢占、重复 prompt 批次隔离 32 token 逐位一致且零 KV 页泄漏）达到 **`SGLang 0.5.23` 聚合吞吐的 `90%–99%`**，同时少占约 **`1.5 GiB`** 显存（`4515–4617 MiB` vs `6127–6151 MiB`）；`C=1/2` 下 `wGInfer` Mean TTFT 更低（`29.1` vs `33.5 ms`、`53.7` vs `56.0 ms`）。
> 2. **差距来源与口径备注**：当前 Phase 1 的 `wGInfer` 仅对 `B=1` 捕获 Persistent CUDA Graph，`B>=2` 均走 eager batched kernel 发射路径；而 `SGLang 0.5.23` 默认捕获了覆盖至 `BS=32` 的多 batch Decode CUDA Graph，因此在 `C=2..32` 上每步 Decode 快约 `0.57–1.39 ms`（总吞吐领先 `4.9%–10.2%`）。此外，`wGInfer` 直接返回 token ID，而 `SGLang` 包含异步 detokenizer 进程开销。

复现命令：

```bash
# 仅评测 wGInfer
PYTHONPATH=python python test/benchmark_continuous_batching.py \
  --backend wginfer --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B --device nvidia \
  --isl 256 --osl 128 --concurrencies 1 2 4 8 16 32

# 同口径对比 wGInfer vs SGLang 0.5.23（中间冷却 60s）
PYTHONPATH=python python test/benchmark_continuous_batching.py \
  --backend both --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B --device nvidia \
  --isl 256 --osl 128 --concurrencies 1 2 4 8 16 32 --cooldown 60
```

### 2. 精度验证（任务级）

直接使用环境内安装的 **`SGLang 0.5.23` 官方评测套件**（`python -m sglang.test.run_eval`）通过 OpenAI `/v1/chat/completions` 接口，按**纯文本**与**带视觉**分开对 `wGInfer` 与 `SGLang 0.5.23` 进行同口径任务级精度验证（`Qwen3.5-2B`, BF16）：

| 评测维度 | Benchmark（样本数） | 推理引擎 | Score (正确题数) | Total Latency (s) | Output Throughput (token/s) | 逐题一致性（`wGInfer` vs `SGLang`） |
|---|---|---|---:|---:|---:|---|
| **纯文本** | `gsm8k`（30 题，5-shot） | **`wGInfer`** | **`0.767`** (`23/30`) | 120.648 | 61.352 | `10/30` 回复完全一致，**`27/30` 判分一致** |
| 纯文本 | `gsm8k`（30 题，5-shot） | `SGLang 0.5.23` | `0.667` (`20/30`) | **112.870** | **61.620** | （`20` 均对，`7` 均错，`3` 仅 `wGInfer` 对） |
| **带视觉** | `mmmu`（30 题，VLM） | **`wGInfer`** | `0.467` (`14/30`) | **217.238** | **62.360**（**+10.6%**） | `5/30` 回复完全一致，**`27/30` 判分一致** |
| 带视觉 | `mmmu`（30 题，VLM） | `SGLang 0.5.23` | **`0.500`** (`15/30`) | 231.885 | 56.381 | （`13` 均对，`14` 均错，`1` 仅 `wGInfer` 对，`2` 仅 `SGLang` 对） |

> 评测口径与 GPU 状态说明：
> - **统一采样与模板参数**：`--num-threads 1 --max-tokens 512 --temperature 0.0 --chat-template-kwargs '{"enable_thinking": false}'`。
> - **MMMU 离线子集口径**：`MMMUVLMEval` 将 `MMMU/MMMU` 各学科按 `id` 字典序排列并取 `order[:30]`，对应 `Accounting` 验证集全部 30 题（与完整 30 学科拼接排序的 `order[:30]` 完全一致，离线通过 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` 加载）；30 张图片最大尺寸为 `741×619`（`458,679 px`），**`0/30` 触发 `--max-image-pixels 1003520` 缩放**。
> - **服务配置与显存占用**：`SGLang 0.5.23` 启动参数为 `--attention-backend flashinfer --sampling-backend flashinfer --mem-fraction-static 0.72 --max-running-requests 1 --context-length 8192 --cuda-graph-max-bs-decode 1 --trust-remote-code`（多模态视觉注意力默认使用 `triton_attn`）；`wGInfer` 与 `SGLang` 闲置常驻显存分别为 **`4518 MiB`** 与 `6201 MiB`，负载态 GPU 实测运行于 **`P0 @ 8001 MHz`**。

任务级精度验证复现命令：

```bash
# 启动 OpenAI 兼容多模态聊天服务（示例端口 18088）
PYTHONPATH=python python app/chat_server.py --model-type qwen3_5 --device nvidia --model ~/models/Qwen3.5-2B --host 127.0.0.1 --port 18088 --served-model-name Qwen3.5-2B

# 使用 SGLang 官方 sglang.test.run_eval 分别运行纯文本 gsm8k 与视觉 mmmu（30 题）
python -m sglang.test.run_eval --base-url http://127.0.0.1:18088 --model Qwen3.5-2B --eval-name gsm8k --gsm8k-data-path <path/to/gsm8k_test.jsonl> --num-examples 30 --num-threads 1 --max-tokens 512 --temperature 0.0 --chat-template-kwargs '{"enable_thinking": false}'
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -m sglang.test.run_eval --base-url http://127.0.0.1:18088 --model Qwen3.5-2B --eval-name mmmu --num-examples 30 --num-threads 1 --max-tokens 512 --temperature 0.0 --chat-template-kwargs '{"enable_thinking": false}'
```

---

## Roadmap

当前长期维护和持续优化两条模型路线：`Qwen2`（`DeepSeek-R1-Distill-Qwen-1.5B`）与 `Qwen3.5`（`Qwen3.5-2B` / `Qwen3.5-4B` 纯文本 + `Qwen3.5-2B` 原生多模态推理路径）。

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
| Benchmark / CLI / Web / Chat Server | P1 | ✅ | 离线基准脚本、OpenAI 兼容多模态聊天服务（`/v1/models`）、Web 与 CLI 已具备 |
| Paged Attention | P2 | △ | `Qwen2` 已实现共享多请求 `KVPagePool`、原子跨请求块预留与 Batched Paged Flash-Decoding（`Qwen3.5` Phase 2 待接入） |
| Engine / Scheduler abstraction | P1 | △ | `ContinuousBatchingEngine` 已在 `Qwen2` 落地（迭代级调度、Chunked Prefill、KV 水位准入、LIFO 抢占）；`Qwen3.5` Phase 2 待接入 |
| Request state management | P1 | △ | `RequestHandle` 同步/异步流式状态、请求取消与断连 KV 回收已在 `Qwen2` 落地 |
| Continuous batching | P1 | △ | `Qwen2` 端到端多用户 Continuous Batching 已落地；`Qwen3.5` Phase 2 待接入 |
| Chunked prefill | P1 | △ | `Qwen2` 分块 Prefill + Decode 混合批处理已落地；`Qwen3.5` Phase 2 待接入 |
| 多用户 Async 服务 | P1 | △ | `app/chat_server.py` 已支持 `Qwen2` 异步多用户并发 SSE 流式输出、断连回收与 `/v1/engine/stats`；`Qwen3.5` 暂保留串行锁（Phase 2 接入） |
| Prefix cache / prompt reuse | P2 | ❌ | 适合在服务层引入，提高重复 prompt 吞吐与时延 |
| Quantized inference runtime support | P2 | ❌ | 后续支持权重量化加载、管理与量化推理路径 |

### 算子层

| Topic | Priority | Status | Notes |
|---|---|:---:|---|
| Embedding / Linear / Add / Argmax | P0 | ✅ | CPU / NVIDIA / MetaX 基础算子完备（NVIDIA 稠密矩阵复用 cuBLASLt） |
| RMSNorm / RoPE / SwiGLU | P0 | ✅ | 已覆盖 `Qwen2` 与 `Qwen3.5`（含 partial 3D interleaved M-RoPE）主路径 |
| Self-Attention / GQA | P0 | ✅ | Tensor Core FlashAttention Prefill、Split-KV / Batched Paged Flash-Decoding（`batched_paged_decode_attention`）与融合 Paged KV Scatter RoPE（`split_qkv_rope_paged`） |
| Qwen3.5 相关算子 | P0 | ✅ | Causal Conv1D / Chunked GDN Prefill / 融合 GDN Decode / Gated RMSNorm / ViT Tensor Core FlashAttention / PatchMerger / Embed Scatter |
| 更高阶 Fused Ops | P1 | ✅ | Decode 阶段融合 GEMV（SwiGLU / Add+RMSNorm / 1-stage Argmax）与线性注意力融合已落地 |
| CUDA Kernel 持续优化 | P1 | △ | SM89 单并发已达 91.9%–94.2% DRAM 峰值，`Qwen2` 多并发 Batched Paged Decode / Scatter RoPE 已落地；后续可继续探索多 batch CUDA Graph Capture、`Qwen3.5` 批处理内核及 `dh=256` Prefill 寄存器压力优化 |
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
| `Qwen2` | Continuous Batching（Ragged / Mixed 批处理） | P1 | ✅ | `infer_batch` + 共享 Paged KV 池 + Chunked Prefill + 多用户异步服务（保留 `B=1` CUDA Graph 快路径） |
| `Qwen3.5` | Config 解析与层类型识别 | P0 | ✅ | `linear_attention` / `full_attention` 混合结构，按需/可选加载 `vision`（`load_vision=False`），自动跳过 `mtp` |
| `Qwen3.5` | C++ 主推理链路与对齐 | P0 | ✅ | 全 C++ 后端 + CUDA Graph，`Qwen3.5-2B/4B` 多步 greedy 与 HF 严格对齐 |
| `Qwen3.5` | Cache / 状态管理 | P0 | ✅ | full-attention KV cache 与 linear-attention conv/recurrent state 管理 |
| `Qwen3.5` | SM89 性能优化 | P1 | ✅ | `1k/1k`、`1k/8k`、`8k/1k` 全部指标 3-0 超越 `SGLang 0.5.23` |
| `Qwen3.5` | 多模态支持（图像 / 多图 / 视频） | P1 | ✅ | 原生 C++/CUDA ViT + Tensor Core FlashAttention + 3D M-RoPE + OpenAI 服务，完成 L2 对齐与 L4 `gsm8k`/`mmmu` 评测 |
| `Qwen3.5` | Continuous Batching（Phase 2） | P1 | ❌ | 待支持 GDN 状态池化 + Full-Attn Paged KV 池 + 多模态并发调度 |
| `Qwen3.5` | 量化推理支持 | P2 | ❌ | 后续接入 W4A16 / FP8 等量化权重推理路径 |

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

```bash
PYTHONPATH=python python test/test_infer.py --model-type qwen3_5 --device nvidia --model ~/models/Qwen3.5-2B --prompt "你好，请简单介绍一下你自己" --max_steps 32 --test
```

### Qwen3.5 多模态对齐验证

用于本地模型前向数值与输出对齐回归检查（benchmark 与任务级精度评测命令见 `## NVIDIA Benchmark`）：

```bash
# 端到端图像 / 多图 / 视频对齐（vs Hugging Face Transformers）
PYTHONPATH=python python test/test_multimodal_infer.py --device nvidia --model ~/models/Qwen3.5-2B --test
```

### Continuous Batching 自动化测试

```bash
PYTHONPATH=python python test/test_qwen2_batch.py
PYTHONPATH=python python test/test_continuous_batching.py
PYTHONPATH=python python test/test_chat_server_concurrency.py
PYTHONPATH=python python test/test_suite.py
```

## Web Demo

先安装服务端依赖：

```bash
python -m pip install fastapi uvicorn
```

启动本地聊天服务（`Qwen2` 默认启用多用户 Continuous Batching 与异步并发 SSE 流式输出，可通过 `GET /v1/engine/stats` 查看实时 KV 池与批处理统计）：

```bash
PYTHONPATH=python python app/chat_server.py --model-type qwen2 --device nvidia --model ~/models/DeepSeek-R1-Distill-Qwen-1.5B

# 可选 Continuous Batching 调优参数：
#   --kv-page-size <int>             KV cache 页大小（token 数）
#   --kv-pool-pages <int>            共享 KV 池总页数（0 表示自动）
#   --max-batch-size <int>           单步最大并发请求数（默认 32）
#   --max-num-batched-tokens <int>   单步最大调度 token 数（默认 1024）
#   --chunked-prefill-size <int>     Chunked Prefill 单步分块上限（默认 512）
#   --disable-continuous-batching    关闭 Continuous Batching 调度器
```

然后在浏览器中打开：

```text
http://127.0.0.1:8000/
```

如果需要命令行客户端访问同一个服务，也可以执行：

```bash
PYTHONPATH=python python app/chat_cli.py --url http://127.0.0.1:8000/v1/chat/completions --model wginfer-qwen2
```
