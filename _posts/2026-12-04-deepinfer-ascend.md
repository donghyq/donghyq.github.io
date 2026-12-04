---
layout: post
title: "DeepSeek DeepInfer 与国产算力适配解析"
date: 2026-12-04 10:00:00 +0800
categories: [LLM Infra, DeepSeek]
tags: [deepinfer, deepseek, ascend, moe, kv-cache, pd-disaggregation, speculative-decoding]
description: "照着仓库源码拆一遍 DeepInfer：CED 架构下 YOCO 截断到底省了什么、MegaMoE/MegaGate/Mega-MHC 融的是哪几步、DSpark 如何分配验证预算、ZOS 与 DP 相位投票怎么保证不卡死，以及昇腾 950DT 上从 TileLang 到 1GiB 大页 KV 的四个适配点。"
toc: true
---

> 本文的机制描述尽量落在仓库里的具体文件上，而不是二手解读。外部来源（研报、媒体、Discussion）的数据都在正文里标了出来；仓库口径的结论给的是代码路径或 `doc/inference_deployment_qa.md`。

## 目录

**Part I — 背景与系统边界**

1. [长上下文稀疏 MoE 的四个物理约束](#ch1)
2. [开源边界：引擎开源，存储与负载均衡没开源](#ch2)
3. [一次请求经历的全链路](#ch3)

**Part II — 显存拓扑与计算融合**

4. [两类缓存：分页 Block 与按序列的 State Ring](#ch4)
5. [YOCO 截断：CED 结构下到底省掉哪部分计算](#ch5)
6. [落盘粒度、命中策略与回退](#ch6)
7. [Engram：按词表分片的单边 RDMA 预取](#ch7)
8. [Mega 系列：融的是哪几步](#ch8)
9. [DSpark：全局验证预算，按接受率分配](#ch9)

**Part III — 异步调度与大规模并行**

10. [ZOS：把后处理挪到下一步](#ch10)
11. [DP 相位共识：两轮 all-reduce 投票](#ch11)
12. [EPLB 与确定性](#ch12)

**Part IV — 国产卡适配**

13. [双后端是怎么落地的](#ch13)
14. [昇腾 950DT 的四个系统级适配](#ch14)
15. [生产数字与单位经济](#ch15)
16. [硬件约束、代际分化与外溢](#ch16)

---

<a id="ch1"></a>
## 1. 长上下文稀疏 MoE 的四个物理约束

在重度 Agent 业务里，`DeepSeek-V4.1-Flash` 的线上平均输入长度到了 **77K–98K Tokens**（[晨会纪要](https://stock.finance.sina.com.cn/stock/view/paper.php?symbol=sh000001&reportid=846316320137)）。这个量级下，把单卡 GEMM 峰值算力再抬一档，几乎不会线性变成吞吐，因为系统同时被四件事卡着：

1. **长序列 Prefill 的计算与状态占用**。V4.1 把单 token 的 KV 压到了 FP4 量级，但 100K 输入仍然要逐 token 走完前半段的所有层，并把状态写进分页 KV 和滑动窗口缓存。
2. **小 batch Decode 的主机侧开销**。解码单步的计算时间极短，如果 CPU 侧组批、序列状态更新、碎片化 kernel launch 还在关键路径上，它们会直接吃掉相当比例的端到端延迟。
3. **Wide-EP 下的专家负载倾斜**。64–128 卡专家并行时，路由分布不均会让承载热点专家的少数卡成为全局同步点的决定者。
4. **跨平台软件栈折损**。同一份模型代码从 CUDA 搬到 NPU，算子融合度、通信原语、内存分配粒度的差异会直接把有效算力打下来。

通用推理框架要在模型定义、KV 管理与调度器之间留松耦合接口，才能兼容几百种 HF 结构。代价是：跨层 KV 复用、模型专属投机草稿、算子大融合、硬件专属通信优化，这四件事没办法在同一条执行链路上一起做完。

<a id="ch2"></a>
## 2. 开源边界：引擎开源，存储与负载均衡没开源

DeepInfer 的思路是**放弃多模型通用性，围绕单个旗舰模型做端到端协同设计**。

2026 年 10 月 20 日以 Apache-2.0 开源（最初主要基于 vLLM 构建，参考了 SGLang 与 TensorRT-LLM 的设计），11 月 28 日更新了昇腾 950DT 与 SM100 的推理代码。仓库当前只支持 `DeepSeek-V4.1-Flash`（默认权重 `deepseek-ai/DeepSeek-V4.1-Flash-1017`），对外入口只有离线推理的 `LLM.generate()`。

![图 1｜开源与未开源的边界](/assets/img/posts/deepinfer-ascend/fig-1-1-scope.svg)

README 把缺口写得很直白，只有三行：一个 KV cache 系统、VE/Prefill/Decode 分离编排、跨 DP 副本的负载均衡。`doc/inference_deployment_qa.md` 则把这三项具体化了：

| 层次 | 仓库里有什么 | 生产系统里另外还有什么 |
| --- | --- | --- |
| **模型与权重** | V4.1-Flash 完整实现：CED 双段结构、MLA + 稀疏索引、MoE、Engram、mHC、DFlash 草稿模块 | 线上持续更新的内部草稿模型权重 |
| **执行引擎** | `LLMEngine`、C++ `Scheduler`、ZOS、DSpark 变长验证、SWA Bounded Replay、EPLB | 在线 Entrypoint、API 层、四个 LB（P/D/VE/EP）、自动扩缩 |
| **KV Cache** | 128 token/block 的分页池；每序列一个固定 StateBlock（SWA、压缩边界累加器） | 3FS 专用集群（约 100 PiB SSD）存分页 Block KV；SWA 单副本驻留本机 host 内存；Entrypoint 内存目录 + 400G VLAN 回拉 |
| **P/D 分离** | 引擎侧 `PROMPT` / `COMPLETION` 两种角色，状态序列化的基础接口 | 完整的 E/P/D 编排、CE 停机保护期转发、EP 故障后重定 EP size |

> 官方文档给的单位经济是：单集群每天 155 万亿 Tokens；闲时价格下每加速器小时 SM100 为 47.5 美元、950DT-PC16 UBL128 为 17.6 美元（`doc/inference_deployment_qa.md`）。这两个数后面第 15 节要用。

<a id="ch3"></a>
## 3. 一次请求经历的全链路

一条请求在引擎内部按三个阶段推进，每个阶段都对应一处「开源 / 闭源」的接缝。

**阶段一：相位投票 + Chunked Prefill。** 每一步执行前，C++ 调度器要决定全组做 Prefill 还是 Decode，这个决定靠 DP 组内的两轮 all-reduce 投票完成（第 11 节）。进入 Prefill 后，长 Prompt 会被切成 chunk。

这里要说清一件事：**开源调度器按 token 预算切，不按时间预算切**。`csrc/engine/scheduler.hpp` 里的约束就两条——单步 token 数不超过 `max_num_batched_tokens`（CP > 1 时按 `cp_align = 2 × cp_size` 对齐），以及单步 KV 总长不超过 `prefill_max_sum_seqlen_k`（默认 2M）。而且 `chunked_prefill` 默认是 `False`，此时 `max_num_batched_tokens` 必须不小于 `max_model_len`，否则启动就报错、超长请求直接拒收。

带时间预算的切分在闭源侧的 Prefill Load Balancer 里：每一步给一个 `compute_quota_limit`（纳秒），用一个拟合好的二次代价模型 `cost(q, c)`（`q` 是本步 query token 数、`c` 是已算前缀长度）反解出「恰好用完预算」的 `q`，同时不超过 32,768 的 token 上限，并对 DP 组做一次 all-reduce MIN 把预算压到最紧的那个 rank。仓库里的 `FlopsEstimator` 只服务于 MFU 统计，不参与切分决策——这点很容易被二手文章写反。

**阶段二：Decode 异步流水线与 Device Graph。** 第 `t+1` 步的前向提交之后，CPU 才开始做第 `t` 步的后处理（第 10 节）。固定 shape 的解码算子、target sampling 与投机验证被捕获进 Device Graph，把主机侧启动开销移出关键路径。

**阶段三：DSpark 投机与 EPLB 周期重排。** 每步解码用草稿模块生成候选 token，由置信度预测头决定验证预算怎么分（第 9 节）；同时按滑动窗口统计 Wide-EP 各专家的命中频次，到达周期后原地重排权重（第 12 节）。

<a id="ch4"></a>
## 4. 两类缓存：分页 Block 与按序列的 State Ring

> 把 V4.1 的缓存简化成「一个大 KV 池」是读不懂这个引擎的。显存里实际并存两种生命周期完全不同的结构：按 token 分页、可跨请求复用的 Block，和按序列占槽、长度恒定的 State。

**分页 Block 池**沿用 PagedAttention 的机制，只是块更大：`resolved_tokens_per_block` 固定返回 128（`deepinfer/model_executor/model_metadata_utils.py`），块内还有 128 字节的对齐要求（MXFP8 / 稀疏 FP4 的 block 布局）。池里有两类张量：

- `ca_cache`：压缩后的主 KV，形状 `[num_blocks, block_size // ratio, 1, bytes_per_token]`。V4.1 每 token 存 `[data | scale]`，per-16 FP4 时 288 字节，MXFP8 时 528 字节。
- `ica_cache`：稀疏索引用的 K，形状同上但 `bytes_per_token = index_head_dim // 2 + index_head_dim // 32`（FP4 数据 + per-32 的 UE8M0 scale）。它服务 `DeepSelect` 的块级 top-k，注意力主路径的复杂度随之从「随上下文长度」变成「随 top-k」。

**State 池**是每条序列占一个固定 slot，slot 数 = `1.2 × max_num_seqs + 1`。每个 slot 是一个 `StateBlock`（`deepinfer/worker/cache_engine.py`），从头到尾分成两段：

- **stored region**：需要跨请求持久化的 SWA 窗口，V4.1 存前 20 层，每 token 528 字节（512B FP8 数据 + 16B UE8M0 scale）。
- **dropped region**：consumer 层的 SWA（不落盘，靠 prefill 重算）与压缩窗口的累加器 `ca_state` / `ica_state`。

关键在 ring 长度：`swa_cache` 的长度是 `window_size + 回溯余量`，`ca_state` / `ica_state` 的长度是 `压缩比 + 回溯余量 - 1`，**都是常数，与上下文长度无关**。这就是为什么 100K 输入不会把 state 撑爆——真正随长度线性增长的只有分页 Block 池。

![图 2｜两类缓存与 StateBlock 的内部布局](/assets/img/posts/deepinfer-ascend/fig-3-1-cache-layout.svg)

<a id="ch5"></a>
## 5. YOCO 截断：CED 结构下到底省掉哪部分计算

`V4.1-Flash` 是 40 层的 CED（Causal Encoder-Decoder）结构：前 20 层 encoder、后 20 层 decoder，MOE 与稀疏注意力都在其中；总参数 552B，Prefill 激活约 8B、Decode 激活约 16B。

层级 KV 复用的机制（YOCO / CSA2）决定了数据流：

- **encoder 层**是 KV 源。它对全部输入 token 做完整前向，写全局 Block KV，同时产出一份共享 hidden。
- **decoder 层**不再为长上下文生成独立的全局 KV。按照跨层拓扑（`v4_modules/cross_layer.py` 的 `SharedLayerTopology` 与 `n_packed_heads`），decoder 的 Block KV 由最后一层 encoder 的 hidden 投影得到；decoder 自身只算**滑动窗口注意力（SWA）**。

于是产生一个很具体的浪费：假设输入 100,000 个 token。encoder 必须算满 100,000 行，这没办法；但 decoder 层在后续解码中只会读靠近生成位置的有限窗口。如果按常规做法把 100,000 行 hidden 全送进 decoder 做 Prefill，前面那 99,866 行既不写 Block KV，也不会被任何窗口读到。

官方文档给了一个量化口径：精确重建 decoder 的 SWA，等价于把最后 **128 个 token 过一遍 20 层 decoder**，也就是 2,560 个 layer-token 的计算量。

![图 3｜YOCO consumer prefill 截断](/assets/img/posts/deepinfer-ascend/fig-3-2-yoco.svg)

### 5.1 实现上不是「切一刀」那么简单

入口在 `v4_modules/yoco.py` 的 `compact_yoco_boundary()`。官方给出的 V4.1 配置是 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` + `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`（代码里 mode 默认 `off`、KEEP_TOKENS 默认未设），它要同步压缩的不只是 hidden：

- 主 hidden 与 residual，按 `yoco_consumer_query_indices` 做 gather；
- `HCLazyPostData` 里的四个 per-token 张量（`residual` / `post_layer_mix` / `comb_res_mix` / `pre_layer_mix`）——mHC 把残差流扩成了多条并行通路，所以残差侧的数据量不是一份；
- 跨层运行时的 `topk_indices` 与 `block_candidate_idxs`；
- 然后**主动清空** `candidate_mqa_lens` 与 `candidate_mqa_schedule_metadata`：query 行布局变了，这些派生量必须在新布局上重建。这一步最容易被漏掉，漏了就出静默错误。

CP > 1 时不是简单 gather，而是「**先 compact 再 CP**」：先按 truncation 选出保留行，再重新做 zigzag 切分，并生成一套边界重分布索引（`contrib_index` 选出本 rank 在 full mirror 布局里仍然存在的行，`boundary_index` 从通信缓冲里选出本 rank 在 compact mirror 布局里的行）。整个 batch 只有一个贡献者时走 `broadcast`，否则走 `all-gather`。

还有另一种更保守的模式 `mask`：保留全部 query，只把 SWA 可见域收窄到「原始滑窗 ∩ 末尾 keep_tokens 矩形」。两种模式的注意力数值在保留区间内一致，区别只在于是否真的删掉那些 query 行——`compact` 省计算，`mask` 保布局。

### 5.2 为什么是 140 而不是 1

保留下来的后缀必须同时覆盖两件事：局部滑窗的完整状态，以及投机解码回退时可能需要重算的历史。代码注释写的下界是：

```text
KEEP_TOKENS >= window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS
```

注意这里用的是配置值（`DEEPINFER_MAX_BACKTRACKING_TOKENS` 默认 0），而运行期真正预留的回溯量是 `get_runtime_backtracking_tokens()`，取 `max(配置值, 3 × nextn + 1)`，nextn 默认 5 时是 16。所以有两个都满足下界的数字：README 给的默认配置是 `140`，生产文档取的是更紧的 **128 + 6 = 134**，多出来的 6 个位置用来吸收「decode 期间副本区复制位置最多越界 5 个 token」。

<a id="ch6"></a>
## 6. 落盘粒度、命中策略与回退

SWA 的持久化和命中判定，是这套系统里工程密度最高的一段。

**落盘只在 128 的整数倍位置发生。** prefill 结束后，在序列末尾预留一个 token 再向下取整到 128 的倍数；如果一个完整的 128 单位都凑不出来，这一轮就不落。chunked prefill 期间不落盘，只在最后一个 chunk 落。decode 期间在显存里额外分配一块副本区，每次请求跨过 128 边界就把当前窗口复制过去，请求结束时从副本区取最近一次完成的拷贝，挂载点同样向下取整到 128。

**落盘内容只有 SWA。** `state_size_to_disk = 20 层 × 134 token × 528 B = 1,415,040 B`，也就是每条序列约 1.35 MiB。压缩 KV 不进落盘路径：压缩窗口的边界天然对齐 128 的落盘粒度，没有跨边界依赖，重建代价可控。这也是为什么 `StateBlock` 要把 `ca_state` / `ica_state` 放进 dropped region。

**落盘介质也不是 3FS。** 走 3FS 的是分页 Block KV（主 KV + indexer K），SWA 只留在产出它的那台机器的 host 内存里，单副本；Entrypoint 维护一份「逻辑统一、物理按键分区」的内存目录记录谁持有它，跨机命中时通过 400G VLAN 回拉。

**命中判定则受 YOCO 约束。** 对长度 `L` 的输入，最大命中长度不超过 `L − 134`。在这个上界内先查 Block KV 得到 `L1`（128 的倍数），再查 `L1 − 128` 到 `L1` 这段 SWA 缓存：命中则取 `L1`，未命中就退一个块，取 `L1 − 128` 并重算这 128 个 token。这就是 SWA Bounded Replay 在 encoder 侧的作用——回放代价被压成常数，与上下文长度、层数都无关。

> 一个容易忽略的取舍：`DEEPINFER_PREFILL_STORE_EXTRA_STATE` 打开时，kvstore 视角的 SWA ring 会额外多存 128 个 token 再加 `KEEP_TOKENS`。原因纯粹是落盘粒度——prefill 结束时不一定正好落在 128 的倍数上，不多存一段，多轮请求的第 2 轮就命不中。

<a id="ch7"></a>
## 7. Engram：按词表分片的单边 RDMA 预取

Engram 层用哈希 token n-gram 去查一张大型 FP8 嵌入表。每步前向只读极少数行，硬件瓶颈完全不在 FLOPS，而在**表放在哪、随机访存的延迟多少**。

生产上的做法是一个独立的并行组 ENP（Engram Parallel），**按词表维度分片**：prefill 用 ENP8，decode 用与 DP/EP 相同的规模。

- **GPU 路径**：词表存在本机 host 内存，每个 rank 只持有 `1/ENP` 的分片，并把这块内存注册给 RDMA。模型前向开始时发一次单边 RDMA 读，网卡在后台把数据从 host 搬到 GPU；scale 部分很小，常驻显存，走 NVLink 传输。也就是说 CPU 侧完全不参与拷贝，也没有 H2D 的同步等待。
- **NPU 路径**：目前不支持 Engram 的 CPU offload，整张表留在 NPU 显存里。代码里对应的是 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`——在 ascend 平台上被强制为 `True`，配置关不掉。

<a id="ch8"></a>
## 8. Mega 系列：融的是哪几步

MoE 解码阶段单卡每步的 token 数远小于 Prefill。如果把路由分发（dispatch）、专家 GEMM、结果聚合（combine）、门控、残差都拆成独立 kernel，会付两笔刚性开销：中间激活反复写回 HBM，以及几十个微小 kernel 的连续 launch 延迟。

底层是六套自研组件：`FlashMLA`（稀疏注意力）、`DeepGEMM`（BF16 到 FP4 的矩阵乘）、`DeepEP`（专家并行通信）、`DeepSelect`（稀疏块筛选）、`TileKernels`、以及 `deepinfer/model_executor/layers/tilelang_ops/` 下的自定义 TileLang 算子。在这之上，高频路径被合并成三个真正存在的融合入口：

- **`MegaMoE`**（`deep_gemm.fp8_fp4_mega_moe` / `bf16_mega_moe`）：把 token dispatch、专家 GEMM、combine 收进一个 kernel。它有两个前置条件——激活必须是 E4M3、且要有预分配的激活与 scale 缓冲区（`layers/layernorm.py` 里会直接 assert），权重还要先经 `transform_weights_for_mega_moe()` 重排成 packed 布局。也就是说融合发生在权重布局与 buffer 规划阶段，不是运行时把几个 kernel 叠在一起。
- **`MegaGate`**（`deep_gemm.bf16_mega_gate`）：把门控打分（含 correction bias、图像 token 偏置、scoring 函数）、top-k 选择、EPLB 逻辑专家到物理专家的映射、以及 `routed_scaling_factor` 缩放收进一次调用，直接产出 `topk_idx` 与 `topk_weights`。
- **`Mega-MHC`**（`deep_gemm.mega_mhc`）：这一项要先解释 mHC。mHC 把残差流从单路扩成 `hc_mult` 条并行通路（形状 `[n, hc_mult, hidden]`），每个子层前后各做一次混合；`Mega-MHC` 把「上一子层的 post 混合 + 本子层的 pre 混合 + RMSNorm + 后续 GEMM 需要的 FP8/FP4 量化布局」一次做完。`v4_modules/hc.py` 里只有在 `hc_mult == 4` 且通道数满足对齐条件时才走这条快路径。

官方文档对 MegaMoE 的定性很干脆：在 scale-up 域内它是通用解，无论 EP 多大、batch 多大，都明显快过非融合版本。但也有一处反直觉的边界——**decode 侧 EP 超过 32 后，MegaMoE 的性能不再随 EP 增长**：EP 变大原本是为了提高算术强度、摆脱带宽瓶颈，一旦不再受带宽限制，多出来的只有通信与同步开销；此外同一超节点里跑多个任务会互相干扰，这也是「整个超节点给一个 EP 组」的部署理由。

开源版与内部版在算子层面还有一点差距：`FlashMLA` 少了一处手工 SASS 优化，decode kernel 慢 5%–10%，但端到端差距不超过 5%。

<a id="ch9"></a>
## 9. DSpark：全局验证预算，按接受率分配

固定长度的投机解码有个明显的错配：每步固定验证 5 个草稿 token，但高熵分支上后几个 token 的接受概率极低，验证它们只是拉高单步耗时。

DSpark 的机制比「每个请求各算一个最优前缀长度」复杂一层，它分五步：

1. **实测一条启动曲线**。离线 profile 出 `(total_q, forward_ms)` 的采样点，按「模型 + DP/CP/EP 配置」做 hash 缓存，默认 TTL 1 小时（`worker/decode_perf_cache.py`）。
2. **在线修正这条曲线**。运行期用滑动窗口维护两个估计量：一个是对「耗时对 graph size 的斜率」的两层中位数（先按 graph size 聚合、再跨 graph 取中位数，窗口 5000 步）；另一个是 sampler 耗时按 `num_seqs` 聚合的中位数，样本不够时回退全局中位数。
3. **选全局预算 `Q`**。对每个候选 graph 档位算「本 rank 期望拿到多少 token」与「这一步要多久」，取吞吐最大的档位。这一步决定了整步要验证多少 token。
4. **按接受率把它分下去**。`Q` 减去 `num_seqs` 之后的额外位置，按每个请求每个草稿位上的接受率降序分配，接受率高的位置优先拿预算。
5. **DP 组内对齐 `Q`**。各 rank 各自算出的 `Q` 必须统一，否则 MoE 的 all-to-all 形状对不上。代码给了四种策略：`disable` 各算各的、`simple` 取 rank 局部最优值的中位数、`auto` 在区间上做 MAX 归约、`complex` 再把期望 token 数做 SUM、耗时做 MAX 后重选。

### 9.1 两个容易写错的细节

**接受率是累乘的，而且刻意错开一轮。** `scheduler.hpp` 里对每个请求的 5 个位置做 `accept_rate *= confidence[i][j]`，得到位置级的累计接受率。更关键的是分层：算 `Q` 用 **N-2 轮**的接受率，分配每请求长度用 **N-1 轮**的。原因是必须保证 `confidence_{i+1..nextn}` 不会反过来影响 `draft_token_i` 是否被验证——否则「验证哪些 token」会依赖「这些 token 的验证结果」，闭环自指。

**ZOS 打开时，第 4 步不能在 CPU 上做。** 调度第 N+1 步时，第 N 步的 confidence 还没回来。所以 CPU 只负责定预算 `Q` 和长度上界，每请求的分配在 GPU 上由 TileLang kernel 完成（`tilelang_ops/schedule_mtp_varlen.py`：累乘、全局排序取 top-k、融合 remap scatter），结果写回 pinned 的 host buffer 供采样使用。

置信度本身也是可校准的：`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 支持给每档草稿位单独设温度，说明这个 head 输出的概率是需要温度缩放的，不是直接用。

### 9.2 收益

官方在 Open-PerfectBlend 上给了一组 EP64/DP64 的对比，动态长度验证把每步验证量从固定 5.00 压到 3.2–4.4（约 −30%），平均接受长度基本不变（固定 3.29 / 动态 3.20）：

| 并发（seqs/rank） | 固定-5 验证量 | 动态验证量 | 固定-5 吞吐 | 动态吞吐 | 增益 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5 | 4.44 | 4891 | 4816 | −1.5% |
| 32 | 5 | 3.65 | 8964 | 9111 | +1.6% |
| 48 | 5 | 3.94 | 12032 | 12467 | +3.6% |
| 60 | 5 | 3.58 | 13730 | 14466 | +5.4% |
| 72 | 5 | 3.24 | 14962 | 15961 | +6.7% |
| 96 | 5 | 3.24 | 16817 | 18660 | +11.0% |

低并发时反而是负收益：并发 16 时每步本来就受启动开销支配，少验证两个 token 换不来等比例的步时下降，而接受长度确实掉了一点。到生产工作点（每 rank 约 60 并发）才是 +4–7%。这解释了为什么这项优化必须由调度器按实测曲线自己算，而不是拍一个固定的「验证 3 个」。

<a id="ch10"></a>
## 10. ZOS：把后处理挪到下一步

> 只要主机侧的批调度与后处理耗时 ≤ 设备单步执行时间，CPU 开销就不会暴露在端到端延迟里。

同步循环里，每一步是 `schedule(N) → forward(N) → sample(N) → post-process(N)`。后处理之前必须做一次 GPU-CPU 同步拿 `sample(N)` 的结果，于是设备在 `post-process(N)` 和 `schedule(N+1)` 期间是空的。

ZOS（`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`）把顺序改成：`schedule(N+1) → launch forward(N+1) → post-process(N) → launch sample(N+1)`。后处理落在下一步前向的设备执行窗口里。

需要修一个常见误解：**ZOS 不只作用于 decode**。`worker/worker.py` 的 `execute_model_step()` 注释写得很明确——「ZOS defers both prefill and decode post-processing」。单步内部的真实顺序是：

```python
# deepinfer/worker/worker.py::execute_model_step（机制示意，保留真实调用顺序）
main_model_output = self.model_runner.execute_main_model(...)   # 1. forward 当前步
request_outputs   = self._post_process_step(self.prev_step_state)  # 2. 后处理上一步（与上面重叠）
sampler_output    = self.model_runner.execute_sample(...)      # 3. sample 当前步
self.prev_step_state = curr_step_state                         # 4. 挂起，留给下一步消化
```

**默认开关按引擎角色区分**：`NORMAL` 与 `COMPLETION` 默认开，`PROMPT` 默认关（`engine/engine_type.py::default_zero_overhead_scheduling`）。P/D 分离部署里，Prefill 引擎拿不到这条收益——它的收益来自负载均衡器侧的「用当前步剩余时间预取下一批请求」。

### 10.1 滞后一步的元数据怎么修

后处理推迟，意味着 CPU 侧看到的 `seqlens_q` / `seqlens_k` 比设备慢一步。当本步 batch 与上一步有交集时，长度要用上一步的采样结果修正。做法是 `prepare_zos_inputs()` 返回一份 remap 与修正后的长度，把修正打进 GPU kernel，CPU 侧再用 kernel 写回的值覆盖本地元数据（`_correct_seqlens_qk()`）；Prefill 的 CPU 长度本身是准确的，但第一个 decode token 仍然需要设备侧 gather。

同一个机制也用来处理 prefill 与 decode 的衔接：在途的 prefill chunk 计入 cached 长度与 KV 预留，最后一个 chunk 采样出的 token 和占位草稿 token 直接以 device 输入交给第一步 decode，不需要绕回 CPU。

### 10.2 抢占：当前版本没有重算路径

这里必须改一个流传很广的说法。开源版里 `SchedulerConfig._verify_args()` 有一条硬断言：

```python
# deepinfer/config.py
assert self.stop_preempted_request, "Preemption recompute is disabled; stop_preempted_request must be True"
```

也就是说**抢占即终止**，代码里的重算分支（`reset_for_recompute()` 后重新入队）存在但被产品化关闭了。注释里写了原因：恢复重算之前，需要先解决「多个未完成的 prefill chunk 超过 90% KV 水位后无法续跑」的问题。另外 `COMPLETION` 引擎在构造期就会被拦——它没有 prefill 通道，无法重算被抢占的请求，必须配 `stop_preempted_request=true` 才能启动。

结构化输出请求再多一层约束：SO 状态无法重算，被抢占时直接以失败结束（`Scheduler::_preempt` 里显式判断 `structured_output.status != 0`）。SO 的编译本身也是解耦的——编译机把格式编译成文法自动机，运行时每步推进自动机、生成合法 token 掩码，编译结果缓存起来供后续请求复用。

<a id="ch11"></a>
## 11. DP 相位共识：两轮 all-reduce 投票

生产配置是 `#DP = #EP`、Attention 走数据并行（不用 CP，也不用 TP）。这个拓扑下两类层对同步的要求完全不同：

- **Attention 层**：每个 rank 独立处理自己队列里的请求，彼此没有数据依赖。
- **MoE 层**：专家分散在所有卡上，每层都要全局 all-to-all，所有 rank 必须同时抵达同一个集合通信点。

如果各 rank 独立决定这一步做 Prefill 还是 Decode，就会相位错配：Rank 0 队列里来了长 Prompt 走 Prefill（单步几十毫秒），Rank 1–7 只有解码请求走 Decode（单步几毫秒）。到了 MoE 的 all-to-all 屏障，快卡空等慢卡是小事，不同相位对应的算子路径与通信缓冲格式不一致才是硬故障。

`Scheduler::_schedule()` 的处理方式是**按尝试点投票**，不是每步都投票：

- **ALL 点**：每 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL`（默认 70）个 decode step 一次。所有 rank 都有活才做，避免一个 rank 干活、其余陪跑空 prompt step。
- **ANY 点**：每 `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL`（默认 100）个 decode step 一次。任一 rank 有活就全员一起做，给孤立 rank 兜底，防止它的 prefill 被饿死。两类点重合时按 ANY 算。

投票本身是**两轮 MIN all-reduce**：

```text
第一轮：want = (gpu_cache_usage <= 0.9) && 队头有可调度的 prompt
        ANY 点：MIN(want ? 0 : 1) == 0   // 任一 rank 想做
        ALL 点：MIN(want ? 1 : 0) == 1   // 全员想做

第二轮：MIN(outputs ? 0 : 1) == 0        // 这一轮真的有人排出了 prefill
```

第二轮是必须的：`want` 只看了队列非空，`_schedule_prefill` 仍可能因为 slot 满或 KV 块不够而空手。如果全组都空手还硬做一次空 prompt step，`decode_step` 会被清零，下一步接着投票、接着空手——running 队列满 + waiting 非空就死循环了。所以「全组空手必须转 decode」是一条防止活锁的规则，不是优化。

组内确实有 rank 在做 prompt 时，其余 rank 返回一个空的 prompt step（`_make_outputs({}, true, 0, ...)`）保持步型一致。

顺带一提 CP：仓库保留了完整的 CP 实现（`prepare_cp_mirror`、zigzag 切分、`cp_align` 对齐、YOCO 的「先 compact 再 CP」），但生产没启用。官方给的理由很实在——CP 能把长序列切开降低尾 TTFT，但实测比 DP 端到端慢约 5%，还会恶化专家并行的负载均衡；V4.1 在完全未命中缓存时首字延迟已可接受，所以没上。

<a id="ch12"></a>
## 12. EPLB 与确定性

### 12.1 两阶段确定性重排

Wide-EP 下特定领域流量会把少数热点专家打爆。EPLB 分两阶段：

1. **冗余复制**：除自己负责的专家外，每张卡再持有若干冗余槽位承载热点专家的副本。冗余数量从配置值向上取整，使总专家数是 `ep_size` 的倍数（`eplb/__init__.py::resolve_num_extra_experts`）。
2. **确定性放置 + 原地重排**：先按「每副本历史总负载 / 副本数」降序排列，再做逐专家的贪心放置，目标函数是逐层的 `Σ_step max_rank(该 rank 上所有专家的负载)`——注意是**先取每步最慢 rank、再跨步求和**，优化的正是尾延迟而不是平均负载。

「确定性」靠两处实现：排序用 stable sort 保留原槽位顺序；负载上叠加一个 `专家编号 × 1e-4` 的偏移量（`tilelang_ops/eplb_schedule.py`），数值相同的历史负载因此有唯一顺序。这是序号偏移，不是通用的 epsilon 容差。

分布式执行时每个 rank 只算自己负责的那几层（`rank, rank+size, ...`），再 `all_gather` 合并成全量布局，所以调度开销不随总层数线性增长。

### 12.2 参数从哪来

代码里只有**一个**间隔变量 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`（默认 0，即关闭）和一个统计窗口 `DEEPINFER_EXPERT_COUNT_WINDOW_SIZE`（默认 100）。prefill 与 decode 用不同参数，是部署侧分别注入的：

| 阶段 | 每卡冗余专家 | 统计窗口 | 重排间隔 | 实测 `moe_lb`（最慢 rank / 均值） |
| --- | --- | --- | --- | --- |
| Prefill | 从 4 起步，向上取整到 `ep_size` 倍数 | 100 步 | 1,000 步 | 1.074（EP4DP4）/ 1.045（EP2DP2） |
| Decode | 从 1 起步，EP64 下取整后为 7 | 1,000 步 | 10,000 步 | 1.090 |

一个实现细节：首次重排会提前到 `3/4` 周期就触发（`initial_rearrangement_delay = interval // 4`），用来尽早纠正冷启动的倾斜。P/D 分离场景下，Prefill 侧是否参与重排由 `DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE` 决定，NORMAL 引擎默认在 prefill step 跳过重排。

权重搬运走 NVLink 上的 `symm_mem`；NPU 走 SHMEM 的 UDMA 通路（第 14 节）。

### 12.3 为什么要 Batch-Invariant

IEEE 754 浮点加法不满足结合律，`(a + b) + c` 与 `a + (b + c)` 会有尾数差异。在线服务高峰期与低谷期拼出的 batch 大小、序列组合不同，矩阵乘与规约的执行顺序随之变化，同一输入的 logits 就会漂移，采样后可能输出完全不同的文本。

两级开关：

- `DEEPINFER_BATCH_INVARIANT=1`：固定规约路径（attention backend、专家归约顺序都受影响，`userbuffer` 里还会关掉多路归约），同一输入在不同 batch 组合下得到比特级一致的 logits。
- 再叠加 `DEEPINFER_ENABLE_MTP_VARLEN=0` 与固定 `seq_seed`：关掉变长投机、锁定随机种子，相同输入与采样参数得到完全一致的输出序列。

代价是慢。`eval/run_eval.py` 里这个开关的 help 直接写了 `(slower)`，所以它主要用在回归测试与效果对齐，不是线上默认。

<a id="ch13"></a>
## 13. 双后端是怎么落地的

过去国产芯片的适配验收标准停在「模型能跑通前向」；DeepSeek 从 9 月底到 12 月初的路径，把标准推到了「软件栈有效算力逼近硬件物理算力比」和「真实流量跑出单位经济账」。

![图 4｜DEEPINFER_ACCELERATOR 的双后端结构](/assets/img/posts/deepinfer-ascend/fig-7-1-backend.svg)

`DEEPINFER_ACCELERATOR` 主要落在三处，但每一处都是构建期决定的：

1. `build.sh` 按平台选择 `requirements-nvidia.txt` / `requirements-ascend.txt`；
2. `scripts/build_vendor.sh` 切换 vendor 子模块的构建目标——NVIDIA 侧编 `DeepSelect / FlashMLA / DeepEP / DeepGEMM`，Ascend 侧换成 `DeepEP-Ascend / DeepGEMM-Ascend`，并额外调 `scripts/build_shmem.sh` 编 ACLSHMEM（`1.7.0+multilink`，带 `ACLSHMEM_UDMA_SUPPORT=ON`）；
3. 运行期 `deepinfer/platform.py` 按平台走不同的内存/设备 API（`aclrt*` 与 `cuda*`）。

算子层的对应关系是：TileLang 算子在仓库里分成 `tilelang_ops/cuda` 与 `tilelang_ops/asc` 两套实现，上层调用不变；Ascend 侧由 bisheng 以 `--npu-arch=dav-3510` 编译（`setup.py`，可用 `ASCEND_NPU_ARCH` 覆盖）。DeepSeek 的核心策略是**底层用高层编译语言屏蔽指令集差异，上层与 NVIDIA 保持 1:1 API 兼容**：`DeepGEMM-Ascend` 覆盖 BF16 到 FP4 与 Mega 系列算子，`DeepEP-Ascend` 对齐 buffer API——据公开实测，在 950DT + CANN 9.2.0 下 EP8 的 dispatch 带宽达到 373–375 GB/s（[腾讯云开发者社区](https://developer.cloud.tencent.com/article/2757356)）。

<a id="ch14"></a>
## 14. 昇腾 950DT 的四个系统级适配

只做 API 对齐能保证功能正确，发挥不出 NPU 微架构特性。11 月 28 日那版针对片上缓存、DMA 引擎与超节点拓扑做了四件事。

### 14.1 算子面补齐

新增 fused attention、`Mega Gate`、`Mega-MHC`、FP8 einsum 输出与原生 `DeepSelect`，并完整实现 batch-invariant 推理与确定性采样，压低碎算子带来的片上缓存与 HBM 搬运开销。

### 14.2 UDMA 加速专家重排

周期性重排要跨卡搬权重，直接影响在线尾延迟。昇腾路径在 `csrc/eplb/asc/udma_copy.cpp` 里用 ACLSHMEM 的 `ACLSHMEM_DATA_OP_UDMA` 做拷贝：按 peer 数量配置 QP 数与网络层，要求源/目的张量连续，满足条件走 fast path。`eplb/shuffle_ops.py` 的分派很直白——**GPU 走 IPC，NPU 走 SHMEM UDMA**。

### 14.3 KV Cache 按 1GiB 大页池核算

这一条是最容易被写错的。它不是「用 Linux 4KB 页导致 TLB miss」，而是**设备侧 HBM 的 1GiB 大页池**：

```python
# deepinfer/platform.py
def get_free_1g_bytes(self) -> int:
    """Return free bytes in the 1GiB huge-page pool for the current NPU device."""
    ...  # aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G, ...)
```

用途在 `worker/base.py` 的 KV 容量规划里：先 profile 出每卡可用 KV 预算，全局 `all_reduce(SUM)` 求平均得到统一计划大小；NPU 上计划大小按 1GiB 向下取整；再用每卡 `free_1g // cache_block_size` 做一次全局 `all_reduce(MIN)`，取所有 rank 中最紧的那个值封顶。

这件事的实质不是「页表开销」，而是**约束**：1GiB 大页池要求全组共享的 KV 大小按 1GiB 对齐，且每张卡都得放得下，所以必须取最紧的那张卡。少做这一步，就会出现「rank 之间 KV 块数不一致 → 组内 batch 形状对不上」的问题。

顺带澄清另一处：`shared_memory.py` 里确实有 `MADV_HUGEPAGE` + `MADV_COLLAPSE` 的 2MiB THP 折叠（order-9 folio），但那是给**跨进程共享的 pinned host 内存池**用的（多模态输入池等），和 KV 分配是两码事。

### 14.4 非对称超节点配比

官方 benchmark 在单超节点 scale-up 域内跑：SM100 用 **4 卡 Prefill + 64 卡 Decode**，昇腾 950 用 **8 卡 Prefill + 64 卡 Decode**——靠增加 Prefill 卡数配比来把首字延迟压住。

<a id="ch15"></a>
## 15. 生产数字与单位经济

12 月 1 日官方公布的 `华为昇腾 950DT-PC16 UBL128` 真实生产流量数据（80% 负载、平均输入 98K Tokens、闲时价格口径）：

| 对比维度（V4.1-Flash 生产实测） | 昇腾 950DT-PC16 UBL128 | 竞品参考（行业比对指向 B200/GB200） | 比例与硬件对齐度 |
| --- | --- | --- | --- |
| **P50 / P90 首字时延** | `277 ms` / `459 ms` | — | 98K 输入下满足实时交互要求 |
| **单流输出速度** | `138 Tokens/s` | `239 Tokens/s` | 约 `57.7%` |
| **单卡解码吞吐** | `7,409 tps` | `17,840 tps` | 约 `41.5%`，同等总吞吐约需 2.4 倍卡数 |
| **每卡每小时收入（闲时）** | `117.9 元` | `318.1 元` | 约 `37.1%`（略超 1/3） |
| **FlashMLA 稀疏算力参考** | `425` / `372 TFLOPS`（预填充 / 解码） | `1,350` / `1,024 TFLOPS`（B200） | 端到端产出比与底层算力比同量级 |

*数据来源：[南方财经网](https://www.sfccn.com/2026/12-2/5MMDE0MDdfMjMyNDQ5Mw.html)、[新浪财经](https://k.sina.com.cn/article_7879996919_1d5af35f702002em5r.html)、[钜亨网](https://m.cnyes.com/news/id/6678124)。*

口径核对一下：117.9 / 318.1 = 37.05%，与官方文档给的美元口径 17.6 / 47.5 = 37.05% 一致。

这组数字的工程含义是：**底层稀疏算力约为竞品的 1/3（425/1350 ≈ 31%、372/1024 ≈ 36%），而端到端每卡每小时商业产出达到 37.1%**。制程与峰值算力的物理差距还在，但软件栈与系统调度带来的效率折损已经被压到很小——国产算力第一次在真实线上业务里有了可量化的单位经济基准。

<a id="ch16"></a>
## 16. 硬件约束、代际分化与外溢

### 16.1 编译链的刚性耦合

昇腾构建链的版本耦合很紧。按 [Discussion #308](https://github.com/deepseek-ai/DeepInfer/discussions/308) 在 openEuler (`aarch64`) + 950DT（`dav-3510`）上的实测：编译首个 vendor 扩展 `DeepSelect`（`kernel.asc`）时，构建走 bisheng（clang 15.0.5）；即使宿主机按 README 装了 GCC ≥ 13，CANN 头文件仍会拉进系统 GCC 12 的 `libstdc++`（`stl_pair.h`），触发 C++20 语法冲突。此外 12 月代码要求 CANN 9.3，配套 HDK 驱动升级会影响到存量集群上的 `vLLM-Ascend 9.2.1` 基线。

这类问题不是「修一个 flag」能解决的，它反映的是编译器、CANN 头文件、系统 libstdc++ 三方版本没有统一约束。

### 16.2 950 与 910B/C 的代际分化

官方主线聚焦 950（`dav-3510`）与超节点架构。存量规模更大的 **910B (A2) / 910C (A3)** 目前主要靠社区 PR 与 RFC（W8A8 权重转换、A2/A3 架构探测）推进向下兼容。用 910B/C 的团队拿不到 950DT 的二进制优化红利，精度格式与互联带宽都得二次适配——这个分化在接下来一年会持续存在。

### 16.3 对通用框架的反哺与分工边界

DeepInfer 开源后，[SGLang](https://www.lmsys.org/blog/2026-10-24-dsv41-deepinfer/) 与 [vLLM](https://thakicloud.com/tech-blog/en/llmops/vllm-matches-deepinfer/) 很快把 Mega 系列算子、`DSpark`、`SWA Bounded Replay` 与 `Engram` 的优化合入主干，并在各自测试配置下追平甚至局部反超。

这条分工边界现在很清晰：**模型厂商通过开源离线执行内核与底层算子栈，把单模型的极致压榨路径固化成公开基准；通用框架吸收这套算子与调度工艺，补齐 API 服务、分层 KV 存储、P/D 分离与全局负载均衡。** 对国产算力来说，当模型厂商开始从 TileLang、算子融合一路介入到 UDMA 与 1GiB 大页 KV 核算时，单卡参数的差距仍然要等制程周期，但集群层面已经具备了按单位 Token 成本参与生产竞争的系统条件。

---

### 附：本文引用的代码位置

| 结论 | 代码位置 |
| --- | --- |
| 128 token/block、128B 对齐 | `deepinfer/model_executor/model_metadata_utils.py` |
| StateBlock 的两段布局与字节数 | `deepinfer/worker/cache_engine.py` |
| YOCO compact 与 CP 边界重分布 | `deepinfer/model_executor/models/v4_modules/yoco.py`、`input_metadata/yoco.py` |
| keep_tokens 下界与回溯余量 | `deepinfer/environ.py` |
| Mega 系列的真实入口 | `v4_modules/mlp.py`、`v4_modules/hc.py`、`layers/layernorm.py` |
| DSpark 预算与分配 | `csrc/engine/mtp_varlen.hpp`、`layers/tilelang_ops/schedule_mtp_varlen.py` |
| ZOS 单步顺序与滞后修正 | `deepinfer/worker/worker.py`、`input_metadata/prepare_tensor_input_zos.py` |
| 抢占即终止的断言 | `deepinfer/config.py`、`csrc/engine/scheduler.hpp` |
| DP 相位两轮投票 | `csrc/engine/scheduler.hpp::_schedule` |
| EPLB 贪心与 1e-4 序号偏移 | `model_executor/eplb/policy.py`、`layers/tilelang_ops/eplb_schedule.py` |
| 1GiB 大页池 KV 核算 | `deepinfer/platform.py::get_free_1g_bytes`、`worker/base.py` |
| UDMA 权重搬运 | `csrc/eplb/asc/udma_copy.cpp` |

`LLM Infra` · `DeepInfer` · `Ascend`
