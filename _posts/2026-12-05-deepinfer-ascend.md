---
layout: post
title: "DeepSeek DeepInfer 与国产算力适配"
date: 2026-12-05 15:30:00 +0800
categories: [LLM Infra, DeepSeek]
tags: [deepinfer, deepseek, ascend, moe, kv-cache, pd-disaggregation, speculative-decoding]
description: "照着仓库源码拆一遍 DeepInfer：CED 架构下 YOCO 截断到底省了什么、Mega 系列融的是哪几步、DSpark 如何分配验证预算、ZOS 与 DP 相位投票怎么防止活锁，以及昇腾 950DT 上从 TileLang 到 1GiB 大页 KV 的四个适配点。"
toc: true
---

## 太长不看（TL;DR）

DeepInfer 只开源了单模型离线执行内核，没带 KV 存储、E/P/D 编排和跨副本负载均衡。下面按源码拆三部分：显存里存了什么，单步怎么和主机重叠，换到昇腾要重写哪几处。仓库口径给代码位置（文末有对照表），外部口径标来源。

1. **长上下文的收益主要来自「少算一段」**。CED 结构下 encoder 写全局 KV、decoder 只算末尾一小段滑动窗口，100K 输入下 decoder 侧 Prefill 可以整段跳过前 99,866 行；代价是缓存命中上界被钉在 `L − 134`。
2. **显存的紧张点不在 KV，在 State**。分页 Block 池随长度线性增长，但按序列占槽的 State ring 长度恒定；短请求高并发时先满的是 State。
3. **CPU 露头和步型不一致，是两个独立问题**。ZOS 把后处理挪到下一步前向背后；相位由 DP 组两轮 all-reduce 投票决定，第二轮防的是「全组空手还硬做一步」的活锁。
4. **投机收益取决于工作点**。DSpark 把每步验证量从固定 5 个压到 3.2–4.4，60 并发时吞吐 +5.4%，16 并发时 −1.5%，所以必须按实测曲线算。
5. **国产卡适配的关键在三处非算子项**：1GiB HBM 大页池决定 KV 块数取全组最小值，UDMA 决定权重重排的停顿，非对称 P/D 配比决定首字延迟。

---

**Part I — 背景与系统边界**

1. [长上下文稀疏 MoE 的四个物理约束](#ch1)
2. [开源边界：引擎开源，存储与负载均衡没开源](#ch2)
3. [一次请求的全链路](#ch3)

**Part II — 显存拓扑与计算融合**

4. [两类缓存：分页 Block 与按序列的 State Ring](#ch4)
5. [YOCO 截断：CED 结构下省掉哪部分计算](#ch5)
6. [落盘粒度、介质与命中判定](#ch6)
7. [Engram：按词表分片的单边 RDMA 预取](#ch7)
8. [Mega 系列：融的是哪几步](#ch8)
9. [DSpark：全局验证预算，按接受率分配](#ch9)

**Part III — 异步调度与大规模并行**

10. [ZOS：把后处理挪到下一步](#ch10)
11. [DP 相位共识：两轮 all-reduce 投票](#ch11)
12. [EPLB 与确定性](#ch12)

**Part IV — 国产卡适配**

13. [双后端的落地方式](#ch13)
14. [昇腾 950DT 的四个系统级适配](#ch14)
15. [生产数字与单位经济](#ch15)
16. [硬件约束、代际分化与外溢](#ch16)

---

<a id="ch1"></a>
## 1. 长上下文稀疏 MoE 的四个物理约束

### 1.1 四条约束

在重度 Agent 业务里，DeepSeek-V4.1-Flash 的线上平均输入到了 **77K–98K Tokens**。这个量级下，把单卡 GEMM 峰值算力再抬一档，几乎不会线性变成吞吐：

1. **长序列 Prefill 的计算与状态占用**。单 token 的 KV 已压到 FP4 量级，但 100K 输入仍要逐 token 走完前半段所有层，并把状态写进分页 KV 与滑动窗口缓存。
2. **小 batch Decode 的主机侧开销**。解码单步极短，CPU 组批、状态更新、碎 kernel launch 一旦留在关键路径上就直接变成延迟。
3. **Wide-EP 下的专家倾斜**。64–128 卡专家并行时，路由不均会让承载热点专家的少数卡决定全局同步点。
4. **跨平台软件栈折损**。同一份代码从 CUDA 搬到 NPU，算子融合度、通信原语、分配粒度的差异会直接打掉有效算力。

### 1.2 通用框架的取舍

通用推理框架要在模型定义、KV 管理与调度器之间留松耦合接口，才能兼容几百种 HF 结构。代价是四件事没法在同一条执行链路上一起做完：跨层 KV 复用、模型专属投机草稿、算子大融合、硬件专属通信优化。DeepInfer 放弃前者的通用性，把四件事放进同一条链路。

<a id="ch2"></a>
## 2. 开源边界：引擎开源，存储与负载均衡没开源

### 2.1 仓库里有什么

2026 年 10 月 20 日以 Apache-2.0 开源（最初基于 vLLM 构建，参考了 SGLang 与 TensorRT-LLM 的设计），11 月 28 日更新了昇腾 950DT 与 SM100 的推理代码。当前只支持 `DeepSeek-V4.1-Flash`，默认权重 `deepseek-ai/DeepSeek-V4.1-Flash-1017`，对外入口只有离线推理的 `LLM.generate()`。

![图 1｜开源与未开源的边界](/assets/img/posts/deepinfer-ascend/fig-1-1-scope.svg)

### 2.2 生产系统补了什么

README 只用三行写清缺口：一个 KV cache 系统、VE/Prefill/Decode 分离编排、跨 DP 副本的负载均衡。官方部署文档把这三项具体化了：

| 层次 | 仓库里有什么 | 生产系统里另外还有什么 |
|------|------|------|
| **模型与权重** | V4.1-Flash 完整实现：CED 双段结构、MLA + 稀疏索引、MoE、Engram、mHC、DFlash 草稿模块 | 线上持续更新的内部草稿模型权重 |
| **执行引擎** | `LLMEngine`、C++ `Scheduler`、ZOS、DSpark 变长验证、SWA Bounded Replay、EPLB | 在线 Entrypoint、API 层、四个 LB（P/D/VE/EP）、自动扩缩 |
| **KV Cache** | 128 token/block 的分页池；每序列一个固定 StateBlock | 3FS 专用集群（约 100 PiB SSD）存分页 Block KV；SWA 单副本驻留本机 host 内存；Entrypoint 内存目录 + 400G VLAN 回拉 |
| **P/D 分离** | 引擎侧 `PROMPT` / `COMPLETION` 两种角色，状态序列化的基础接口 | 完整的 E/P/D 编排、CE 停机保护期转发、EP 故障后重定 EP size |

第一组单位经济数据：单集群每天 155 万亿 Tokens；闲时价格下每加速器小时 SM100 为 47.5 美元、950DT-PC16 UBL128 为 17.6 美元。这两个数第 15 节还要用。

<a id="ch3"></a>
## 3. 一次请求的全链路

### 3.1 每步做的，和按周期做的

每步都跑的只有三件：调度器定全组做 Prefill 还是 Decode（DP 组两轮投票，第 11 节），把长 Prompt 按预算切成 chunk；提交前向，同时让 CPU 做上一步的后处理（第 10 节）；解码时由草稿模块生成候选 token、按置信度分配验证预算（第 9 节）。

还有些事不是每步都做。固定 shape 的解码算子与投机验证在预热阶段被捕获进 Device Graph，之后每步只是 replay；EPLB 是攒够一个统计窗口才重排一次权重（第 12 节）。

### 3.2 chunk 切分发生在哪一层

同一步的切分策略，开源与闭源是两套。

**开源调度器只按 token 预算切。** 约束两条：单步 token 数不超过 `max_num_batched_tokens`，CP 大于 1 时按两倍 CP 规模对齐；单步 KV 总长不超过 `prefill_max_sum_seqlen_k`，默认 2M。`chunked_prefill` 默认关闭，此时 `max_num_batched_tokens` 必须不小于 `max_model_len`，超长请求直接拒收。

**带时间预算的切分在闭源的 Prefill Load Balancer 里。** 每步给一个 `compute_quota_limit`（纳秒），用拟合好的二次代价模型反解「恰好用完预算」的 query token 数，不超过 32,768 的上限，并对 DP 组做一次 MIN 归约把预算压到最紧的 rank。仓库里的 `FlopsEstimator` 只服务 MFU 统计，不参与切分决策。

<a id="ch4"></a>
## 4. 两类缓存：分页 Block 与按序列的 State Ring

显存里并存两种生命周期完全不同的缓存结构，简化成一个大 KV 池，会同时读错容量规划和落盘策略。

### 4.1 分页 Block 池

沿用 PagedAttention 的机制，只是块更大：每块固定 128 个 token，块内按 128 字节对齐（MXFP8 与稀疏 FP4 的 block 布局要求）。这两个常数在仓库里是硬编码的，没做成可调参数。

池里的 `ca_cache` 是压缩后的主 KV，每个 block 存 `block_size / ratio` 行。V4.1 每 token 存数据加 scale，per-16 FP4 时 288 字节，MXFP8 时 528 字节。

`ica_cache` 存稀疏索引用的 K，每 token 为 `index_head_dim / 2 + index_head_dim / 32`，也就是 FP4 数据加 per-32 的 UE8M0 scale。它服务 `DeepSelect` 的块级 top-k，注意力主路径的复杂度因此从随上下文长度变成随 top-k。

### 4.2 按序列的 State Ring

每条序列占一个固定 slot，slot 数 = `1.2 × max_num_seqs + 1`。每个 slot 是一个 `StateBlock`，从头到尾分两段：

stored region 是要跨请求持久化的 SWA 窗口，V4.1 存前 20 层，每 token 528 字节（512B FP8 数据 + 16B UE8M0 scale）。dropped region 则是 consumer 层的 SWA（不落盘，靠 prefill 重算）与压缩窗口的累加器 `ca_state` / `ica_state`。

关键在 ring 长度：`swa_cache` 是 `窗口 + 回溯余量`，`ca_state` / `ica_state` 是 `压缩比 + 回溯余量 − 1`，**都是常数，与上下文长度无关**。真正随长度线性增长的只有分页 Block 池。短请求高并发下 State 池会比 KV 池先满，原因就在这里。

![图 2｜两类缓存与 StateBlock 的内部布局](/assets/img/posts/deepinfer-ascend/fig-3-1-cache-layout.svg)

<a id="ch5"></a>
## 5. YOCO 截断：CED 结构下省掉哪部分计算

### 5.1 冗余从哪来

V4.1-Flash 是 40 层的 CED（Causal Encoder-Decoder）结构：前 20 层 encoder、后 20 层 decoder，总参数 552B，Prefill 激活约 8B、Decode 激活约 16B。层级 KV 复用（YOCO / CSA2）决定了数据流：

- **encoder 层是 KV 源**。它对全部输入 token 做完整前向，写全局 Block KV，同时产出一份共享 hidden。
- **decoder 层不再生成独立的全局 KV**。按照跨层拓扑，decoder 的 Block KV 由最后一层 encoder 的 hidden 投影得到；decoder 自身只算滑动窗口注意力（SWA）。

于是产生一处浪费：encoder 必须算满 100,000 行，这没办法；但 decoder 在后续解码中只会读靠近生成位置的有限窗口。若按常规做法把 100,000 行 hidden 全送进 decoder 做 Prefill，前面那 99,866 行既不写 Block KV，也不会被任何窗口读到。

官方文档给了个量化口径：精确重建 decoder 的 SWA，等价于把最后 128 个 token 过一遍 20 层 decoder，共 2,560 个 layer-token。

![图 3｜YOCO consumer prefill 截断](/assets/img/posts/deepinfer-ascend/fig-3-2-yoco.svg)

### 5.2 compact 不只是切一刀

官方给出的 V4.1 配置是 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 加 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`（代码里 mode 默认 `off`，KEEP_TOKENS 默认未设）。`compact_yoco_boundary()` 要同步压缩的不只是 hidden：

- 主 hidden 与 residual，按保留位置的索引做 gather；
- `HCLazyPostData` 里的四个 per-token 张量（`residual` / `post_layer_mix` / `comb_res_mix` / `pre_layer_mix`），因为 mHC 把残差流扩成了多条并行通路（第 8 节展开），残差侧不是一份数据；
- 跨层运行时的 `topk_indices` 与 `block_candidate_idxs`；
- 然后**主动清空** `candidate_mqa_lens` 与 `candidate_mqa_schedule_metadata`：query 行布局变了，这些派生量必须在新布局上重建。这一步最容易漏，漏了出的是静默错误。

CP 大于 1 时采用「**先 compact 再 CP**」，不能简单 gather：先选出保留行，再重做 zigzag 切分，并生成边界重分布索引。整个 batch 只有一个贡献者时走 broadcast，否则走 all-gather。

另一种更保守的模式是 `mask`：保留全部 query，只把 SWA 可见域收窄到「原始滑窗 ∩ 末尾 keep_tokens 矩形」。两种模式在保留区间内的注意力数值一致。`compact` 真的删掉前面那些行，省下计算；`mask` 保留原张量布局，只把可见域收窄，对齐和调试都省事。

### 5.3 keep_tokens 的下界

保留下来的后缀要覆盖局部滑窗的完整状态，以及投机解码回退时可能用到的历史。代码注释写的下界是 `KEEP_TOKENS ≥ window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS`：`window_size` 取自模型配置（V4.1 是 128），回溯项是配置值、默认 0，按公式下界就是 128。README 的 `KEEP_TOKENS=140` 满足它，并不奇怪。

容易算错的地方在这里。运行期另有一个回溯余量 `max(配置值, 3 × nextn + 1)`，nextn 取代码默认的 5 时是 16，那是给 slot ring buffer 预留的，跟公式里的回溯项不是同一个数：公式读配置值，不读这个运行期结果。而生产说的 134 = 128 + 6，那 6 个位置既不是 16，也不是给投机回退用的，它接的是「decode 期间副本区的复制位置最多越过 128 边界 5 个 token」。三个数三种口径，不能相互加减。

<a id="ch6"></a>
## 6. 落盘粒度、介质与命中判定

### 6.1 只在 128 的倍数落盘

prefill 结束后，在序列末尾预留一个 token 再向下取整到 128 的倍数；一个完整的 128 单位都凑不出来，这一轮就不落。chunked prefill 期间不落盘，只在最后一个 chunk 落。decode 期间在显存里额外分配一块副本区，每次请求跨过 128 边界就把当前窗口复制过去，请求结束时取最近一次完成的拷贝，挂载点同样向下取整。

落盘内容只有 SWA：20 层 × 134 token × 528 字节 = 1,415,040 字节，约 1.35 MiB 一条序列。压缩 KV 不进落盘路径。压缩窗口的边界天然对齐 128 的落盘粒度，没有跨边界依赖，重建代价可控，所以 `StateBlock` 把 `ca_state` / `ica_state` 放在 dropped region。

### 6.2 介质与命中

**落盘介质同样不是 3FS。** 走 3FS 的只有分页 Block KV；SWA 只留在产出它的机器的 host 内存里，单副本。Entrypoint 维护一份「逻辑统一、物理按键分区」的内存目录记录谁持有它，跨机命中通过 400G VLAN 回拉。

命中判定还要受 YOCO 约束：对长度 `L` 的输入，最大命中长度不超过 `L − 134`。在上界内先查 Block KV 得到 `L1`（128 的倍数），再查 `L1 − 128` 到 `L1` 这段 SWA：命中取 `L1`，未命中退一个块取 `L1 − 128` 并重算这 128 个 token。SWA Bounded Replay 在 encoder 侧干的就是这件事：回放代价只取决于固定的 128 token 窗口和固定的 20 层 decoder，不随上下文长度增长。

粒度还带来一个取舍：打开 prefill 额外存 state 的开关后，kvstore 视角的 SWA ring 会多存 128 个 token 再加 `KEEP_TOKENS`。prefill 结束不一定落在 128 的倍数上，不多存一段，多轮请求的第 2 轮就命不中。

<a id="ch7"></a>
## 7. Engram：按词表分片的单边 RDMA 预取

### 7.1 瓶颈在访存延迟

Engram 层用哈希 token n-gram 查一张大型 FP8 嵌入表。表大到单卡显存放不下，而每步前向只读其中极少数行，所以瓶颈不在 FLOPS，而在表放在哪、随机访存延迟多少。

### 7.2 ENP 分片与两条路径

生产上用独立的并行组 ENP（Engram Parallel）**按词表维度分片**：prefill 用 ENP8，decode 用与 DP/EP 相同的规模。

- **GPU 路径**：词表存在本机 host 内存，每个 rank 只持有 `1/ENP` 的分片，并把这块内存注册给 RDMA。前向开始时发一次单边 RDMA 读，网卡在后台把数据从 host 搬到 GPU；scale 部分很小，常驻显存走 NVLink。CPU 侧不参与拷贝，也没有 H2D 的同步等待。
- **NPU 路径**：目前不支持 Engram 的 CPU offload，整张表留在 NPU 显存里。`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 在 ascend 平台上被强制为真，配置关不掉。

<a id="ch8"></a>
## 8. Mega 系列：融的是哪几步

### 8.1 三个融合入口

MoE 解码阶段单卡每步的 token 数远小于 Prefill。如果把路由分发、专家 GEMM、结果聚合、门控、残差都拆成独立 kernel，会付两笔刚性开销：中间激活反复写回 HBM，以及几十个微小 kernel 的连续 launch 延迟。

底层是六套自研组件：`FlashMLA`（稀疏注意力）、`DeepGEMM`（BF16 到 FP4 的矩阵乘）、`DeepEP`（专家并行通信）、`DeepSelect`（稀疏块筛选）、`TileKernels`、以及自定义 TileLang 算子。在这之上，高频路径合并成三个算子：

`MegaMoE` 把 token dispatch、专家 GEMM、combine 收进一个 kernel；`MegaGate` 把门控打分（含 correction bias、图像 token 偏置、scoring 函数）、top-k 选择、EPLB 逻辑专家到物理专家的映射、以及缩放系数收进一次调用，直接产出 `topk_idx` 与 `topk_weights`。

`Mega-MHC` 针对的是 mHC 这个结构：它把残差流从单路扩成 `hc_mult` 条并行通路，每个子层前后各做一次混合。`Mega-MHC` 把上一子层的 post 混合、本子层的 pre 混合、RMSNorm，以及后续 GEMM 需要的 FP8/FP4 量化布局一次做完。

### 8.2 融合的前提

三个算子在设计上把准备工作提前了：布局与缓冲要在更早的阶段就绪，运行时只是调用。

`MegaMoE` 要求激活是 E4M3、且要有预分配的激活与 scale 缓冲区（激活层的校验代码里直接 assert），权重还要先经 `transform_weights_for_mega_moe()` 重排成 packed 布局。`Mega-MHC` 只在 `hc_mult == 4` 且通道数满足对齐条件时才走快路径。

### 8.3 EP 超过 32 之后

官方文档对 `MegaMoE` 的定性很干脆：在 scale-up 域内它是通用解，无论 EP 多大、batch 多大都明显快过非融合版本。但有个反直觉的边界：**decode 侧 EP 超过 32 后，`MegaMoE` 的性能不再随 EP 增长**。

原因不复杂：EP 变大原本是为了提高算术强度、摆脱带宽瓶颈，一旦不再受带宽限制，多出来的只有通信与同步开销；而且同一超节点里跑多个任务会互相干扰，所以部署上会给整个超节点一个 EP 组。

开源版与内部版在算子层面还有一点差距：`FlashMLA` 少了一处手工 SASS 优化，decode kernel 慢 5%–10%，但端到端差距不超过 5%。

<a id="ch9"></a>
## 9. DSpark：全局验证预算，按接受率分配

### 9.1 四步分配

固定长度的投机解码有明显错配：每步固定验证 5 个草稿 token，但高熵分支上后几个 token 的接受概率极低，验证它们只拉高单步耗时。

DSpark 采用全局预算加二次分配，而不是各请求独立算最优前缀长度：

1. **实测并在线修正启动曲线**。离线 profile 出（graph size，forward 耗时）的采样点，按模型与并行配置 hash 缓存（TTL 1 小时）。运行期维护两个估计量：一是「耗时对 graph size 的斜率」，先在同一个 graph size 内部取中位数，再跨 graph size 取一次；二是 sampler 耗时按 `num_seqs` 聚合的中位数。
2. **选全局预算 `Q`**。对每个候选 graph 档位算「本 rank 期望拿到多少 token」与「这一步要多久」，取吞吐最大的档位。
3. **按接受率分配**。`Q` 减去 `num_seqs` 之后的额外位置，按每个请求每个草稿位上的接受率降序分配，接受率高的位置优先拿预算。
4. **DP 组内对齐 `Q`**。各 rank 各自算出的 `Q` 必须统一，否则 MoE 的 all-to-all 形状对不上。策略有四档：各算各的、取 rank 局部最优的中位数、在区间上做 MAX 归约、以及把期望 token 数做 SUM 耗时做 MAX 后重选。

### 9.2 累乘与错位一轮

接受率是累乘的：每个请求的 5 个位置做 `accept_rate *= confidence[i][j]`，得到位置级的累计接受率。

更关键的是错开一轮：算 `Q` 用第 N−2 轮的接受率，分配每请求长度用第 N−1 轮的。原因是必须保证 `confidence_{i+1..}` 不会反过来影响 `draft_token_i` 是否被验证，否则「验证哪些 token」就依赖了「这些 token 的验证结果」，闭环自指。

ZOS 打开时，第 3 步不能在 CPU 上做。调度第 N+1 步时，第 N 步的 confidence 还没回来。所以 CPU 只负责定预算 `Q` 和长度上界，每请求的分配在 GPU 上由 TileLang kernel 完成（累乘、全局排序取 top-k、融合 remap scatter），结果写回 pinned 的 host buffer 供采样使用。

置信度本身可校准：`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE` 支持给每档草稿位单独设温度，也就是说这个 head 输出的概率需要做温度缩放。

### 9.3 收益取决于工作点

官方在 Open-PerfectBlend 上给了 EP64/DP64 的对比，动态长度验证把每步验证量从固定 5.00 压到 3.2–4.4（约 −30%），平均接受长度基本不变（固定 3.29，动态 3.20）：

| 并发（seqs/rank） | 固定-5 验证量 | 动态验证量 | 固定-5 吞吐 | 动态吞吐 | 增益 |
|------|------|------|------|------|------|
| 16 | 5 | 4.44 | 4891 | 4816 | −1.5% |
| 32 | 5 | 3.65 | 8964 | 9111 | +1.6% |
| 48 | 5 | 3.94 | 12032 | 12467 | +3.6% |
| 60 | 5 | 3.58 | 13730 | 14466 | +5.4% |
| 72 | 5 | 3.24 | 14962 | 15961 | +6.7% |
| 96 | 5 | 3.24 | 16817 | 18660 | +11.0% |

低并发时是负收益：16 并发下每步本来就受启动开销支配，少验证两个 token 换不来等比例的步时下降，接受长度却真的掉了一点。到生产工作点（每 rank 约 60 并发）才是 +4–7%。

---

<a id="ch10"></a>
## 10. ZOS：把后处理挪到下一步

只要主机侧的批调度与后处理耗时不超过设备单步执行时间，CPU 开销就不会暴露在端到端延迟里。

### 10.1 流水线重排

同步循环里，每一步是「调度 → 前向 → 采样 → 后处理」。后处理之前必须做一次 GPU-CPU 同步拿采样结果，于是设备在后处理和下一步调度期间是空的。

ZOS（`DEEPINFER_ZERO_OVERHEAD_SCHEDULING`）把顺序改成：调度第 N+1 步 → 提交第 N+1 步前向 → 做第 N 步后处理 → 提交第 N+1 步采样。后处理落在下一步前向的设备执行窗口里。

单步内部的调用顺序：

```python
# worker.execute_model_step()：机制示意，保留真实调用顺序
main_model_output = self.model_runner.execute_main_model(...)      # 1. forward 当前步
request_outputs   = self._post_process_step(self.prev_step_state)  # 2. 后处理上一步（与上面重叠）
sampler_output    = self.model_runner.execute_sample(...)          # 3. sample 当前步
self.prev_step_state = curr_step_state                             # 4. 挂起，留给下一步消化
```

ZOS 同时作用于 Prefill 与 Decode：两步的后处理都被推迟到下一次前向背后。开关按引擎角色区分：`NORMAL` 与 `COMPLETION` 默认开，`PROMPT` 默认关。P/D 分离部署里 Prefill 引擎拿不到这条收益，它的收益来自负载均衡器侧的「用当前步剩余时间预取下一批请求」。

### 10.2 滞后一步的元数据

后处理推迟，意味着 CPU 侧看到的 `seqlens_q` / `seqlens_k` 比设备慢一步。本步 batch 与上一步有交集时，长度要用上一步的采样结果修正：`prepare_zos_inputs()` 返回一份 remap 与修正后的长度，把修正打进 GPU kernel，CPU 侧再用写回值覆盖本地元数据。同一机制也衔接 prefill 与 decode：在途 chunk 计入 cached 长度与 KV 预留，最后一个 chunk 采样出的 token 与占位草稿直接以 device 输入交给第一步 decode，不绕回 CPU。这一步省掉的正是 prefill 交棒 decode 时那次 host 同步屏障。

### 10.3 抢占：终止而非重算

开源版里 `SchedulerConfig._verify_args()` 有一条硬断言，要求 `stop_preempted_request` 恒为真，也就是抢占即终止。代码里的重算分支（重置后重新入队）存在，但被产品化关闭了。注释写明了原因：恢复重算之前，要先解决「多个未完成的 prefill chunk 超过 90% KV 水位后无法续跑」的问题。

`COMPLETION` 引擎在构造期就会被拦：它没有 prefill 通道，无法重算被抢占的请求，必须配 `stop_preempted_request=true` 才能启动。

结构化输出请求再多一层约束：SO 状态无法重算，被抢占时以失败结束。SO 的编译本身与运行解耦：编译机把格式编译成文法自动机，运行时每步推进自动机、生成合法 token 掩码，编译结果缓存起来供后续请求复用。

<a id="ch11"></a>
## 11. DP 相位共识：两轮 all-reduce 投票

### 11.1 相位错配的代价

生产配置是 `#DP = #EP`、Attention 走数据并行。两类层对同步的要求完全不同：Attention 层每个 rank 独立处理自己队列的请求，彼此没有数据依赖；MoE 层每层都要全局 all-to-all，所有 rank 必须同时抵达同一个通信点。

如果各 rank 独立决定这一步做 Prefill 还是 Decode，就会相位错配：一个 rank 队列里来了长 Prompt 走 Prefill（单步几十毫秒），其余 rank 只有解码请求走 Decode（单步几毫秒）。到了 MoE 的 all-to-all 屏障，快卡空等慢卡是小事，不同相位对应的算子路径与通信缓冲格式不一致才是硬故障。

### 11.2 两轮 all-reduce 投票

C++ 调度器的处理方式是**按尝试点投票**，不是每步都投：

- **ALL 点**：每 70 个 decode step 一次（可通过 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL` 调整）。所有 rank 都有活才做，避免一个 rank 干活、其余陪跑空 prompt step。
- **ANY 点**：每 100 个 decode step 一次。任一 rank 有活就全员一起做，给孤立 rank 兜底，防止它的 prefill 被饿死。两类点重合时按 ANY 算。

投票本身是两轮 MIN 归约：

```text
第一轮  want = (gpu_cache_usage <= 0.9) && 队头有可调度的 prompt
        ANY 点：MIN(want ? 0 : 1) == 0   // 任一 rank 想做
        ALL 点：MIN(want ? 1 : 0) == 1   // 全员想做

第二轮  MIN(outputs ? 0 : 1) == 0        // 这一轮真的有人排出了 prefill
```

第二轮是必须的：`want` 只看了队列非空，实际调度仍可能因为 slot 满或 KV 块不够而空手。如果全组都空手还硬做一次空 prompt step，`decode_step` 会被清零，下一步接着投票、接着空手，running 队列满加 waiting 非空就死循环了。所以「全组空手必须转 decode」是一条防止活锁的规则，不是优化。组内确实有 rank 在做 prompt 时，其余 rank 返回空 prompt step 保持步型一致。

### 11.3 为什么生产不用 CP

仓库保留了完整的 CP 实现（镜像准备、zigzag 切分、CP 对齐、YOCO 的「先 compact 再 CP」），但生产没启用。理由很实在：CP 能把长序列切开降低尾 TTFT，但实测比 DP 端到端慢约 5%，还会恶化专家并行的负载均衡；V4.1 在完全未命中缓存时首字延迟已可接受，所以没上。

<a id="ch12"></a>
## 12. EPLB 与确定性

### 12.1 两阶段确定性重排

Wide-EP 下特定领域流量会把少数热点专家打爆。EPLB 分两阶段：

1. **冗余复制**。除自己负责的专家外，每张卡再持有若干冗余槽位承载热点专家的副本，数量从配置值向上取整，使总专家数是 `ep_size` 的倍数。
2. **确定性放置与原地重排**。先按「每副本历史总负载 / 副本数」降序排列，再做逐专家的贪心放置，目标函数是逐层的 `Σ_step max_rank(该 rank 上所有专家的负载)`，先取每步最慢 rank、再跨步求和。这样优化的是尾延迟，不是平均负载。

「确定性」靠两处实现：排序用 stable sort 保留原槽位顺序；负载上叠加一个「专家编号 × 1e-4」的偏移量，数值相同的历史负载因此有唯一顺序。这是序号偏移，不是通用的 epsilon 容差。

分布式执行时每个 rank 只算自己负责的那几层，再 all_gather 合并成全量布局，调度开销不随总层数线性增长。权重搬运走 NVLink 上的对称内存；NPU 走 UDMA 通路（第 14 节）。

### 12.2 Prefill 与 Decode 的参数差异

代码里只有一个间隔变量（`DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL`，默认 0 即关闭）和一个统计窗口（`DEEPINFER_EXPERT_COUNT_WINDOW_SIZE`，默认 100）。prefill 与 decode 用不同参数，是部署侧分别注入的：

| 阶段 | 每卡冗余专家 | 统计窗口 | 重排间隔 | 实测最慢 rank / 均值 |
|------|------|------|------|------|
| Prefill | 从 4 起步，向上取整到 `ep_size` 倍数 | 100 步 | 1,000 步 | 1.074（EP4DP4）/ 1.045（EP2DP2） |
| Decode | 从 1 起步，EP64 下取整后为 7 | 1,000 步 | 10,000 步 | 1.090 |

首次重排会提前到 3/4 周期就触发（延迟量取间隔的四分之一），用来尽早纠正冷启动的倾斜。P/D 分离场景下 Prefill 侧是否参与重排由 `DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE` 决定，NORMAL 引擎默认在 prefill step 跳过。

### 12.3 Batch-Invariant 与确定性采样

浮点加法不满足结合律，`(a + b) + c` 与 `a + (b + c)` 会有尾数差异。高峰期与低谷期拼出的 batch 不同，规约顺序随之变化，同一输入的 logits 就会漂移，采样后可能输出完全不同的文本。

两级开关：

- `DEEPINFER_BATCH_INVARIANT=1`：固定规约路径（attention backend、专家归约顺序都受影响，userbuffer 里还会关掉多路归约），同一输入在不同 batch 组合下得到比特级一致的 logits。
- 再叠加 `DEEPINFER_ENABLE_MTP_VARLEN=0` 与固定 `seq_seed`：关掉变长投机、锁定随机种子，相同输入与采样参数得到完全一致的输出序列。

代价是慢。评测脚本里这个开关的帮助文本直接标了 slower，所以它主要用在回归测试与效果对齐，不是线上默认。

---

<a id="ch13"></a>
## 13. 双后端的落地方式

### 13.1 构建期切换

国产卡的适配以前验到「模型能跑通前向」就算过，这次多验了两样：软件栈的有效算力离硬件物理算力比还有多远，真实流量下的单位经济账跑出来是什么数。

![图 4｜DEEPINFER_ACCELERATOR 的双后端结构](/assets/img/posts/deepinfer-ascend/fig-7-1-backend.svg)

`DEEPINFER_ACCELERATOR` 主要落在三处，每一处都在构建期决定：

1. 构建脚本按平台选择依赖清单；
2. vendor 子模块的构建目标随之切换：NVIDIA 侧编四个核心库，Ascend 侧换成对应版本并额外编译 ACLSHMEM（1.7.0+multilink，带 UDMA 支持）；
3. 运行期平台层按平台走不同的内存与设备 API。

### 13.2 算子层对应

TileLang 算子在仓库里分成 cuda 与 asc 两套实现，上层调用不变；Ascend 侧由 bisheng 以 `--npu-arch=dav-3510` 编译（可用 `ASCEND_NPU_ARCH` 覆盖）。

DeepSeek 的核心策略是**底层用高层编译语言屏蔽指令集差异，上层与 NVIDIA 保持 1:1 API 兼容**：`DeepGEMM-Ascend` 覆盖 BF16 到 FP4 与 Mega 系列算子，`DeepEP-Ascend` 对齐 buffer API，在 950DT 加 CANN 9.2.0 下 EP8 的 dispatch 带宽达到 373–375 GB/s。

<a id="ch14"></a>
## 14. 昇腾 950DT 的四个系统级适配

只做 API 对齐能保证功能正确，发挥不出 NPU 微架构特性。11 月 28 日那版针对片上缓存、DMA 引擎与超节点拓扑做了四件事。

### 14.1 算子面补齐

新增融合注意力、`Mega Gate`、`Mega-MHC`、FP8 einsum 输出与原生 `DeepSelect`，并完整实现 batch-invariant 推理与确定性采样，压低碎算子带来的片上缓存与 HBM 搬运开销。

### 14.2 UDMA 加速专家重排

周期性重排要跨卡搬权重，直接影响在线尾延迟。昇腾路径用 ACLSHMEM 的 UDMA 做拷贝：按 peer 数量配置 QP 数与网络层，要求源与目的张量连续，满足条件走 fast path。分派很直白：GPU 走进程间 IPC，NPU 走 SHMEM UDMA。

### 14.3 KV 按 1GiB 大页池核算

昇腾侧的 KV 容量核算建在**设备侧 HBM 的 1GiB 大页池**上：

```python
def get_free_1g_bytes(self) -> int:
    """Return free bytes in the 1GiB huge-page pool for the current NPU device."""
    ...  # aclrtGetMemInfo(ACL_HBM_MEM_HUGE1G, ...)
```

用途在 KV 容量规划里：先 profile 出每卡可用 KV 预算，全局 SUM 归约求平均得到统一计划大小；NPU 上计划大小按 1GiB 向下取整；再用每卡「1G 空闲块数 / cache_block_size」做一次全局 MIN 归约，取所有 rank 中最紧的那个值封顶。

它真正约束的是：1GiB 大页池要求全组共享的 KV 按 1GiB 对齐、且每张卡都放得下，所以必须取最紧的那张卡。少做这一步，就会出现「rank 之间 KV 块数不一致、组内 batch 形状对不上」。

仓库里另一处大页代码属于共享内存池的 2MiB THP 折叠（`MADV_HUGEPAGE` 加 `MADV_COLLAPSE`），那是给跨进程共享的 pinned host 内存用的，与 KV 分配无关。

### 14.4 非对称超节点配比

官方 benchmark 在单超节点 scale-up 域内跑：SM100 用 **4 卡 Prefill + 64 卡 Decode**，昇腾 950 用 **8 卡 Prefill + 64 卡 Decode**，靠增加 Prefill 卡数配比把首字延迟压住。

<a id="ch15"></a>
## 15. 生产数字与单位经济

### 15.1 生产实测数据

12 月 1 日官方公布的 `华为昇腾 950DT-PC16 UBL128` 真实生产流量数据（80% 负载、平均输入 98K Tokens、闲时价格口径）：

| 对比维度（V4.1-Flash 生产实测） | 昇腾 950DT-PC16 UBL128 | 竞品参考（行业比对指向 B200/GB200） | 比例与硬件对齐度 |
|------|------|------|------|
| **P50 / P90 首字时延** | 277 ms / 459 ms | — | 98K 输入下满足实时交互要求 |
| **单流输出速度** | 138 Tokens/s | 239 Tokens/s | 约 57.7% |
| **单卡解码吞吐** | 7,409 tps | 17,840 tps | 约 41.5%，同等总吞吐约需 2.4 倍卡数 |
| **每卡每小时收入（闲时）** | 117.9 元 | 318.1 元 | 约 37.1%，略超 1/3 |
| **FlashMLA 稀疏算力参考** | 425 / 372 TFLOPS（预填充 / 解码） | 1,350 / 1,024 TFLOPS（B200） | 端到端产出比与底层算力比同量级 |

### 15.2 怎么读这组数

**底层稀疏算力约为竞品的 1/3，端到端每卡每小时商业产出达到 37.1%。** 稀疏算力比是 425/1350 ≈ 31%、372/1024 ≈ 36%，收入比 117.9/318.1 = 37.05%，与官方文档的美元口径 17.6/47.5 一致。

制程与峰值算力的差距还在，但软件栈与调度带来的效率折损已经被压得很小。按单位 Token 成本算，昇腾集群在真实流量上已经能对标竞品的 37%。

<a id="ch16"></a>
## 16. 硬件约束、代际分化与外溢

### 16.1 构建链的刚性耦合

昇腾构建链的版本耦合很紧。按 [Discussion #308](https://github.com/deepseek-ai/DeepInfer/discussions/308) 在 openEuler 加 950DT 上的实测：编译首个 vendor 扩展时，构建走 bisheng（clang 15.0.5）；即使宿主机按 README 装了 GCC ≥ 13，CANN 头文件仍会拉进系统 GCC 12 的 libstdc++，触发 C++20 语法冲突。另外 12 月代码要求 CANN 9.3，配套 HDK 驱动升级会影响到存量集群上的 `vLLM-Ascend 9.2.1` 基线。

这不是修一个 flag 能解决的，它反映的是编译器、CANN 头文件、系统 libstdc++ 三方版本没有统一约束。

### 16.2 950 与 910B/C 的代际分化

官方主线聚焦 950（`dav-3510`）与超节点架构。存量规模更大的 **910B (A2) / 910C (A3)** 目前主要靠社区 PR 与 RFC（W8A8 权重转换、A2/A3 架构探测）推进向下兼容。用 910B/C 的团队拿不到 950DT 的二进制优化收益，精度格式与互联带宽都得二次适配。

### 16.3 社区合入与分工边界

DeepInfer 开源后，[SGLang](https://www.lmsys.org/blog/2026-10-24-dsv41-deepinfer/) 与 vLLM 很快把 Mega 系列算子、`DSpark`、`SWA Bounded Replay` 与 `Engram` 的优化合入主干，并在各自测试配置下追平甚至局部反超。

模型团队把离线内核和算子栈开源出来，在线服务那套（API Server、分层缓存、P/D 编排）交给通用框架补齐，两边的边界已经划得很清楚了。国产卡这边也类似：TileLang 编译、UDMA 搬运、1GiB 大页 KV 这些活由模型厂商自己做，单卡参数的差距还得等制程。

---

## 附：结论与代码位置的对照

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| 128 token/block、128B 对齐 | `model_executor/model_metadata_utils.py` | `resolved_tokens_per_block() → 128` |
| StateBlock 两段布局与字节数 | `worker/cache_engine.py` | SWA 528 B/token，ca 288 / 528 B |
| YOCO compact 与 CP 边界重分布 | `v4_modules/yoco.py`、`input_metadata/yoco.py` | `KEEP_TOKENS = 140` |
| keep_tokens 下界与回溯余量 | `environ.py` | `MAX_BACKTRACKING = 0` |
| Mega 系列的真实入口 | `v4_modules/mlp.py`、`v4_modules/hc.py`、`layers/layernorm.py` | `hc_mult == 4` |
| DSpark 预算与分配 | `csrc/engine/mtp_varlen.hpp`、`tilelang_ops/schedule_mtp_varlen.py` | TTL 3600 s、窗口 5000 步 |
| ZOS 单步顺序与滞后修正 | `worker/worker.py`、`input_metadata/prepare_tensor_input_zos.py` | — |
| 抢占即终止的断言 | `config.py`、`csrc/engine/scheduler.hpp` | 水位 0.9 |
| DP 相位两轮投票 | `csrc/engine/scheduler.hpp` | 70 / 100 步 |
| EPLB 贪心与序号偏移 | `model_executor/eplb/policy.py`、`tilelang_ops/eplb_schedule.py` | `1e-4 × expert_id` |
| 1GiB 大页池 KV 核算 | `platform.py`、`worker/base.py` | `ACL_HBM_MEM_HUGE1G` |
| UDMA 权重搬运 | `csrc/eplb/asc/udma_copy.cpp` | `ACLSHMEM_DATA_OP_UDMA` |

`LLM Infra` · `DeepInfer` · `Ascend`
