---
layout: post
title: "Skydive 解析：全双工推理架构与 SGLive 对照"
date: 2026-12-22 21:30:00 +0800
categories: [LLM Infra, Multimodal]
tags: [skydive, full-duplex, sglang-omni, sglive, multimodal-inference, kv-cache, webrtc, computer-use, robotics, action-chunking]
description: "拆解 Skydive 的协议、全双工训练与流式推理，并对照 SGLive 与机器人动作实测。"
math: true
toc: true
---

Skydive（OpenAI 于 2026 年 12 月发布）最反直觉的地方在于：**它没有换更强的新模型，底层跑的还是 GPT-6.1 Terra**。

但它把“看到新信息后点击”的速度提高了 **17 倍（Default）到 26 倍（Fastest，最高每分钟约 300 次点击）**。在 OSWorld 2.1 上，平均任务耗时从 **11 分钟降到 2 分钟**，准确率基本持平。

提速的核心不在模型参数，而在交互管道。它把传统 Computer Use “截屏 → 上传 → 思考 → 点击 → 再截屏”的**回合制**，改成了画面、语音和动作同时流动的**全双工连续流**。

## 太长不看（TL;DR）

1. **客户端按实时音视频会议重写**。社区对 macOS 客户端的协议分析显示，Skydive 用 WebRTC 持久连接同步传输 H.264 画面、Opus 语音和有序 DataChannel，命令按 `begin / delta / ready / cancelled` 分段下发，并在本地拒收过期点击，叠加两级实时安全复核。
2. **只改推理引擎跑不出全双工，训练方式先变了**。序列按时间槽交错排布，模型必须先学会在无变化的片段里输出静默标记，并在训练期纳入中途撤回、回执错位、滑窗裁剪与动态思考深度。
3. **云端推理卡在持续写 KV 和截止时间调度**。因果注意力不允许原地改写旧帧 KV，只能尾部追加再按模态裁剪并重旋转 RoPE；过载时要在入口直接丢旧视频帧，并按动作有效期限制其他会话的 Prefill 块大小。
4. **对照 SGLang-Omni（SGLive）能看清开源卡在哪**。SGLang-Omni 跑通了原生全双工语音 `/v1/realtime`，但落到操控电脑的 SGLive 仍要退回 `ASR → 路由 LLM → 独立 VLM` 级联（首动作 p50 为 `1.33 s`），卡在会话内动作注入、按模态淘汰 KV 与跨服务抢占。
5. **放进物理机器人后，光压模型延迟很快撞墙**。复算 RoboDojo 124 次动作，决策中位数 `688 ms`，源画面到首个控制步却要 `1,272 ms`，中间多出 `556 ms` 链路开销；6 局里有 4 局在差几毫米时提前报 `done`，高频画面补不了物理测量盲区。

---

## 1. Skydive 把客户端改成了实时音视频软件

和传统静态截图轮询的 Computer Use 相比，Skydive 跳出了“调 HTTP 接口传图”的交互结构：

| 维度 | 传统 Computer Use（截图轮询） | OpenAI Skydive |
|---|---|---|
| **交互方式** | 半双工回合制：每步等上一轮完全结束再截新图 | **全双工连续流**：动作执行期间继续收画面和语音 |
| **视觉输入** | 离散静态截图，看不见动画和加载过程 | **H.264 连续视频流**，能持续观察页面变化 |
| **语音输入** | 先经 ASR 转文字，用户说完才触发下一轮 | **48 kHz Opus 原始音频流直通模型**，中途随时可插话 |
| **输出通道** | 单轮返回完整键鼠命令 | 流式下发键鼠指令 + 屏幕透明画布标注（圈选、文字批注） |
| **任务耗时** | OSWorld 2.1 约 11 分钟 / 任务 | **约 2 分钟 / 任务** |

单步点击最高快 26 倍，完整任务快约 5.5 倍（总耗时降约 82%），差额来自环境本身的开销。持续推流省掉了“做完再发请求要新截图”的空转，也能让模型在网页加载期间继续听语音、准备下一步，但省不掉应用渲染和磁盘读写。

还要注意一个口径区别：每分钟 300 次点击指的是持续输出节拍，不等于视觉编码器每秒完整处理了 300 帧独立画面，也替代不了目标随机出现时的 P95 反应延迟。

![回合制截屏轮询与全双工流式重叠对比](/assets/img/posts/skydive-full-duplex-inference/fig-01-turn-based-vs-duplex.svg)

结合社区（`OttoOps/opendyv` 与 `colonelpanic8/freefall`）对 macOS 客户端的协议分析，传输层和客户端做了四项关键改造。

首先是 **WebRTC 持久三流**。客户端和服务端维持一条 WebRTC 长连接：桌面走 H.264 视频轨，语音走双向 48 kHz Opus 音频轨，结构化命令和回执走预协商的有序 DataChannel。动作还在本地执行时，新画面和新语音已经在流向云端，截屏往返消失了。

其次是**单调时钟遥测与本地拒收**。每一帧都带着采集时间戳送往云端，服务端回传逐帧耗时，把采集、推理和执行对齐在同一套本地单调时钟里。一旦界面已经切换，或用户动手接管了键鼠，客户端就直接 `nack` 退回晚到的旧命令，避免点到刚消失或刚弹出来的按钮。

第三是**把动作拆成可撤销流水线**。命令不必等全部参数吐完再发，会分成 `begin`、`delta`、`ready`、`cancelled` 四个状态分段推进。画屏幕标注、追加预览文本这类无副作用操作，收到片段就能先渲染；点击确认、回车提交这类不可逆动作，必须等到 `ready` 才交给执行器，之前收到 `cancelled` 就直接丢弃。需要注意，DataChannel 有序只保证通道内消息不乱序，命令先到本机并不说明某一特定视频帧已经被模型消费。

最后是**两级实时安全拦截**。操作快 20 倍，提示词注入和误删文件的破坏速度也会快 20 倍。Terra 系统卡 §10.4.2 披露，动作落地前要过两道关：第一层轻量快速探针做全量低延迟初筛，命中风险才同步升级给第二层推理审核器拦下。此外，客户端协议允许本地保管任务与历史分页，断线重连时按页回传服务端续接上下文。

---

## 2. 训练和云端推理到底难在哪

OpenAI 没有公开训练细节和云端引擎源码。但开源社区几天内就复刻出了类似 WebRTC 客户端（比如 Python 版 Freefall 每 100 ms 轮询画面差异的 `_replan_watch()`），一接普通模型却立刻卡在延迟、打断和显存上。对照开源全双工实现（MiniCPM-o、Aero Realtime、StreamingVLM），真正的门槛在训练和云端推理两头。

### 2.1 训练方式的变化：从静态图文问答切到时间轴交错

传统文本 LLM 和普通 VLM 的训练序列是静态拼装的 `[System] → [User] → [Assistant + EOS]`。时间在序列里不存在，loss 只算在回复段，模型拿到发言权就会一路吐到结束符。把这种模型硬塞进流式循环，它既不知道无事发生时该闭嘴，也很难在动作吐到一半时中途收手。

![全双工时间槽训练序列与推理期 KV 滑窗机制](/assets/img/posts/skydive-full-duplex-inference/fig-02-training-and-kv-window.svg)

第一项变化是**时间槽交错与静默监督**。全双工模型把连续时间切成固定步长的多模态序列：Aero Realtime 按约 80 ms 切槽，对齐接收音频并显式监督模型输出文本还是 `<SILENCE>`；MiniCPM-o 按秒切分音视频 unit，在每个 unit 末尾决定继续听还是开口。桌面操作里超过八成时间片画面几乎不动，学会什么时候不输出，和学会什么时候点击一样重要。

第二项变化是**把打断撤回、异步错位和滑窗裁剪提前练进权重**。常规 SFT 全是顺畅写完的完美轨迹，自回归惯性极强。全双工训练必须混入动作吐到一半被语音打断撤回的样本，也要混入回执错位样本：比如语音已到 200 ms、画面停在 167 ms、上一条点击回执还在路上。这样能防止模型看着点击前的旧图误判没点中，接着连点两次。StreamingVLM 的实验还表明，训练时若按全历史算注意力，线上裁掉旧视觉帧并前移位置后输出稳定性会明显退化。因此训练期就要上流式掩码：保住开头系统锚点、缩短视觉窗口、拉长文本指令和动作历史窗口。

第三项变化是**视觉压缩与单模型动态思考深度**。高分辨率截图走常规 ViT 动辄上千 token，5 fps 连续喂几秒就能打穿 Prefill，编码层必须压低单帧 token 增量，语音也要绕过 ASR/TTS 级联直进主干。输出侧同样如此：旧版 Computer Use 慢，很大一部分花在每次点击前都要写长思维链。Skydive 协议层直接暴露了从 `none` 到 `xhigh` 六档 `reasoning_effort`：确定性高的点击直出坐标，遇到歧义和多步规划再拉长推理。

### 2.2 推理引擎的硬约束：流式 KV、显存带宽与截止时间调度

沿着 MiniCPM-o 的开源源码，可以直接看到一条全双工序列如何在单次推理循环里边看边算：

```python
# 依据 MiniCPM-o DuplexCapability.streaming_prefill() / streaming_generate() 简化
# 同一条推理序列长期驻留历史 KV Cache
decoder.feed(vision_embeddings)
pending_logits, _ = decoder.feed(audio_embeddings, return_logits=True)

# 接走预填充末位算好的分布，省掉一次额外前向，直接决定继续听还是输出
logits, pending_logits = pending_logits, None
decision = sample_with_session_constraints(logits)
```

这段循环背后藏着一套和无状态文本 Serving 截然不同的约束。

**只能尾部追加，不能原地改写旧帧 KV**。MiniCPM-o 在 `finalize_unit()` 里异步补单元结束符并触发滑窗裁剪，下一次增量 Prefill 必须严格等上一次 `finalize_unit()` 跑完，否则按旧长度去索引裁过的缓存，位置编码会全部错位。另一个直觉陷阱是局部重算：桌面往往只有光标或一小块菜单动了，很容易想到只替换变化图块那几行的 KV。但在因果注意力里，第 $$\ell$$ 层第 $$i$$ 位置的键向量已经混入了上一层整个前缀的信息，原地改旧帧会从第 2 层起污染后面整段缓存。系统只能把新帧作为新时刻观测追加到尾部，旧帧留作历史不动。

**滑窗重旋转与草稿回滚代价**。一直尾追加很快撑爆显存。淘汰旧块时（如 `drop_tokens_from_cache()`），引擎跳过开头系统锚点裁掉旧视觉区间，再对保留的后缀 K 乘相位矩阵 $$R(p'-p)$$ 做一维 RoPE 前移。但旋转只能改相位，抹不掉 $$k$$ 里已经吸收的旧帧语义。遇到中途打断、需要撤回刚吐出几步的草稿时，纯 Attention 分页缓存（Paged KV） 靠末页写时复制（COW）隔离分支，取消时回收私有页即可。含线性注意力或 SSM 层的混合模型则没法靠退页表还原递归张量，只能分叉前存快照，或像 ReplaySSM 那样保留较早快照和近期输入做短窗重放。无论哪种底座，KV 回退后都必须把本地已确认执行的动作回执补回序列，防止重复点击。

**持续视频流的显存与带宽开销**。按 32 层、8 个 KV 头、每头 128 维 BF16 估算，每 token 的 K/V 占 `128 KiB`。每秒收 5 帧（每帧 256 token）加 25 音频与 15 文本/动作 token，每秒新增 `1,320` token，写入速率达到 **165 MiB/s**。

| 缓存保留策略（32 层 8 头 128 维 BF16 示例） | 驻留 token 数 | KV 显存占用 | 15 tok/s 解码逻辑读流量 |
|---|---:|---:|---:|
| **全模态完整保留 1 分钟** | 79,200 | 9.67 GiB | 145.05 GiB/s |
| **全模态完整保留 2 分钟** | 158,400 | 19.34 GiB | 290.10 GiB/s |
| **视觉留 8 秒，音频与动作留 60 秒** | 12,640 | 1.54 GiB | 23.14 GiB/s |

全留 2 分钟，单会话就能吃掉近 20 GiB 显存。就算按模态分窗压到 1.54 GiB，每秒 15 次单 token 解码仍要逻辑遍历 23.14 GiB/s 显存带宽。如果把这 1.54 GiB 卸到主机内存，按 25 GiB/s 带宽回拉一次就要约 62 ms，持续解码根本等不起，活跃工作集只能常驻显存。只要麦和屏幕开着，云端就要一直挂着热 KV 算前向，这就是全双工成本高昂的根源。

**过载丢旧帧与按截止时间切块**。传统文本 Serving 靠 FIFO 排队追吞吐；但视频流一旦处理跟不上来帧，FIFO 里积压的全是几秒前的过时画面。全双工调度器必须在入口用最新帧直接覆盖未入模的普通旧帧，只对语音打断、工具回执和焦点切换保底排队。一旦视觉单元开始写入 KV，就必须完整提交或整支回滚，不能拼出半新半旧的画面。

同时，参照 Sarathi-Serve 的 chunked prefill 思路，实时调度还要卡截止时间预算。举个例子：某次点击允许的画面老化上限是 200 ms，当前帧已经过了 95 ms，下行校验还要预留 45 ms，留给 GPU 的窗口只剩 60 ms。如果本动作还需要 28 ms 计算，同批另一条会话有 75 ms 的 Prefill 待跑，调度器最多只能穿插其中 32 ms 的计算块；预算不够就干脆作废旧意图、索取最新帧。此外，GPU kernel 一旦发射通常要跑到调度边界才让出算力，紧急停止和人工接管只能在本地执行器侧立刻生效，不能指望云端抢占。

---

## 3. 对照 SGLang-Omni（SGLive）：开源方案现在卡在哪

把开源侧进展最快的 **SGLang-Omni** 和它上面的语音操控电脑方案 **SGLive**（`examples/sglive`）放过来对照，能直接看清原生全双工省掉了什么，开源栈还缺哪些运行时原语。

SGLang-Omni 是多阶段多模态推理运行时，用 Stage–Process–GPU（SPG）拓扑把预处理、编码器、自回归引擎、Talker 和 Vocoder 拆到不同进程与 GPU 上，通过共享内存、NCCL、NIXL 和 Mooncake 传张量。它的 `/v1/realtime` 已经支持 MiniCPM-o 4.5、PersonaPlex、Haru、AmphionLive 等原生全双工语音模型，并集成了 CUDA Graph、FP16 Speech、`SILENCE_HYPOTHESIS` 投机解码和滑窗裁剪。

但落到操控浏览器和真实桌面的 **SGLive** 时，执行链路依然采用了**多阶段级联**：`Qwen3-ASR-1.7B` 负责听，`Qwen3.8-27B` 负责路由和快路径，独立的 `VISION_MODEL`（如 Claude 或任意 VLM）负责看截图吐动作，MiniCPM-o 4.5 只作为可选全双工前台挂在旁边：

| 对比维度 | OpenAI Skydive | SGLang-Omni + SGLive |
|---|---|---|
| **架构形态** | 单模型原生全双工（音视文 + 动作同序列） | 多阶段级联（ASR → 路由 LLM → 视觉执行器），MiniCPM-o 仅作可选前台 |
| **端到端反应延迟** | Fastest 最高 300 次/分钟（约 200 ms/步），OSWorld 11 min → 2 min | H200 实测：ASR p50 `315 ms` + 路由 `228 ms` + Claude 执行器 `0.7–1.2 s`；说完到首个动作 p50 **`1.33 s`**（桌面配 Claude `1.5–1.9 s`） |
| **抢占与低延迟手段** | 模型时间槽内撤回草稿 + DataChannel `cancelled` + 本地接管 | 网关层工程补偿：SGLang 优先级调度保路由、`SPECULATE=1` / `LISTEN_AHEAD=1` 边听边猜、`EXECUTOR_PREFILL=1` 点击落定时提前预填充、物理键鼠直接停任务 |
| **视觉与 KV 策略** | 流式增量 Prefill + 按模态长短窗口协同 | MiniCPM-o 仅 8192 上下文（1 fps 约 110 秒撑爆），整 unit 滑窗会丢掉任务目标；执行器退回**无状态每步传新图 + 2000 字符压缩文本史** |
| **安全与拦截位置** | 服务端两级复核（快探针 + 二层推理）+ 事务提交边界 | 运行时暂无 pre-execution hook，发送/删除/支付确认与语音停止词全部落在本地网关 |

SGLive 仓库里的 `GAPS.md` 坦诚记录了搭 Skydive 式体验时撞上的四处断层。

第一，**原生全双工会话和动作执行是割裂的**。SGLang-Omni 里的 MiniCPM-o 能实时听和说，但吐不出工具调用或任务移交事件，也不支持中途把执行器结果（如“已点完”或“等用户确认”）和更新指令注入运行中的会话。全双工前台因此不知道后台干了什么，只能脱离屏幕状态继续播报；而且它不输出用户转写文本，同一段音频还得再过一遍 Qwen3-ASR。

第二，**跨服务缺少共享会话、统一时钟和优先级传递**。ASR、路由、视觉执行器和全双工前台各自独立。用户喊停时，推理引擎并不知道另一台视觉模型上正在跑的请求属于同一会话，取消、计时和状态机只能全堆在本地 Python 网关里。

第三，**引擎缺少按模态淘汰 KV 的原语**。SGLang-Omni 为 MiniCPM-o 提供了 `basic_window`（满 8000 token 砍到 6000），但它是按 1 秒 unit 整块丢最老的历史。显存保住了，两分钟前用户交代的任务目标也一并被裁掉了。视觉执行器每步一张完整截图动辄上千 token，引擎没法只清旧画面帧、留文本指令和动作历史，只能退回无状态每步重传。

第四，**网关侧投机技巧本质上是用额外请求量换延迟**。SGLive 做了很扎实的补偿。`LISTEN_AHEAD=1` 在用户还没说完时按部分转写起草第一步动作，确实能压低首动作延迟，但模型调用量涨到约 1.6 倍，还得严防草稿提前触发提交或删除。`EXECUTOR_PREFILL=1` 趁点击落定提前预填充下一帧，不过一旦 SGLang `/v1/loads` 显示机器繁忙就必须自动关掉，否则反而拖慢并发。

但这不说明级联路线没价值。在开源社区还没训出“带时间槽与打断监督、且视觉定位打平顶尖闭源 VLM”的单体全双工模型之前，级联反而是当下最好落地、准确率最高的开源方案。在 SGLive 的 14 局 Slay the Spire 2 评测里，Claude 跑出 `14/14`，自托管 Qwen3.8-27B 只有 `4/14`。

---

## 4. 放到机器人控制里看上限：RoboDojo 实测与 30 Hz 衔接

把全双工云端模型从桌面搬到物理机械臂上，延迟和观测精度约束会立刻收紧。桌面慢半秒只是页面多转两圈，机械臂在运动中错过纠正窗口就会撞偏或漏抓。

### 4.1 决策 688 ms 如何拖成 1,272 ms

复算 RoboParty 开源仓库 `skydive-RUA`（commit `1c0b1e3`）公开的 RoboDojo 仿真记录，能把演示视频里的流畅感拆成精确时间段。环境在 Isaac Sim 中运行 ARX X5 双臂，仿真控制步频 25 Hz（每步 40 ms），图像每 4 步刷新一次（约 6.25 Hz，间隔约 160 ms），本地执行器负责逆运动学求解与插值。

直接调用 Skydive JSON 接口的 6 局测试覆盖 6 个桌面抓取布局（每局 1 次，低推理强度），共发出 136 次决策请求，返回 133 条有效响应，其中 124 条匹配到实际应用动作的首个控制步。对照源码可以看到：`service/main.go` 媒体进程通过 `latest.Load()` 推流，`rua/policy.py` 在发请求时绑定已送交媒体轨的参考帧。模型经 `computer.text` 输出类似 `{"action":"move_z","mm":-10}` 的 JSON，再由适配器转成底层动作。

逐条配对计算决策耗时 $$D$$（发出请求到收到回复，含通信）、源画面到执行总耗时 $$A$$（参考帧采集到首个控制步生效）和配对残差 $$R = A - D$$（采样等待、媒体交付、本地队列与控制步对齐）：

| 124 条配对动作统计 | P50 | P90 | P95 |
|---|---:|---:|---:|
| **决策耗时 $$D$$** | 688 ms | 938 ms | 1,077 ms |
| **源画面到执行 $$A$$** | 1,272 ms | 1,488 ms | 1,783 ms |
| **逐条配对残差 $$R = A - D$$** | 556 ms | 680 ms | 735 ms |

![RoboDojo 公开实测：124 次动作的耗时拆分与 6 局最终抬升位移](/assets/img/posts/skydive-full-duplex-inference/fig-03-robodojo-latency-and-lift.svg)

这组数据暴露出三处容易在演示视频里被忽略的瓶颈。

**超过半秒藏在模型之外**。`117 / 124` 次动作生效时，关联源画面已经老过 1 秒，六个布局的 $$A$$ 中位数全部超过 `1,150 ms`。做个反事实测算：保持每条记录的残差 $$R$$ 不变，只把云端决策耗时 $$D$$ 砍半，$$A$$ 中位数从 `1,271.59 ms` 降到 `914.30 ms`。此时 `1,000 ms` 期限内按时生效的次数从 `7 / 124` 涨到 `97 / 124`，但 `500 ms` 期限下依然是 **`0 / 124`**。哪怕云端延迟归零，光靠本地链路残差（中位数 `556 ms`），也仍有 94 次赶不上 `500 ms` 期限。

| 从源画面起算的响应期限 | 原始按时生效（/124） | $$D$$ 减半后按时生效（/124） | 极限情况 $$D \to 0$$（/124） |
|---|---:|---:|---:|
| **500 ms** | 0 | 0 | 30 |
| **800 ms** | 0 | 20 | 121 |
| **1,000 ms** | 7 | 97 | 123 |
| **1,500 ms** | 112 | 121 | 124 |

**提前预测采纳率很高，真正提前送达的极少**。`rua/policy.py` 会在上一动作执行期间把预期终点发给模型预演下一步；上步结束后由 `feedback()` 核对终点一致、状态完成且未被撤回才采纳。记录里 77 次提前请求有 71 次（92.2%）最终执行，但只有 **3 次（3.9%）** 真正赶在上一条动作回执之前到达，其余大多只是遮住了一小段排队等待。动作切得越碎，可供掩盖的运动窗口越短。

**高频视觉反馈补不了物理测量盲区**。6 局测试验收线是抬升 100 mm，只有闹钟（`101.788 mm`）和赛车（`101.043 mm`）达标。其余 4 局在没达标时模型就已经主动输出 `done`：剪刀 `99.831 mm`、铲子 `97.118 mm`、海螺 `87.912 mm`、玩具车 `87.808 mm`，其中剪刀距门槛只差 **0.169 mm**。单凭 RGB 画面分不清最后 1 mm 的高度差，继续拉高推理帧率也变不出新信息。

### 4.2 拉到 30 Hz 之后：动作分块断供与 RTC 衔接

上面还是 25 Hz 底层插值配高层离散命令。如果进一步推到 30 Hz 连续关节控制（每步 33.3 ms），通常要靠 **Action Chunking（动作分块）** 让云端一次返回未来 $$H$$ 步轨迹（VLA 分层控制与端侧部署见站内 [具身智能系统与 Infra](/posts/embodied-ai-infra-survey/)）。这时候端云往返延迟会直接撞上断供和轨迹跳变。

算一笔具体时间：假设 $$t = 0$$ 采集观测发出请求时，本地旧动作块还剩 $$B = 12$$ 步（400 ms），云端按 $$t = 0$$ 观测预测未来 $$H = 18$$ 步（600 ms）。当上行、排队、推理、下行和本地校验总耗时达到 **420 ms** 时，已经跨过 $$\lceil 420 \times 30 / 1000 \rceil = 13$$ 个控制槽。新块在时间轴上虽然还有 $$18 - 13 = 5$$ 步指向未来，旧块却已在第 13 个控制槽**断供 1 个周期**。

| 新块本地可用耗时 $$D$$ | 已过去的 33.3 ms 控制槽 | 旧块剩余余量（$$12 - \text{elapsed}$$） | 新块剩余未来步数（$$18 - \text{elapsed}$$） |
|---|---:|---:|---:|
| **180 ms** | 6 | +6 步 | 12 步 |
| **260 ms** | 8 | +4 步 | 10 步 |
| **400 ms** | 12 | 0 步（压线） | 6 步 |
| **420 ms** | 13 | −1 步（断供） | 5 步 |

断供期间，如果本地控制器被迫保持位置或减速，第 14 步时的真实位姿就已经偏离了新块的假设起点，剩下 5 步无法直接接上。

连续供给还要求管线支持多路并发。每 200 ms 发一次请求、单次往返 260 ms，平均在途请求数是 $$5 \times 0.26 = 1.3$$。下行动作包其实极小：14 维 FP32、18 步、每秒 5 块只有约 `40.32 kbit/s`，远低于压缩后三路 720p 视频约 `12 Mbit/s` 的上行码率。但只要管线按单请求串行，还是会周期性饥饿；放开并发后，本地又必须按观测序号和目标版本号丢弃迟到的旧块。

![30 Hz 动作分块在 420 ms 往返下的断供与 RTC 前缀衔接](/assets/img/posts/skydive-full-duplex-inference/fig-04-action-chunking-rtc.svg)

就算没有断供，前后两块独立采样的轨迹在多峰场景下也会方向打架。比如旧块往左绕杯子，新块重采样选了右侧，直接截断拼接就会猛地一抖。Physical Intelligence 的 **Real-Time Chunking（RTC）** 在生成新块时，把推理期间确定会执行的旧动作前缀作为重叠条件约束（LeRobot 中对应区分推理期引导与训练期硬前缀条件），让新轨迹延续已经走出的方向。一旦中途改口，本地则立即作废旧前缀约束，先由底层控制器安全制动，再重新规划。

---

## 5. 对未来的影响与绕不开的成本

**桌面操作（CUA）与机器人控制（RUA）正在云端推理层合流**。当一个通用多模态模型能按 200 ms 级节拍持续吞进视频与语音，并流式吐出结构化动作或子目标，电脑操控和机器人高层控制就开始共用同一套云端抽象。社区里已经冒出 OpenRUA（把传感器和动作接口放进代码工作区）、StreamRUA（逐行吐动作并在提交前用新帧重定位） 与 FlashRUA（主模型选动作、独立快观察器决定何时停），都在往“全双工云端大脑管语义与纠偏 + 本地控制器管逆解与高频保护”的分工收敛。

**LLM Infra 的下一个重心是实时有状态 Serving**。过去三年，vLLM、SGLang、Mooncake 和 DeepInfer 围绕无状态或短回合文本批处理，把 PagedAttention、Prefix Cache、Chunked Prefill 和 PD 分离做得很成熟。全双工把推理服务变成了一个长连接、持续写、强时效的状态机。SGLang-Omni 已经搭出了多阶段编排、张量接力和原生语音实时会话的骨架；下一步真正拉开差距的，是把会话内动作输出与结果注入、按模态 KV 淘汰、可回滚的分页与混合状态、跨阶段会话级抢占以及执行前安全钩子直接做进运行时。

**商业化前还有三道现实约束绕不开**。持续视频流带来百 MiB/s 的 KV 写入和数十 GiB/s 解码读流量，靠用户全天候挂机烧云端显存很难做低客单价，端侧必须先做轻量变化检测和事件唤醒，画面或语音真的变了再进高密度推理。放到物理场景，单目 RGB 解决不了毫米级位移和接触力感知，仍要靠深度、力觉传感器和局部验证器补齐。至于 50–1000 Hz 的硬实时平衡、碰撞退让和急停，网络 RTT 抖动和 GPU 非抢占边界决定了它们依然只能留在端侧控制器里。

---

## 参考资料

- OpenAI, [Introducing Skydive](https://openai.com/index/meet-skydive/), 2026-12.
- TechCrunch, [OpenAI's Skydive offers high-speed voice-controlled computer use](https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/), 2026-12-14；及 [OpenAI Skydive Live Demo (05:38)](https://www.youtube.com/watch?v=suIHOhNhgao&t=338s).
- OpenAI, [GPT-6.1 Terra System Card §10.4.2: Introducing Skydive](https://deploymentsafety.openai.com/gpt-6-1-terra/introducing-skydive), 2026-12.
- OttoOps, [opendyv protocol specification](https://github.com/OttoOps/opendyv/blob/main/docs/protocol.md), GitHub.
- colonelpanic8, [freefall protocol notes](https://github.com/colonelpanic8/freefall/blob/main/docs/protocol.md), GitHub.
- walidboulanouar, [freefall `_replan_watch()`](https://github.com/walidboulanouar/freefall/blob/4ddb9ab5ba59b7576f63ae4d8a7423344bd25bee/src/freefall/brain/loop.py#L1972-L2005), GitHub.
- OpenBMB, [MiniCPM-o Duplex Demo (`modeling_minicpmo_unified.py` & `utils.py`)](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/docs-app/content/docs/en/architecture/duplex.md), GitHub (`47709a9`).
- Aero Realtime, [arXiv:2608.08469](https://arxiv.org/abs/2608.08469), 2026.
- StreamingVLM, [arXiv:2510.09608](https://arxiv.org/abs/2510.09608), 2025.
- Woosuk Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), SOSP 2023.
- ReplaySSM, [arXiv:2610.13778](https://arxiv.org/abs/2610.13778), 2026.
- Amey Agrawal et al., [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310), OSDI 2024.
- Physical Intelligence, [Real-Time Chunking (RTC)](https://www.pi.website/download/real_time_chunking.pdf)；Hugging Face, [LeRobot RTC Docs](https://huggingface.co/docs/lerobot/rtc).
- SGLang-Omni Team, [sglang-omni Repository & Full-Duplex Guide](https://github.com/sgl-project/sglang-omni/blob/main/docs/developer_reference/full_duplex_guide.md), GitHub.
- SGLang-Omni Team, [SGLive Cookbook](https://github.com/sgl-project/sglang-omni/blob/main/docs/cookbook/sglive.md) · [`examples/sglive` README](https://github.com/sgl-project/sglang-omni/blob/main/examples/sglive/README.md) · [`GAPS.md`](https://github.com/sgl-project/sglang-omni/blob/main/examples/sglive/docs/GAPS.md), GitHub.
- RoboParty, [skydive-RUA & RoboDojo Dataset (`1c0b1e3`)](https://github.com/Roboparty/skydive-RUA/tree/1c0b1e301d32d5036af4dcb36669101a2d746564/docs/robodojo)（分位数基于 `timings.csv` 与 `episodes.csv` 中 Direct JSON 模式 6 局 124 条配对记录线性插值复算）。
- OpenRUA, [arXiv:2610.02459](https://arxiv.org/abs/2610.02459), 2026.
- synsis, [StreamRUA](https://github.com/synsis/StreamRUA), GitHub.
- FlashRUA, [arXiv:2612.13580](https://arxiv.org/abs/2612.13580), 2026.
