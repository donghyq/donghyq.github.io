---
layout: post
title: "具身智能系统与 Infra：分层控制、VLA 范式到端云协同"
date: 2026-11-08 19:20:00 +0800
categories: [Embodied AI, Infra]
tags: [embodied-ai, vla, rl-infra, sim2real, mujoco, lerobot, edge-inference, cloud-edge]
description: "梳理具身智能的技术栈与工程架构：多频率控制约束、VLM/VLA/Tool 策略路线与退化原因、L1–L3 分层设计、GPU 仿真与 Sim2Real、具身训练与 VLA-RL Infra、端云协同降本，以及桌面机器人案例拆解。"
math: true
toc: true
---

## 太长不看（TL;DR）

具身智能在论文和演示上推进很快，但卡住规模化落地的瓶颈一直集中在数据、实时控制和成本三件事上。把整个工程栈从下往上拆开，核心结论可以归结为五点：

1. **物理硬件把系统切成了多个频率域，不能用单个大模型端到端接管。** 高层语义推理跑在 0.5–2 Hz，底层伺服和防摔保护跑在 500–1000 Hz；目前最稳妥的架构是按频率做 L1–L3 分层，安全反射必须留在底层硬件或确定性规则里。
2. **端到端 VLA 在压低延迟后容易退化，快慢双系统与分层技能更务实。** 截断 VLM 层或关闭自回归文本头后，模型会丧失多步推理能力并在窄分布下发生动作坍缩；面向具体产品，用轻量策略或仿真 RL 分治 L2 技能、高层大模型只负责调度，可靠性高得多。
3. **运控 RL 靠 GPU 并行仿真，大规模 VLA-RL 的核心瓶颈是三方抢 GPU。** MuJoCo MJX / Isaac Lab 把单机步态采样压缩到分钟级；但切到视觉 VLA-RL 后，物理渲染、VLA 推理和 FSDP 训练同时竞争显存与算力，需要微流水线混部或全异步分离调度。
4. **机器人端侧不用 SGLang / vLLM，它们的真正位置在 L3 云端集群。** 端侧是 Batch=1 硬实时循环且多为 Flow Matching / Diffusion 动作头，吃不到连续合批收益，落地靠 TensorRT 或 ONNX Runtime；SGLang / vLLM 适合在云端承接万台设备的并发前缀复用。
5. **消费级硬件买断与云端按 Token 计费天然冲突，必须在系统层做四层降本。** 单机持续抽帧上传会让月账单轻松超过硬件毛利；靠端侧事件抽帧、分级路由、Prompt Caching 和热路径蒸馏，可以把单机月度云端消耗压到几元量级。

### 具身技术栈组件总览

| 系统层次 | 核心工程问题 | 主流技术方案 | 代表项目与论文 |
| --- | --- | --- | --- |
| **控制与本体基础** | 频率域分层（Hz/ms 预算）、硬实时抖动隔离、关节/笛卡尔空间转换、硬件级安全抢占 | L1–L3 解耦、FK/IK、IMU/ToF/电流柔顺控制、Action Chunking 异步拼接、`command_epoch` 抢占 | Helix [3]、ROS 2、Zenoh、Dora-rs、Pinocchio |
| **策略与模型路线** | VLM 视觉 Token 延迟、VLA 截断层退化与分布坍缩、窄任务数据效率 | VLM 低频规划、Flow Matching / Diffusion Action Expert、Co-training、ACT / Diffusion Policy | $\pi_{0.5}$ [1]、GraspVLA [2]、SmolVLA [8]、ACT [9]、Diffusion Policy [10] |
| **仿真与 Sim2Real** | 真机采样吞吐低、仿真与真机动力学/延迟偏差 | GPU 并行物理仿真、SysID 系统辨识、域随机化、真机日志回传校准 | MuJoCo Playground [4]、Isaac Lab [5]、Open Duck Mini [11] |
| **训练与 RL Infra** | 多视角视频 I/O 瓶颈、VLA-RL 三方抢 GPU、长尾 Episode、真机探索安全 | Parquet + MP4/AV1 + NVDEC、FSDP/Megatron、Colocated 微流水线 / 异步分离、HIL Off-policy SAC | LeRobot [6]、openpi [17]、RSL-RL [16]、RLinf [13]、SimpleVLA-RL [14]、HIL-SERL [15] |
| **端侧与端云协同** | Batch=1 单步尾延迟、弱网/断网容错、硬件买断与 API 持续账单矛盾 | ONNX Runtime / TensorRT / RKNN、Rust/C++ 进程隔离、事件驱动抽帧、分级路由、Prompt Caching（SGLang/vLLM）、热路径蒸馏 | ONNX Runtime、TensorRT [18]、SGLang / vLLM、GPT-6 Astra [7] |

---

## 1. 从云端 LLM 到具身系统的硬约束

假设一台桌面机器人需要完成一个简单任务：“看到桌上的小球，绕开桌沿，走过去把球推向用户。”

如果把它当成一个云端 Agent 请求来看，好像只是多了一步图像输入和工具输出。但落到物理硬件上，系统立刻多出四条在纯软件 Agent 里不存在的硬约束：

1. **毫秒级实时控制，容不下延迟抖动**：云端 LLM 推理关心 TTFT 和 P95/P99 吞吐，偶发一次 300 ms 的 GC 或网络重试，用户最多觉得打字卡顿一下。在双足或机械臂控制里，底层电机伺服周期是 1–2 ms（500–1000 Hz），局部平衡与运动策略周期是 5–33 ms（30–200 Hz）。一旦步态控制环路丢帧超过 50 ms，姿态积分发散，机器人直接摔倒。
2. **连续空间控制与本体传感**：软件 Agent 面对的是离散 API 和确定返回值；具身系统需要在两个空间之间持续转换：
   - **关节空间（Joint Space）**：各电机/舵机的目标角度、角速度与力矩向量 $q \in \mathbb{R}^n$，直接对应底层执行器指令；
   - **笛卡尔空间（Cartesian Space）**：末端执行器或机身的位姿 $(x, y, z, \text{roll}, \text{pitch}, \text{yaw})$，更贴近视觉感知与人类语义指令，需要通过正/逆运动学（FK / IK）映射到关节空间。

   同时，系统除摄像头外还高度依赖高频本体传感器：**IMU**（惯性测量单元，提供三轴加速度与角速度，用于机身姿态估计）、**ToF 测距传感器**（毫秒级检测桌面边缘悬崖或近距障碍）、**电机电流与编码器反馈**（估算外力接触与堵转）。结合电流反馈实现的**柔顺控制（Impedance / Compliance Control）**，允许关节在受外力碰撞时主动让步，降低硬件损坏与伤人风险。
3. **物理动作不可逆，安全必须下沉到底层**：纯软件 Agent 写错数据库还能回滚，具身指令发出后物理后果无法撤回（跌落桌沿、舵机堵转烧毁、机械臂撞击）。安全约束必须下沉到底层高频反射环路，靠硬件限流和确定性规则拦截，不能指望靠高层 Prompt 叮嘱模型“注意防摔”。
4. **真机数据采集慢且绑定构型**：互联网文本和代码是现成的存量语料，GPU 集群可以按需吞吐；真机遥操作数据受限于 1:1 的物理时间、硬件磨损和人力成本，并且强绑定具体本体构型（自由度、连杆长度、相机安装位姿、电机减速比），很难直接跨本体复用。

这四条约束决定了具身系统不能套用“一个大模型端到端接管全部输入输出”的单体架构，必须先把策略路线和控制分层拆清楚。

---

## 2. 具身策略与模型路线：VLM、VLA 与轻量策略

近两年具身模型路线分化明显，但落到输入输出、推理开销与训练数据三个维度，核心围绕 **VLM 语义规划**、**VLA 视觉-语言-动作模型**与**轻量局部模仿学习策略**三类组件展开。

### 2.1 主流技术路线横向对比

在展开具体模型结构之前，先按输入输出、运行频率、数据依赖与泛化边界把四条主流路线放到一张表里对照：

| 路线 | 典型代表 | 运行频率 | 输入 / 输出 | 数据依赖 | 泛化边界 | 工程落地现状 |
| --- | --- | --- | --- | --- | --- | --- |
| **VLM（低频规划）** | Qwen-VL、GPT-6 Astra | 0.5–2 Hz | 图像 + 文本 → 文本 / 坐标 / 函数调用 | 互联网图文与多模态指令数据 | 开放语义与长程规划强，无底层物理直觉 | 成熟，依赖底层技能封装 |
| **端到端 VLA** | OpenVLA、$\pi_{0.5}$、GraspVLA、SmolVLA | 5–50 Hz（含 Chunking） | 多视角图像 + 文本 + 本体状态 → 动作序列 | 真机遥操作轨迹 + 跨模态/仿真合成数据 | 依赖后训练覆盖度，窄分布易退化为动作查表 | 科研与特定场景快速演进，通用泛化仍受限于数据 |
| **快慢双系统 VLA** | Figure Helix | System 2: 7–9 Hz<br>System 1: 200 Hz | S2 出语义潜向量；S1 融合潜向量与高频状态出关节控制 | S2 靠预训练 VLM + 联合微调；S1 靠高频真机/仿真轨迹 | 兼顾语义理解与高频全身柔顺控制 | 架构收敛方向，对端侧异构算力与同步链路要求高 |
| **LLM/VLM + Tool（分层技能）** | 桌面机器人、工业/商业落地原型 | 大脑 0.5–2 Hz<br>技能 30–200 Hz | 大脑调度 Skill ID 与参数；底层由规则 / RL / 轻量策略执行 | 按技能分治（规则免数据、RL 用仿真、局部交互用少量演示） | 技能边界内高可靠，跨技能泛化靠大模型编排 | **当前中小团队最易稳定落地** |

### 2.2 VLM 的视觉链路与频率天花板

以 Qwen-VL、PaliGemma 为代表的多模态大模型，内部链路依次经过视觉编码器（ViT / SigLIP）、Projector 投影与大参数语言主干。下图将 VLM 低频视觉推理链路与后文三类 VLA 动作输出结构放在一起对照：

![VLM 视觉推理链路与三类主流 VLA 动作输出结构对比](/assets/img/posts/embodied-ai-infra-survey/fig-01-vlm-vla-paradigms.svg)

算一下这条链路的推理开销：

- **视觉 Token 膨胀**：单张高分辨率图片经 ViT 切块后通常产出 256 到 1000+ 个视觉 Token。若机器人同时接入头部相机、腕部相机，再叠加上几帧历史画面，单步请求的输入序列就会膨胀到数千 Token；
- **主干计算与自回归延迟**：7B 以上参数规模的 VLM，在边缘计算盒甚至云端 GPU 上完成一次多视角 Prefill，再自回归解码出几十个规划或工具调用 Token，端到端耗时通常落在 300 ms 到 2 s。

这个耗时量级决定了 VLM 天然运行在 **0.5–2 Hz**。它的优势在开放世界语义理解（识别未见过的物体、理解含糊口语指令、判断任务是否成功、做多步子任务拆解），局限在于缺乏高频连续控制能力，也无法感知毫秒级的接触力变化。

### 2.3 VLA 的三种动作头实现，以及工程化后的能力退化

为了把 VLM 的语义泛化能力直接接到动作控制上，VLA（Vision-Language-Action）在 VLM 骨架之上增加了动作输出通路。目前工程上主要有三种结构实现：

#### 1）离散动作 Token（Autoregressive Action Tokenization）

早期代表是 RT-2、OpenVLA，以及后续通过离散余弦变换（DCT）压缩动作序列的 FAST tokenizer。做法是将每个自由度的连续控制增量离散化（例如划分为 256 个桶），映射到 LLM 词表的保留 Token 上，直接复用标准的自回归解码预测动作。

- **工程优势**：完全复用现有 LLM 训练与推理栈，架构改动小；
- **工程短板**：自回归生成是串行的。一个 7 自由度机械臂输出单步动作就需要连续解码 7 个以上 Token，若要输出多步动作块或驱动双臂（14+ 自由度），Decode 延迟迅速拉高，控制频率通常被压在 5–15 Hz；同时离散分桶会损失连续精细操作的平滑度。

#### 2）连续动作头 + 特征直连（Flow Matching / Diffusion Action Expert）

代表方案包括 Physical Intelligence 的 $\pi_0 / \pi_{0.5}$ [1] 以及 Hugging Face 的 SmolVLA [8]。这套结构保留 VLM 编码多视角图像与自然语言指令，但在模型末端或中间层抽出 Hidden State / KV Cache，直接送入一个参数量小得多（几千万到数亿参数）的独立 **Action Expert**。Action Expert 基于 Flow Matching 或 Diffusion，经过 5–10 步去噪，一次性并行输出未来 $H$ 步连续动作（即 **Action Chunking**，常见 $H = 30 \sim 50$）。

- **工程优势与开销分布**：绕开逐维自回归瓶颈，一次前向可供给 0.5–1 秒的连续控制动作，且连续空间建模更适合精细操作与多峰动作分布（例如从左边绕和从右边绕都可以时，不会像 MSE 回归那样取平均直接撞上去）。在推理计算分布上，VLM 只需执行一次视觉编码与 Prefill 产出 KV Cache，后续 Action Expert 复用这份 KV Cache 完成 5–10 步轻量去噪；因此端到端延迟的大头仍然落在 VLM 的视觉编码与 Prefill 上，而不是去噪头本身。

#### 3）快慢异步双系统解耦（System 2 + System 1）

以 Figure 的 **Helix** 为代表 [3]。为了避免让数 B 参数的 VLM 直接承担高频控制，Helix 显式拆成两个异步运行的神经网络：

- **System 2（7B VLM）**：以 7–9 Hz 低频运行，读取场景图像与自然语言指令，不直接输出关节角，而是输出一个连续的**语义潜向量（Latent Vector）**；
- **System 1（约 80M 参数的视觉-运动 Transformer）**：以 **200 Hz** 高频运行，持续接收最新一帧图像、本体关节状态，以及 System 2 异步刷新过来的语义潜向量，直接输出全身 35 自由度的连续控制目标。

两个系统通过潜向量解耦，训练时端到端反向传播联合优化，推理时各自按独立频率运行，高频端不必死等低频 VLM 完成前向。

#### 工程化 VLA 的两个现实退化问题

把主流 VLA 放到真实工程场景里看，大多数方案依赖基于 Qwen-VL、PaliGemma 等基座的后训练，且为了把推理延迟压进控制周期，往往会做两项激进裁剪：**截断 VLM 后半段多层 Transformer**，或者**直接关闭自回归文本生成头，只将前向产生的 KV Cache 喂给动作头**。

这种做法会带来两个直接后果：

1. **逻辑推理与指令细粒度辨析能力退化**：失去完整的语言模型深层推理和自回归思维链后，模型无法做多步条件判断（例如“先看杯子里有没有水，有水就放桌上，没水就拿去水槽”）。它在行为上退化为一个**用自然语言检索 Vision-Action 映射分布的索引库**。
2. **分布坍缩（Distribution Collapse）**：真机后训练数据的采集成本极高，覆盖的任务与场景往往较窄。一旦后训练集中某类动作轨迹占比过高、语言多样性不足，模型就会忽略视觉细节或文本指令的细微变化，机械复现训练集里的高频动作模式：指令让它拿左边的红杯子，它依然伸手去抓平时最常抓的蓝碗。

### 2.4 代表方案、轻量策略与近期演进

针对 VLA 的数据短板和端侧算力限制，近期几类代表方案分别在不同环节做了取舍：

- **$\pi_{0.5}$：海量跨模态 Co-training + 高低层分层**：面对开放家庭环境的泛化难题，$\pi_{0.5}$ 在后训练阶段把跨本体真机轨迹、多模态视觉问答（VQA）、边界框定位以及高层子任务文本拆解混在一起联合训练（Co-training）[1]。保留文本与视觉理解任务可以有效对抗语言能力遗忘；推理时先由高层推断当前应执行的子任务（如“先把桌上的盘子放进水槽”），再由 Flow Matching 动作头生成对应 Action Chunk，从而在未见过的真实家庭环境中跑通长程双臂家务。
- **GraspVLA：用仿真域随机化合成数据换取 Zero-shot 泛化**：针对真机抓取数据覆盖物体种类不足的问题，GraspVLA 构建了大规模仿真数据合成管线，通过密集的域随机化（物体几何形状、纹理材质、光照、背景杂物与相机位姿）生成海量带精确动作标注的合成轨迹，再与少量真机数据联合训练，在开放物体抓取上跑出较强的 Zero-shot 泛化能力 [2]。
- **局部精细交互的轻量方案：ACT 与 Diffusion Policy**：并不是所有具身动作都需要上数 B 参数的 VLA。对于边界清晰、不需要开放语言推理的局部交互技能（例如桌面机器人叼球、推物、固定物品插拔），轻量模仿学习依然性价比极高：
  - **ACT（Action Chunking with Transformers）**[9]：基于条件变分自编码器（CVAE）+ Transformer，参数量在千万级，核心贡献是用 Action Chunking 缓解离线模仿学习的误差累积，配合时间集成（Temporal Ensembling）平滑轨迹，几十到上百条遥操作示范就能稳定收敛；
  - **Diffusion Policy**[10]：将视觉与本体观测作为条件，通过去噪扩散过程直接生成多步动作序列，擅长表达多模态动作分布（避免动作平均化），推理步数经 DDIM / Consistency 压缩后可在边缘 GPU 上跑出 30–50 Hz。

从整体演进节奏看，当前具身策略层有四个明确动向：

1. **快慢双系统成为主流折中**：低频强语义模型与高频轻量动作策略异步协作，避免单模型同时承担两种冲突的算力与延迟目标；
2. **高层引入 Test-Time Compute**：在 0.5–2 Hz 的规划层容忍额外数百毫秒到秒级的思考预算，换取复杂长程任务规划和异常恢复的成功率；
3. **从纯 SFT 转向“仿真合成数据 + RL”**：纯行为克隆（SFT）天然存在状态分布偏移（Covariate Shift）与误差累积，一旦偏离示范轨迹就难以自救；在仿真或世界模型里做在线 RL，或者用合成数据扩充恢复轨迹，正在成为提升鲁棒性的核心手段；
4. **端侧小 VLA 下沉**：以 **SmolVLA**（约 450M 参数）为代表 [8]，通过精简视觉 Token 数量、只读取 VLM 前半段层特征、引入异步推理流水线，把 VLA 的推理门槛压到消费级单卡甚至高配边缘设备上。

---

## 3. 分层系统架构：L1–L3 按频率域解耦

把上述模型能力放回真实机器人里，尤其像桌面宠物机器人这类对体积、功耗、BOM 和安全高度敏感的产品，目前工程上最稳妥的组织方式是**按频率域做三层解耦（L3 → L2 → L1）**。

![具身系统 L1–L3 三层频率域解耦架构与异步执行链路](/assets/img/posts/embodied-ai-infra-survey/fig-02-l1-l3-control-arch.svg)

### 3.1 三层职责划分与算法选型

在 L2 原子技能层，最容易踩的坑是试图用同一种方案解决所有动作问题。合理的工程做法是按任务的物理复杂度和容错需求做分治：

| 层级 | 运行频率 | 单周期预算 | 典型任务 | 推荐实现方案 | 核心约束 |
| --- | --- | --- | --- | --- | --- |
| **L3 大脑层** | 0.5–2 Hz | 500–2000 ms | 对话理解、情绪状态机、多步意图编排、视觉场景问答 | 云端通用多模态大模型 + 端侧轻量路由 | 成本敏感、允许异步等待、不直接输出关节角 |
| **L2 确定性技能** | 30–100 Hz | 10–33 ms | 视线追踪、头颈表情动作、声源转向、固定姿态切换 | 传统控制（PID / 样条插值 / 几何 IK） | 零幻觉、极低算力、行为完全可预期 |
| **L2 动力学技能** | 50–200 Hz | 5–20 ms | 双足平衡行走、原地转向、抗外力推搡、跌倒起身 | 仿真 PPO 强化学习 + 域随机化导出 ONNX | 非线性动力学难手调规则，但物理仿真极易规模化探索 |
| **L2 接触交互技能** | 30–50 Hz | 20–33 ms | 推球、叼取轻小物品、桌面特定物件拨弄 | ACT / Diffusion Policy（轻量模仿学习） | 接触奖励函数难设计，几十条遥操作示范即可收敛 |
| **L1 伺服与安全层** | 500–1000 Hz | 1–2 ms | 舵机位置/电流闭环、柔顺阻尼、悬崖防跌落、堵转断电 | MCU / 实时线程（C / Rust）+ 硬件中断 | **硬实时最高优先级**，触发安全条件时直接抢占 L2/L3 |

这里有一条很关键的工程红线：**悬崖防跌落、防过流堵转这类安全反射必须留在 L1 或确定性 L2，绝不交给 L3 或神经网络策略兜底**。当机器人底部 ToF 传感器检测到桌面边缘距离突变时，L1 在 2 ms 内直接截断前进指令并触发后退/刹车，同时向上层上报 `CLIFF_ABORT` 事件，由 L3 决定后续是“害怕退缩的表情”还是换方向绕行。

### 3.2 异步执行边界与 Action Chunking 拼接

把神经网络塞进 50 Hz 控制循环时，最常遇到的是**推理延迟大于控制周期**的问题。例如一个轻量策略网络在边缘设备上的前向耗时是 35 ms，但控制循环要求每 20 ms 给电机发一帧目标。如果同步阻塞等待模型输出，控制环就会退化成不足 28 Hz 且伴随剧烈抖动。

标准工程解法是把**推理线程与执行线程拆开**，配合 Action Chunking 运行异步流水线：

1. **双缓冲动作队列**：推理线程在后台以当前最新观测 $o_t$ 预测未来 $H$ 步动作块 $[a_t, a_{t+1}, \dots, a_{t+H-1}]$；前台控制线程严格按 50 Hz 定时器节拍从队列里取当前时间戳对应的 $a_k$ 下发给 L1。
2. **时间戳对齐与平滑拼接**：由于推理耗时 $\Delta t_{\text{infer}}$，当新动作块算完回来时，机器人已经往前走了 $d = \lceil \Delta t_{\text{infer}} / \Delta t_{\text{ctrl}} \rceil$ 步。系统必须丢弃新 Chunk 前面已经过期的 $d$ 步动作，并将剩余重叠区间与旧队列里未执行完的动作做**指数加权平均（Temporal Ensembling）**，避免新旧策略切换瞬间关节目标阶跃跳变。
3. **显式抢占与打断机制**：L3 下发新技能或用户中途打断时，给控制消息附带单调递增的 `command_epoch`。L2 一旦收到更高 `epoch` 的指令，立即清空未消费完的旧动作队列，并做短暂的速度平滑过渡（Ramp），避免旧推理线程晚到的结果覆盖新指令。这和分布式任务调度里用 `generation` 防止旧 Worker 晚到写回是同一类问题。

---

## 4. 仿真与 Sim2Real

具身运控策略很难靠真机从零试错。通过 GPU 并行物理仿真和系统辨识，把大量试错转移到仿真里完成，再将收敛策略迁移到真机，是目前步态控制和部分抓取任务最成熟的路径。

### 4.1 GPU 并行物理仿真与采样加速

在双足行走或全身运控这类强化学习任务中，策略通常需要数千万到数亿步物理交互才能收敛。对比一下真机和 GPU 仿真的采样时间：

- 若用 1 台真机按 50 Hz 采集交互步，每小时最多产生 $50 \times 3600 = 1.8 \times 10^5$ 步，采够 $10^8$ 步需要连续跑 555 小时（超过 23 天不间断，且远超消费级舵机寿命）；
- 换到基于 JAX/Warp 的 GPU 并行物理仿真器（如 **MuJoCo Playground / MJX** [4]、**NVIDIA Isaac Lab** [5]），物理动力学计算、碰撞检测和奖励评估全部在 GPU 显存内批量并行执行，跳过 CPU–GPU 之间的频繁 PCIe 拷贝。单张消费级 GPU（如 RTX 4090）就能同时运行 2,048 到 4,096 个轻量机器人环境，等效采样吞吐轻松达到数十万步/秒，把原本要跑几周的步态训练压缩到几分钟到半小时。

这种吞吐量级使得研发团队可以在没有物理样机的前提下，先在本地 GPU 上高频迭代奖励函数、观测空间设计和网络结构，再把收敛后的策略下发到真机验证。

### 4.2 Sim2Real 全链路拆解与常见误差坑

仿真里跑得再稳，策略直接搬到真机上大概率站不起来。Sim2Real（仿真到真机迁移）的核心工作，是补齐理想物理模型与真实机电系统之间的参数和延迟偏差，标准工程链路包含四个环节：

![Sim2Real 工程链路：系统辨识、GPU 并行域随机化与真机误差校准](/assets/img/posts/embodied-ai-infra-survey/fig-03-sim2real-pipeline.svg)

从实际调试经验看，Sim2Real 掉点最常见的坑往往不在 PPO 算法超参，而在三个工程细节：

1. **观测口径与坐标系未严格对齐**：仿真器里的 IMU 欧拉角/四元数约定、角速度坐标系（世界系 vs 机身局部系）、以及关节零位方向只要有一项和真机固件相反或差一个低通滤波相位，策略上真机就会瞬间震荡。
2. **执行器动态与延迟建模失真**：理想仿真默认指令在当前步瞬间生效且力矩无限；真机低成本舵机存在明显的控制通信延迟（串口/总线读写往返轻松占掉 10–20 ms）、齿轮间隙（Backlash）以及电压跌落时的扭矩衰减。必须在仿真里显式加入延迟缓冲区（Action Delay Buffer）和电机力矩饱和限制。
3. **控制频率漂移**：仿真训练时步长是严格恒定的 $\Delta t = 0.02\,\text{s}$（50 Hz）；真机如果跑在非实时 Linux 上且被其他进程抢占，实际步长在 16 ms 到 35 ms 之间波动，依赖上一帧动作差分或速度估计的策略就会迅速失稳。

---

## 5. 具身训练与 RL Infra

具身模型的训练负载跨度极大：一边是几十万参数、单张 4090 几分钟就能跑完的纯状态步态 PPO；另一边是数 B 参数、需要同时调度物理渲染引擎、多模态推理引擎和分布式 FSDP 训练的大规模 VLA-RL。不同阶段卡住的硬件瓶颈完全不同。

### 5.1 具身训练负载的系统特征

| 训练类型 | 典型模型 / 框架 | 核心计算与 I/O 瓶颈 | 常见并行与调度架构 |
| --- | --- | --- | --- |
| **状态运控 RL（State PPO）** | 双足步态 MLP；MuJoCo MJX / Isaac Lab + RSL-RL | 单卡物理步进吞吐；模型极小，通信开销几乎为零 | **单卡零拷贝执行**：物理仿真、Rollout 与 PPO 更新全在同一张 GPU 显存内原地完成 |
| **模仿学习 / VLA SFT** | ACT、Diffusion Policy、$\pi_{0.5}$、SmolVLA；LeRobot + FSDP | **多视角视频解码与存储 I/O**、跨本体数据混合配比 | 列式元数据 + 视频分片存储、GPU 硬件视频解码（NVDEC / DALI）+ FSDP / Megatron 分布式训练 |
| **大规模仿真 VLA-RL** | OpenVLA / $\pi_0$ / GR00T 后训练；RLinf、SimpleVLA-RL | **仿真渲染、VLA 推理与训练三方抢 GPU**、高频视觉张量传输、长尾 Episode | 共卡细粒度微流水线（Colocated + Micro-batch Overlap）或训推分离全异步（Ray / RDMA） |
| **真机在线 RL** | 精密插拔、柔性操作；HIL-SERL | 物理采样速度（1:1 实时）与探索安全边界 | 真机 Actor + 人工遥操作安全接管 + 异步 Off-policy（SAC）Learner 双线程 |

### 5.2 SFT 与模仿学习侧：视频 I/O 瓶颈与 LeRobot 数据管线

在大规模 VLA 预训练和模仿学习 SFT 中，GPU 经常空等数据。原因在于具身样本的主体是多视角高帧率视频：早期方案用 HDF5 或未压缩图像数组存储轨迹，几百条示范就占掉上百 GB 磁盘，顺序读和 CPU 解码很快打满节点带宽与 CPU 核。

工程上的标准优化包含三层：

1. **存储格式瘦身（以 LeRobot 为代表）**[6]：把异构硬件的遥操作采集接口抽象为统一 `Robot` 驱动，采集端自动完成高频关节编码器与多路相机的时间戳对齐；落盘时将标量状态（关节角、动作、时间戳、任务索引）存为列式 **Parquet**，多视角图像压为 **MP4 / AV1 视频分片**，存储体积和跨网络拉取耗时下降一个数量级，可直接对接 Hugging Face Hub 分发，并在同一数据集接口下切换训练 ACT、Diffusion Policy、$\pi_0$ 和 SmolVLA。
2. **视频解码下沉与预取**：大规模训练时，把随机帧解码从 CPU 搬到 GPU 硬件解码单元（NVDEC / NVIDIA DALI），配合异步预取队列隐藏磁盘与解码延迟。
3. **跨本体动态配比（Data Mixing）与分布式训练**：不同机器人的自由度、控制频率和相机数量不一致，数据管线需要在 Batch 组装时做动作空间填充（Padding / Action Mask）和采样权重调节，避免高频采集的单一构型淹没其他任务；模型侧则复用 PyTorch FSDP 或 Megatron 切分多 B 参数 VLM 主干与优化器状态。

### 5.3 大规模 VLA-RL 与文本 LLM RL 的结构差异

当后训练从纯行为克隆（SFT）转向在线强化学习（VLA-RL）时，系统形态和 LLM Agentic RL（如 veRL、MiniMax Forge）在骨架上很相似：都要调度环境交互、策略推理、轨迹缓冲和分布式梯度更新。但直接把早期面向文本的 LLM RL 框架拿来训 VLA，会立刻撞上三个结构差异：

1. **三方抢 GPU（Env × Rollout × Learner）**：文本 Agent RL 的环境沙箱跑在 CPU 容器里，GPU 只在推理引擎和训练器之间切换；视觉 VLA-RL 的环境是 GPU 加速物理仿真和光栅/光线追踪渲染（Isaac Lab、ManiSkill、RoboTwin），**仿真渲染、VLA 推理和 FSDP 训练三者同时竞争 GPU 算力与显存**。
2. **高频多步视觉交互**：文本 Agent 一轮工具调用才交互一次；VLA-RL 单个 Episode 要跑几十到几百个控制步（即便引入 Action Chunking 仍有十几到数十轮），每一步都要把多视角 RGB 图像张量送进 VLA 推理再把动作传回仿真器。若按同步串行方式“全部环境步进完 → 统一推理 → 全部 Episode 跑完再训练”，GPU 长期处于相互等待的低利用率状态。
3. **长尾 Episode 与连续动作头的训练开销**：并行环境里各条轨迹的成功或超时截断步数差异很大，同步等待最慢环境会直接拉长整轮步长；同时，针对 Flow Matching 或 Diffusion 动作头做 PPO/GRPO 时，多步去噪链的策略概率密度估计和反向传播显存开销也比离散自回归 Token 更重。

![大规模 VLA-RL 训练基础设施：三方 GPU 争抢与两类调度架构](/assets/img/posts/embodied-ai-infra-survey/fig-04-vla-rl-infra.svg)

目前开源社区围绕这套调度矛盾，已经演化出两条代表性的工程路径：

- **统一调度与细粒度微流水线（以 RLinf 为代表）**[13]：把仿真器（Env Worker）、VLA 推理（Rollout Worker）和分布式训练（Learner Worker）抽象成可独立编排的 Worker，通过 **M2Flow** 将高层 RL 工作流编译为底层时空微流水线。在中小规模集群上采用**共卡混部（Colocated）**：把并行仿真环境切成多个 Micro-Batch，在 GPU 上交错重叠“Batch 1 推理”与“Batch 2 渲染”，隐藏单步交互气泡，Rollout 结束后再卸载推理/渲染状态切入 FSDP/Megatron 训练；在更大规模集群上则支持**训推分离全异步（Disaggregated）**，由独立仿真与推理池持续向分布式队列灌轨迹，训练池异步拉批并通过 NCCL/RDMA 周期广播新权重（配合最大版本滞后限制 Staleness Bound 控制 Off-Policy 偏差）。
- **在成熟 LLM RL 底座上扩展 VLA 采样（以 SimpleVLA-RL 为代表）**[14]：直接复用 `veRL` 等现有分布式 RL 训练骨架，补齐多环境并行渲染、VLA 轨迹采样和基于任务成败的稀疏二值奖励（0/1），省去繁琐的手工奖励函数调参，并利用 RL 探索出纯 SFT 示范里未曾出现的高鲁棒动作模式。

### 5.4 真机在线 RL：HIL-SERL 的异步 Actor-Learner 结构

对于精密插拔、柔性物体操作等仿真物理难以精确建模的任务，业界也在推进**直接在物理真机上跑在线 RL**，代表工作是 **HIL-SERL（Human-in-the-Loop SERL）**[15]。

这套系统的 Infra 形态与千卡仿真完全不同，核心问题是**如何在极低物理采样速率下保证安全并快速收敛**：

- **异步双线程 Actor-Learner**：真机侧的 Actor 线程以固定控制频率执行策略，同时接入人类操作员的遥操作手柄；一旦机器人接近危险姿态或卡住不动，操作员实时介入接管，并将“正常探索轨迹”与“人工纠偏轨迹”分别写入 Replay Buffer；
- **高样本效率 Off-Policy 更新**：GPU 上的 Learner 线程异步从 Buffer 中按比例混合采样人工示范与真机探索数据，用样本效率更高的 Off-Policy 算法（如 SAC）结合视觉二值奖励分类器持续高频更新梯度（高 UTD 比率），并周期把最新权重推送给真机 Actor。在边界清晰的单任务上，这套链路通常能在几十分钟到数小时内直接在真机收敛。

### 5.5 常用训练与 RL 框架盘点：与 veRL 的系统对比

实际工程里，具身训练按模型规模和环境载体分成了几条独立生态：

- **运控状态 RL（单机/单卡为主）**：**RSL-RL**（ETH 出品，Isaac Lab 事实标配，极简 PyTorch 原地 PPO，4096 并行环境几乎零框架开销）[16]、**Brax**（Google JAX 生态，MuJoCo MJX / Playground 标配，将物理仿真与策略更新整段编译进静态 XLA 图）以及 **SKRL**（模块化支持 PyTorch/JAX、MAPPO 与 AMP）。
- **模仿学习与 VLA SFT**：**LeRobot**（Hugging Face，PyTorch 通用基线）[6]、**openpi**（Physical Intelligence 开源，JAX/PyTorch，$\pi_0/\pi_{0.5}$ 官方训练与推理栈）[17]，以及面向大规模多机微调的 **OpenVLA / Isaac-GR00T**（底层直接复用 PyTorch FSDP / DeepSpeed）。
- **大规模仿真 VLA-RL**：**RLinf**[13] 与 **SimpleVLA-RL**[14]。

把这些具身框架和 LLM 后训练常用的 **veRL** 放在同一张表里对比，系统边界会非常清楚：

| 维度 | **veRL（LLM RL）** | **SimpleVLA-RL（基于 veRL 扩展）** | **RLinf（原生具身 / Agent RL）** | **RSL-RL / Brax（传统运控 RL）** |
| --- | --- | --- | --- | --- |
| **模型规模与结构** | 7B–百B+ 文本/多模态 LLM | 数 B 参数离散/分块 VLA | 数 B 参数 VLA / World-Action Model | 几万–几十万参数轻量 MLP / CNN |
| **环境载体** | CPU 容器 / 沙箱 / 静态验证器 | GPU 多环境并行仿真渲染 | GPU 物理仿真渲染 / 真机 / 沙箱 | GPU 向量化物理仿真（无视觉渲染或极简） |
| **Rollout 引擎** | SGLang / vLLM（高吞吐文本 Decode） | 扩展多环境渲染 + VLA 轨迹采样 | 独立 Rollout Worker（支持 VLM 与动作头） | 原地 PyTorch / XLA 前向（单卡零拷贝） |
| **资源调度核心矛盾** | GPU 在 Rollout 与 FSDP Trainer 间两方切换（HybridFlow） | 在 veRL 骨架上补齐视觉渲染并行与 VLA 采样 | **Env × Rollout × Learner 三方抢 GPU**（M2Flow 微流水线或异步分离） | 单卡显存全装下，追求极限物理步进 FPS |
| **轨迹数据体积** | 极小（Token ID 序列，单条 KB 级） | 大（多步多视角图像序列） | 大（高维视觉帧序列，吃 RDMA 与 DRAM） | 极小（低维本体状态向量，驻留显存） |

在分布式训练（FSDP / Megatron）和异步集群调度上，大规模 VLA-RL 与 `veRL` 思路一致；多出来的工程复杂度主要集中在三处：**物理仿真/视觉渲染也要抢 GPU**、**轨迹从 KB 级文本变成 MB 级多视角图像流**，以及**连续动作头无法直接复用标准 Token 生成引擎**。

---

## 6. 端侧部署与端云协同 Infra

策略训出来之后，真正决定产品能不能稳定运行、成本能不能跑平的，是端侧运行时和端云协同链路。

### 6.1 端侧策略推理栈选型与 SGLang / vLLM 的适用边界

做云端 LLM Serving 时，**SGLang** 和 **vLLM** 几乎是默认选择；但切到机器人端侧推理，实际落地用到的却是另一套栈：

- **桌面 GPU 原型验证**：常用 **openpi Policy Server**（WebSocket）[17] 或 **LeRobot Async Inference Server**（gRPC），底层靠原生 PyTorch + **`torch.compile`** + 静态形状 **CUDA Graphs** 压低 Python 调度开销（需要注意动态语言 Token 与固定尺寸视觉/动作张量混跑时的图切分和 Padding）；
- **边缘 GPU 生产部署（Jetson Orin / AGX Thor）**：走 **PyTorch/JAX → ONNX → TensorRT**（配合 ModelOpt FP8/INT8/NVFP4 量化）剥离 Python 运行时。结合第 2.3 节的计算分布，把 $\pi_{0.5}$ 类模型的 VLM 主干与去噪头一起编译到 TensorRT 后，公开实测端到端单步耗时可从原生 PyTorch 的 130 ms 级压到 50 ms 左右，直接拉进 20 Hz 实时闭环 [18]；代价是导出流程繁琐且输入分辨率、Action Chunk 长度写死，改动就得重编引擎；
- **低功耗 ARM SoC（RK3566 / 树莓派）**：将剥离训练图后的 PPO Actor、轻量 ACT 或视觉检测模型导出为 **ONNX**，在 ARM CPU 上通过 **ONNX Runtime** 配合多线程绑核与 FP16/INT8 量化执行（几十万参数的步态 MLP 在 RK3566 CPU 上单次前向仅需 1–3 ms）；视觉主干或稍大策略网络再编译到厂商 NPU（如 **RKNN**）。

把它们和 `SGLang / vLLM` 放到一起对比，能看清优化目标的根本分歧：

| 对比维度 | **SGLang / vLLM（云端 LLM Serving）** | **openpi + `torch.compile` / CUDA Graphs** | **TensorRT（边缘 GPU VLA）** | **ONNX Runtime / RKNN（低算力 SoC）** |
| --- | --- | --- | --- | --- |
| **核心优化目标** | 多租户高并发吞吐（Tokens/s）与显存利用率 | 桌面卡快速迭代 + 压低 Python 启动开销 | **Batch=1 极致单次延迟（P99）** 与低功耗 | 极小内存占用、零 Python 依赖、稳定周期 |
| **典型并发形态** | 数十至数千并发请求（Continuous Batching） | Batch=1 单机循环 | Batch=1 单机循环 | Batch=1 单机硬实时循环 |
| **解码 / 计算图模式** | 变长自回归 Token 生成 + Paged/Radix KV Cache | 视觉编码 + 连续 Flow Matching / Diffusion 去噪 | 静态图融合算子 + 低精度量化（FP8/INT8） | 静态图小模型（MLP / 轻量视觉 / ACT） |
| **在具身中的适用层** | **L3 云端多机共享大脑集群**（高并发规划与对话） | L2/VLA 科研调试与真机原型 | L2/VLA 端侧生产部署 | L2 低成本量产本体（如 RK3566） |

核心原因有两条：第一，**Continuous Batching 和 PagedAttention 是为高并发变长序列设计的**，放到单台机器人的 Batch=1 实时环路里既吃不到合批收益，还会多出一层调度抖动；第二，**主流连续 VLA 依赖 Flow Matching / Diffusion 动作头做多步去噪**，不像文本大模型那样走词表自回归采样，标准 `SGLang / vLLM` 并不原生支持这类动作解码循环（只有 $\pi_0\text{-FAST}$、OpenVLA 这类离散动作 Token 模型在结构上贴近自回归引擎）。

**`SGLang / vLLM` 在具身里真正适用的位置是 L3 云端集群**：当成千上万台设备把事件关键帧、语音转写和固定人设前缀并发打回云端时，SGLang 的 **RadixAttention**（跨请求复用固定人设与 L2 Tool Schema 前缀缓存）、分层 KV 池（HiCache / Mooncake）以及高并发 Continuous Batching 才能直接压低单机云端成本。

### 6.2 低算力端侧运行时：进程隔离与控制周期保障

消费级或桌面级机器人不可能塞进一块高功耗桌面显卡，常见主控是 **RK3566 / RK3588** 这类几美元到几十美元的 ARM SoC（或入门级 Jetson Orin Nano），功耗预算往往只有 5–15 W。选定轻量推理引擎后，在端侧保住稳定控制周期的关键在于**执行隔离**：

- **硬实时运控进程**：50–200 Hz 的核心运控循环与端侧策略前向用 **Rust 或 C++** 编写，单独绑定 CPU 核心并配置高实时优先级（如 Linux `SCHED_FIFO`），避免运行期动态内存分配与 GC 停顿；
- **业务与网络进程解耦**：音视频采集、Wi-Fi 重连、云端 WebSocket 通信、日志落盘全部放在独立进程，通过低开销的 **JSON-RPC / Unix Domain Socket / 共享内存**（或 ROS 2、Zenoh、Dora-rs 等机器人通信中间件）向运控进程下发高层指令。哪怕网络抖动或云端大模型超时 5 秒，底层的站立平衡、呼吸微动和安全反射依然稳定运行。

### 6.3 旗舰多模态大模型的冲击：高层大脑协议演进

过去两年，不少团队曾尝试为机器人自研专用的“具身云端大脑”。但到 2026 年，以 **GPT-6 Astra** 为代表的通用旗舰模型在两方面把基线拉高了很多 [7]：

- **架构效率**：稀疏激活架构与更高的视觉/文本 Token 效率，把复杂多模态推理的单位算力开销与首字延迟压到新低；
- **原生 Agent 交互协议**：支持 **Async Tool Calling（异步工具调用）** 与 **Mid-turn Steering（生成中途转向/打断）**。放到具身场景里，这意味着云端大脑在等待机器人执行一个耗时 3 秒的“走过去看桌角”技能时，不需要干等或中断整个会话状态；用户中途突然插话“算了别去了，看我这边”，模型可以在当前回合内直接转向、取消旧工具调用并触发新动作。

对绝大多数中小团队来说，这个变化的工程含义很直接：在 L3 语义理解、世界知识和多轮对话上，自研垂类具身大模型很难跑赢通用旗舰模型。更现实的投入方向是做好**端云协议层、状态同步和成本控制**，让通用旗舰模型像调插件一样稳定驱动本地 L2/L1 技能库。

### 6.4 端云成本测算与推理降本设计

云端旗舰模型好用，但一到消费级硬件商业化就会撞上一堵硬墙：**硬件是一次性买断收费，云端多模态 API 是按 Token 持续扣费**。

先做一笔最直接的测算。假设一台桌面宠物机器人每天活跃陪伴 2 小时，如果采用最朴素的实现，即每秒向云端旗舰多模态 API 发送 1 帧摄像头画面（按每帧 512 个视觉 Token 估算），并携带 2K 历史对话与状态上下文：

$$\text{单小时视觉输入} = 3600\;\text{帧/h} \times 512\;\text{Tokens/帧} \approx 1.84\text{M Tokens/h}$$

哪怕只算视觉输入、不算高频轮询重复附带的文本前缀和音频流，单台设备每天 2 小时就是约 3.7M 输入 Token，一个月 30 天超过 **110M Token**。按主流旗舰多模态 API 每百万输入 Token 数美元的定价口径，**单台设备每月的 API 账单就会达到数十甚至上百美元**。对于一台售价几百到两千元人民币的桌面硬件，用户买回家用两三个月，硬件毛利很快就会被云端账单吞掉。

要让端云协同在消费级产品里跑通经济账，不能只等模型降价，必须在系统层搭四套降本机制（端侧进程隔离与云端削减链路见下图）：

![消费级桌面机器人端云协同架构：进程隔离与四层推理降本链路](/assets/img/posts/embodied-ai-infra-survey/fig-05-cloud-edge-cost-arch.svg)

| 降本机制 | 核心做法 | 压降环节 | 预期收益 |
| --- | --- | --- | --- |
| **事件驱动视觉抽帧（Frame Gating）** | 端侧常驻极轻量检测（帧差运动检测、VAD 语音触发、端侧轻量人脸/手势检测），仅在“人开口说话、视线对上、场景显著变化”时抽取 1–3 张关键帧上传 | 消除静态画面与无效轮询的视觉 Token | 直接砍掉 90%–98% 的视觉输入流量 |
| **分级路由（Model Routing）** | 简单唤醒、固定情绪回应、基础意图分类走端侧小模型或廉价 Flash 模型；复杂多模态推理、长程记忆整理才升级路由到旗舰模型 | 降低单次请求的单价 | 将旗舰模型调用占比压到总交互的 10%–20% 以内 |
| **Prompt Caching（前缀缓存复用）** | 把固定的人设设定、L2 技能 Tool Schema 与稳定长期记忆放在 System/Prefix 前部；动态传感器摘要和最新图像帧严格追加在尾部 | 降低重复上下文的输入计费与 TTFT | 稳定命中缓存后，长前缀输入成本下降 50%–90% |
| **热路径蒸馏（Hot-Path Distillation）** | 持续收集线上高频触发的“感知-指令-技能”短链路日志，定期用大模型生成标注数据蒸馏给端侧小模型或本地路由规则 | 把重复云端调用下沉到端侧零边际成本 | 随上线时间拉长，单机月均云端调用量持续下降 |

做完这四层削减后，再重算一遍：每天 2 小时活跃期内，真正触发云端推理的有效交互往往只有 30–60 轮；其中 80% 落在廉价小模型或端侧热路径，仅约 10 轮进入旗舰多模态模型且每轮只传 1–2 张关键帧并命中 Prompt Cache。单机月度总 Token 消耗可以从上亿级压缩到百万级以内，把月均云端推理成本控制在几元人民币量级。

即便如此，只要设备长期消耗云端算力，纯“硬件买断 + 永久免费云服务”在长期留存用户身上依然存在负现金流风险，最终还需要通过“基础本体 + 换装配件 / 高级记忆与性格订阅”把持续性算力成本对齐到持续性收入上。

---

## 7. 案例拆解：桌面机器人的架构分化与产品边界

> 资料说明：本节关于 Microduck、Ropet 与 Moflin 的硬件形态、定价和公开软件栈信息来自官方发布与开源社区资料 [11, 12]；产品架构取舍与端云成本边界分析则结合前文系统框架推导，不代表各厂商内部未公开代码实现。

桌面机器人拿掉了工业机械臂的负载要求和全尺寸人形的高昂 BOM，把机械复杂度、端侧算力、云端成本和用户体验之间的取舍暴露得很直接。

### 7.1 Microduck 拆解：399 美元硬件栈与“不接云端语音大模型”的取舍

由 Hugging Face 旗下 Pollen Robotics 推出的 **Microduck**（源自开源项目 Open Duck Mini），以 **399 美元** 的定价开启预售后迅速售罄 [11]。拆开它的软硬件栈，能看到一套边界很清晰的方案：

- **硬件与端侧算力**：采用 **RK3566** 主控芯片，搭配总线舵机与 3D 打印结构件，把整机 BOM 控制在消费级开发板区间；
- **软件栈与控制链路**：底层控制与通信服务采用 **Rust + JSON-RPC**，隔离硬件读写和外部控制指令；双足平衡行走策略在 **MuJoCo** 中用 **PPO 强化学习** 配合域随机化训练完成后，导出为轻量 **ONNX** 模型直接在 RK3566 端侧高频运行；
- **刻意不内置云端语音大模型**：按照当下很多 AI 硬件的惯性，通常会给它塞进麦克风阵列和端云语音对话大模型，但 Microduck 刻意拿掉了这一层。

从产品定位看，Microduck 面向的是**极客与开发者社区的开放平台入口**（直接承接 Hugging Face 与 LeRobot 生态）。强行内置云端语音大模型，会立刻拉高回声消除与麦克风阵列 BOM、引入持续 API 运维账单，并因端云对话延迟破坏即时交互节奏。先把 L1 硬件控制、L2 Sim2Real 行走和标准 JSON-RPC 接口做到易复现，把 L3 大脑留给开发者按需接入，符合它作为开发硬件的定位。

### 7.2 极客开发平台 vs 大众消费陪伴（Microduck 对比 Ropet / Moflin）

对比面向普通消费者的桌面陪伴产品（如 **Ropet**、Casio **Moflin** 等），两边在硬件和架构上的取舍差异很明显：

| 对比维度 | 极客开发平台（以 Microduck 为例） | 大众消费级桌面陪伴（以 Ropet / Moflin 为例） |
| --- | --- | --- |
| **核心用户诉求** | 可编程、可复现 Sim2Real、开放控制接口、低门槛二次开发 | 情绪陪伴、治愈触感、低心智负担、开箱即用的生命感 |
| **机械自由度取舍** | 双足多自由度步行（强技术展示属性，但受限于续航与跌落风险） | **极简自由度**（头颈转动、眼神/屏幕微表情、局部蠕动），优先保证静音、可靠与长续航 |
| **L1 / L2 重点** | Sim2Real RL 步态、开源固件与标准化 RPC 接口 | 柔顺微动、体温/毛绒触觉反馈、确定性表情与视线交互 |
| **L3 与商业模式** | 硬件一次性买断，大脑留给社区自接（零云端持续成本） | 严格控制云端 Token 账单，靠**硬件 + 换装配件 / 成长记忆订阅**覆盖长期运营与留存 |

这组对比说明了一件事：在具身产品里，**机械自由度不是越多越好**。双足行走在开发者社区是极佳的 RL/Sim2Real 载体，但放到普通用户书桌上，意味着更高的舵机故障率、更短的续航和时刻需要防备的跌落风险；大众消费级产品更看重用极简可靠的 L1/L2 机械结构，叠加高响应速度的情绪触感、长期记忆和低延迟交互节奏。

---

## 参考资料

1. Physical Intelligence, [$\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054), 2025.
2. GraspVLA Team, [GraspVLA: a Grasping Foundation Model Pre-trained on Billion-scale Synthetic Action Data](https://arxiv.org/abs/2505.03233), 2025.
3. Figure AI, [Helix: A Vision-Language-Action Model for Generalist Humanoid Control](https://www.figure.ai/news/helix), 2025.
4. Google DeepMind, [MuJoCo Playground: GPU-Accelerated Physics Simulation for Robot Learning](https://github.com/google-deepmind/mujoco_playground), 2025.
5. NVIDIA, [Isaac Lab: A Unified Framework for Robot Learning Built on NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacLab), 2024–2026.
6. Hugging Face, [LeRobot: State-of-the-art Machine Learning for Real-World Robotics in PyTorch](https://github.com/huggingface/lerobot), GitHub Repository.
7. OpenAI, *GPT-6 Astra & Agentic Runtime Protocols (Async Tool Calling / Mid-turn Steering)*, 2026.
8. Hugging Face, [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844), 2025.
9. Tony Z. Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA / ACT)](https://arxiv.org/abs/2304.13705), RSS 2023.
10. Cheng Chi et al., [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137), RSS 2023.
11. Pollen Robotics / Hugging Face & Antoine Pirrone, [Open Duck Mini & Microduck Hardware/Software Stack (MuJoCo PPO + ONNX + Rust/JSON-RPC)](https://github.com/apirrone/Open_Duck_Mini), 2025–2026.
12. Ropet & Casio Moflin 公开产品规格与桌面陪伴机器人商业形态公开资料。
13. RLinf Team, [RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation](https://github.com/RLinf/RLinf), 2025–2026.
14. Haozhan Li et al., [SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning](https://github.com/PRIME-RL/SimpleVLA-RL), 2025.
15. Jianlan Luo et al., [Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning (HIL-SERL)](https://hil-serl.github.io/), UC Berkeley, 2024–2025.
16. Robotic Systems Lab (ETH Zurich), [RSL-RL: Fast and Simple Implementation of RL Algorithms for GPU Robotics Simulation](https://github.com/leggedrobotics/rsl_rl), GitHub Repository.
17. Physical Intelligence, [openpi: Open-Source Training and Policy Serving Stack for $\pi_0 / \pi_{0.5}$](https://github.com/Physical-Intelligence/openpi), GitHub Repository.
18. NVIDIA Jetson AI Lab, *Deploying Vision-Language-Action Models ($\pi_{0.5}$) with TensorRT & ModelOpt on Jetson AGX Thor*, 2025–2026.
