---
title: "Personal Agent 架构解析：Muse 与 OpenAI Dots"
date: 2026-10-20 12:00:00 +0800
categories: [LLM Infra, Agent]
tags: [personal-agent, agent-runtime, cloud-computer, durable-execution, memory, security, kv-cache, agentic-rl]
description: "从 Personal Agent 的运行特殊性与主动触发机制出发，对比 Meta Muse、OpenAI Dots 与 Anthropic Managed Agents 的架构取舍：触发监听与执行环境拆分、容器内外密钥与审批分离，以及长休眠和隐私脱敏对 KV Cache 与 RL 训练的影响。"
redirect_from:
  - /posts/muse-architecture/
toc: true
---

## 太长不看（TL;DR）

2026 年 9 月，Meta 发布 Muse，OpenAI 推出基于 GPT-6 Astra 的 Dots [1, 3]。这篇文章按公开资料拆解两套系统的工程取舍：Muse 披露了单用户 VM 内的进程与内核做法 [1, 2]，Dots 只公开了云电脑、本地设备授权和规则审批的产品机制 [3–6]，后半段关于触发调度、故障恢复、KV Cache 与 RL 训练的推演基于公开系统机制，不代表两款产品的闭源源码。

1. **Personal Agent 真正难在“没人盯着时自己醒来干活”**。定时巡检、外部消息唤醒和跨天等审批，把触发监听、工作文件和执行进程拆成了三条寿命完全不同的线，无法再绑在一次对话请求里。
2. **拆成无状态接口还是每人留一台云电脑，是在冷启动成本和环境连贯性之间做取舍**。Anthropic Managed Agents 按需拉起沙箱来压首字延迟；Muse 和 Dots 保留持久云电脑，换来跨任务复用的文件、脚本和登录态，代价是休眠唤醒和空闲资源成本。
3. **主动触发把收件箱变成了攻击入口，防线只能落到进程和只读限制上**。Muse 把模型放进 `systemd-nspawn` 容器，密钥和审批留在容器外，再用内核钩子盯住读过私密文件的进程；Dots 放开了桌面端连本地电脑的授权，但在后台主动研究时锁死了只读连接器。
4. **跨天休眠和隐私数据会同时改变缓存和训练做法**。任务一睡几小时且中间会改写用户记忆，KV Cache 很难常驻显存，恢复时前缀也常已失效；线上轨迹做完隐私脱敏后条件上下文变了，不能拿着脱敏前的 `logprob` 直接算策略梯度。

| 对比项 | Anthropic Managed Agents | Meta Muse（2026.09） | OpenAI Dots（2026.09） |
|---|---|---|---|
| **运行环境** | `session`、`harness`、`sandbox` 拆成独立接口，按需拉起沙箱 | 每用户一台独立 Linux VM，含 Chromium、工作目录与 PostgreSQL | 每个 dot 一台云电脑与云浏览器，桌面端可再授权连用户本地电脑 |
| **主动触发** | 由调用方自行编排事件与恢复 | VM 内 cron 定时任务、后台任务、多子 Agent | `Scheduled` 定时任务、`Proactive Research` 主动研究、跨端续跑 |
| **密钥与权限控制** | 按会话沙箱管理 | `Hatch` 在 `runtime cell` 容器内；`hatch-authd`、`privsep`、`Sentinel` 在容器外 | 云电脑、本地电脑、云浏览器、密码管理器分项授权；Custom Rules + Auto-review |
| **无人值守写限制** | 取决于外部编排策略 | 读过私密文件的进程触发 `Tainted Egress`，外发强制转 `Sentinel` 确认 | 主动研究只准用只读连接器，禁止发消息、改应用数据或控浏览器与电脑 |
| **训练数据口径** | 视 API 协议 | 清理 PII 后可用于模型训练，用户可退出 | 个人版受模型改进开关控制；主动研究及笔记默认不直接用于训练 |
| **公开细节** | 披露接口拆分与 TTFT 收益 [7] | 披露 VM 内组件、Linux 命名空间与调用链 [1, 2] | 披露产品能力与权限规则，未披露底层调度与存储布局 [3–6] |

---

## 1. Personal Agent 的运行特殊性

普通对话助手就算接了联网搜索和代码沙箱，整条处理过程也绑在一次请求里：用户发消息，服务端拼上下文、调模型和工具、流式吐回页面，连接一关，执行环境就能回收。

这两年常见的 Coding Agent（在代码仓库里连续跑长任务的编程助手）虽然能工作几十分钟，处境依然相对干净。代码改坏了可以 `git reset`，对不对有单测和编译器兜底，操作基本封闭在代码仓库里，而且绝大多数时候还是人发一条指令、它跑完一轮再停下来等人验收。

Personal Agent（以 Muse 和 OpenAI Dots 为代表）面对的麻烦完全不同，多出三件前两者都不需要处理的事。

第一，**任务会在没人盯着的时候自己醒来**。用户安排的可能是“每天早上九点查项目邮件、汇总变更并等我确认后回复”，或者是“盯住日程冲突和外部进展，有变化再提醒我”。客户端早就关了，任务还得按定时器或外部事件继续推进，执行过程不能再跟着一次网络连接同生共死。

第二，**它操作的是不可撤回的外部世界，而且真人也在同时改这个世界**。邮件发出去、日程改掉、网页表单点完提交，都没有 `git revert`。用户自己在手机上回了一封邮件、在日历里挪了会议，外部状态随时在变，后台任务不能假设上次读到的状态现在还算数。

第三，**私密数据和工具环境要跨任务长期留下来，但外部风险不能跟着留下来**。上周生成的报告、自己写好的 CLI 脚本、云浏览器里的登录态，以及几周攒下来的个人偏好与项目记忆，下次醒来还要接着用；但某次任务从陌生网页抓回来的内容或临时脚本，绝不能顺手扩散到后续任务的权限里。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-01-runtime-patterns.mobile.svg"><img loading="lazy" alt="单次会话助手与后台主动唤醒 Personal Agent 的路径对比" src="/assets/img/posts/personal-agent-runtime/fig-01-runtime-patterns.svg"></picture>

---

## 2. 主动触发机制：唤醒、降噪与真人插话

### 2.1 把监听留在外面，执行环境按需醒来

Personal Agent 要保持主动，触发来源通常有三类：固定时间表（如 Muse 的 cron 和 Dots 的 `Scheduled`）、外部应用状态变化（新邮件、Slack 消息、日历临近），以及等待条件解除（用户在审批页点了同意，或者在手机上补了一句指令）。

这里立刻撞上第一笔成本账。如果每位用户都配一台完整 Linux VM，里面常驻 Chromium、PostgreSQL 和 Agent 进程，只为等明天早上九点的闹钟或一天两封新邮件，空闲内存、磁盘和调度开销就会按注册用户总数线性增长，远高于实际并发活跃的任务量。

所以，**守着触发条件的部分**和**真正跑浏览器与工具的执行环境**必须在寿命上拆开。定时计划、连接器事件订阅、任务当前步骤和待审批记录，放在轻量的调度与状态存储里长期保存；平时不需要开着 Worker 进程，也不用占着 GPU 显存。只有定时器到期、外部事件命中或审批信号回来时，调度器才拉起执行环境，读回磁盘上的文件和任务记录跑完这一步，撞到下一个等待点立刻释放计算进程。

这个拆法直接决定了两类云电脑方案的成本压力点。Muse 明确把 cron 调度和 PostgreSQL 放进每用户自己的 VM 里 [1, 2]，用户数据和工作目录天生独立，但所有成本压力都落到 VM 休眠、内存镜像恢复和唤醒耗时上；休眠唤醒做不快，要么空闲机吃内存，要么定时任务一到点就卡冷启动。Dots 同样为每个 dot 提供持续可用的云电脑，但官方没有公开底层是休眠 VM 还是按需容器挂载持久卷，这是估算它单用户成本时最关键的未公开项 [3, 4]。

### 2.2 事件来了先过滤，再决定要不要调大模型

把监听和执行拆开只是第一步。真正把主动触发接到邮箱和聊天软件上，马上会撞上三个实际问题：事件噪声、重复投递和子任务扇出。

触发事件不能直接等价于调一次大模型。工作邮箱和 Slack 每天进出几百条动态，每来一条就拉起云电脑和模型循环，不仅 token 开销扛不住，模型还会频繁发无意义的提醒，用户很快就会把通知关掉。实际系统必须在调模型之前加一层廉价过滤：先按发件人、频道或规则筛一遍，对短时间内的连续消息做合并与防抖，给同类提醒设冷却窗口，或者像 Dots 的定时检查与主动研究那样，把低优信息攒成周期性批次处理 [3, 4]，命中真实条件再唤醒完整执行循环。

定时器和外部回调天然会重复投递。网络抖动、下游 webhook 重试、调度节点切换，都可能让同一个闹钟或同一条消息送来两次。调度层需要把长期计划和单次执行实例分开记账，用租约限定同一时刻只有一个 Worker 能推进本次执行，并在每次换人接手时递增执行代次（generation）。旧 Worker 即便因为网络卡顿超时后又恢复连接，靠内存里的取消标志拦不住已经在途的请求，必须由数据库按代次做条件更新，直接拒掉旧代次的晚到写回。像 Temporal 这类持久工作流系统，也是靠外置事件历史重放把等待过程和 Worker 进程寿命拆开的 [10]。

多子 Agent 并发时的限流则必须按整棵任务树算。Muse 支持并发派生多个子 Agent，Dots 支持把工作委派给 Codex 或本地电脑 [2, 4]。如果只在单个 Agent 进程里卡并发数，父任务派生 4 个子 Worker、每个再同时开浏览器或发 4 路接口请求，底层瞬间就会打出 16 路并发。token 预算、浏览器实例数和外部 API 频次，都必须绑在根任务上统一扣减。子 Agent 跑完后只向父任务回传文件版本引用和精简摘要，避免把整页原始网页和冗长日志灌回主上下文；同时，由外部网页汇总生成的摘要必须保留不可信来源标记，防止跨 Agent 传了一手后被当成系统指令。

### 2.3 无人值守的风险与中途真人接管

主动触发还会把两个在对话助手里不突出的问题推到台前。

一个是**提示词注入被放大成无人值守执行**。人在聊天窗口盯着时，至少清楚这轮任务是自己发起的；但在主动触发模式下，外部发来的一封陌生邮件、群里的一条消息或刚抓回来的网页文本，本身就能把后台任务叫醒。如果刚被外部事件叫醒的 Agent 默认握着发邮件、改日程或操控浏览器的写权限，收件箱就等于暴露给了外部指令。这就是 OpenAI 在 Dots 里给 `Proactive Research` 划死红线的原因：后台主动研究**只允许使用只读连接器信息**，不能发消息、不能改插件数据、不能操控浏览器和电脑；凡是涉及外部写操作，只能走用户明确下达的任务，再过自定义规则和自动审查 [3, 6]。

另一个是**真人随时会中途插话和接管**。Personal Agent 不同于跑完才交卷的离线批处理，后台跑任务的同时，人也在正常回邮件、改日程。Dots 允许用户从 ChatGPT、Slack、Teams 或手机端持续给同一个 dot 下达新指令、修改方向，并把状态汇总在 `In progress`、`Scheduled`、`Completed` 三个视图里；云浏览器遇到二次验证或敏感页面时，用户可以直接点 `Take over` 接管屏幕，登完再把控制权交回去 [3, 4]。这意味着后台任务不能按一张写死的静态流程图闷头跑到底，每次唤醒或执行外部写操作前，都要把跨端新消息关联回当前任务，并重新核对外部应用有没有已经被用户本人改过。

---

## 3. 两种运行形态：按需拼装与持久云电脑

一旦任务既要跨天睡醒、又要保留工作文件和工具环境，底层的算力组织就分成了两条路线。

第一条路线是**拆碎了按需拼**。Anthropic 在 claude.ai 中使用按会话分配的临时容器，在 Managed Agents 里进一步把 `session`（外置事件记录）、`harness`（执行循环）和 `sandbox`（沙箱环境）拆成独立接口，模型真要执行命令时才拉起沙箱。官方数据显示，改成按需创建环境后，中位首字延迟（TTFT）降低了约 60%，P95 降低了 90% 以上 [7]。这种拆法省资源、冷启动快，代价是每次要延续工作目录、自定义依赖或浏览器登录态时，都要靠外部挂载与状态同步重新接起来。

第二条路线是**直接给一台持久云电脑**，Meta Muse 和 OpenAI Dots 都选了这条路。原因很直接：Personal Agent 反复处理的往往是同一批文档、自己写好的 CLI 脚本、装好的工具链和网页登录态；碰到没有专用 API 的网站和应用，还要靠浏览器和 Shell 顶上去。

**Meta Muse** 给每位用户分一台独立的 Linux VM，内置 Chromium、编译工具链、工作目录和本地 PostgreSQL，客户端通过安全通道连接这台 VM；模型推理和遥测不在 VM 本地跑，统一经受控代理发往远端 GPU 集群 [1, 2]。用户的文件和本地应用状态都收在同一台 VM 内，数据按用户隔开很直观。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.mobile.svg"><img loading="lazy" alt="Muse VM 容器内外组件划分" src="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.svg"></picture>

**OpenAI Dots** 给每个 dot 配了一台专属 Cloud Computer 和云浏览器，云端网站的登录状态与用户本机浏览器分开保存。碰到要改本地代码库或调用本机 Skills 时，用户可在桌面端单独授权，让云端 dot 向用户本地电脑派发任务，也能把任务委派给 Codex [3–5]。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.mobile.svg"><img loading="lazy" alt="Dots 云电脑、连接器与可选本地电脑" src="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.svg"></picture>

把这两条路线摆在一起看，取舍很明确。Anthropic 优先把无状态调度和首字延迟压低；Muse 的单用户 VM 用较重的封装换来现成的持久目录和租户隔离，规模做大后休眠唤醒速度与单机密度是硬账；Dots 通过桌面端授权连上用户本地电脑，省了把本地环境全搬上云的麻烦，也把权限风险从云端容器一路延伸到了用户自己的操作系统里。

---

## 4. 权限控制：把密钥、审批和模型拆开

### 4.1 Muse：模型关在容器里，密钥和审批留在外面

聊天助手里遇上提示词注入，顶多是模型答非所问；但在能跑 Shell、发邮件、控浏览器的 Personal Agent 里，靠 Prompt 约束模型“不要泄密”根本靠不住。只要工具进程直接拿着 OAuth 密钥，或者有权限改防火墙与审批策略，模型读到一个恶意网页就可能失守。

Muse 公开了目前最细的一套进程级实现 [2]。它的执行框架叫 `Hatch`，如果直接拿 VM 的 root 跑，模型进程就能读磁盘上的凭据、关掉审批服务。Meta 的做法是在单台用户 VM 内部再切一刀：用 `systemd-nspawn` 把 `Hatch`、工作目录和工具脚本放进名为 `runtime cell` 的容器里，连接器执行、凭据保管、动作审批和数据库服务全部留在容器外的 VM 宿主侧，作为独立的 systemd 服务运行。

| 组件 | 所在位置 | 职责 |
|---|---|---|
| `Hatch` 与工作空间 | `runtime cell` 容器内 | 跑 Agent Loop、读写工作目录、执行脚本与自定义 CLI |
| `privsep` workers | 容器外（VM 宿主侧） | 以受限权限调用邮件、日历等内置连接器 |
| `hatch-authd` | 容器外 | 保管真实 OAuth 密钥，只向容器内发放替身令牌（Stub Token） |
| `Sentinel` | 容器外 | 审批连接器动作与网络外发请求，接收独立界面的用户确认 |
| `hatch-safety` | 容器外 | 对模型输入输出做独立安全检查 |
| PostgreSQL / Proxies | 容器外 | 保存持久应用状态；代理远端模型推理与遥测流量 |

容器里装依赖、管文件往往仍需要 `root` 视图，但绝不能因此拿到 VM 宿主侧的特权。Muse 用 Linux User Namespace 把容器里的 `uid=0` 映射到外层的普通非特权 UID [8, 9]，同时剥掉 `CAP_SYS_PTRACE`、`CAP_NET_ADMIN` 等内核能力位，禁掉 `io_uring` 这类高风险系统调用 [2]。就算容器内的工具进程被诱导执行恶意命令，也改不了外层 `Sentinel` 的规则，读不到 `hatch-authd` 的内存。

调用内置连接器时，容器内的 CLI 只负责解析参数和打开调用方有权读取的本地文件，然后通过 Unix Domain Socket 发给外层的 `privsep` worker。外层不信任请求体里自报的身份，直接通过内核的 `SO_PEERCRED` 获取对端真实的 `PID / UID / GID`，通过 `SCM_RIGHTS` 接收已打开的文件描述符 [2, 12]。容器里拿到的永远只是 `hatch-authd` 发出的替身令牌，请求过了 `Sentinel` 审批，才由受控出口代理在流量发往外部前替换成真实密钥。

浏览器走的是同一套路子：Muse 把 Chrome DevTools Protocol（CDP）放在容器外管理，浏览器子 Agent 只能读无障碍树快照和调受限操作接口，不能在网页里直接执行任意 JavaScript [2]。

这里也要分清三件不同层面的事：租户之间的 VM 切分防的是不同用户串数据；单台 VM 内把容器和宿主服务分开，防的是模型越权篡改自己的规则；至于云服务商能不能读到 VM 内存，前面两层都管不到，那要靠硬件级机密虚拟机（Confidential VM），Meta 在架构说明里明确把它列在当前 Secure VM 之后的下一步规划中 [2]。

### 4.2 网络出口的难题：白名单挡不住外泄，eBPF 也有盲区

单纯靠域名白名单挡不住数据外泄。Anthropic 在 2026 年 5 月的公开复盘里记录过一个案例：白名单内放行的合法域名自己就提供上传接口，容器里的私有文件照样能被发到外部账号里 [14]。域名白名单授予的是整个域名下所有接口的可达性，出事时往往得核对具体的请求方法、目标账号和这批数据的来源。

Muse 在出口控制上加了 **Tainted Egress** [2, 15]。做法是用 Linux eBPF 和 LSM 钩子盯住进程是否读过用户私密文件；只要读过，内核就给该进程打上污点标记，并顺着子进程、管道和共享内存继续传递。带标记的进程想往外发请求时，自动放行规则立刻失效，强制转交 `Sentinel` 等用户确认。

这套内核污点追踪能防住进程偷读文件再直接发出去的攻击，但有两处绕不开的局限。第一，内核盯的是操作系统层面的进程数据流，盯不住经过模型上下文转一圈的语义转述：模型前一步读到私密内容，下一步换个说法拼进另一个无关工具的参数里，内核很难把两次调用判成同一条污点链。第二，污点一旦沿着共享通道或常驻进程扩散开，后面几乎所有外发请求都弹人工确认，用户很快会审批疲劳，防线就会流于形式。所以内核追踪只能作为一层保险，还得和最小权限、只读工具叠着用。

还有一个容易漏掉的时间差。哪怕外层服务通过文件描述符接住了附件，文件描述符锁的是文件对象（inode），锁不住某一刻的字节内容。如果用户在审批界面看过 `report.pdf` 并点了同意，但在真正上传前的瞬间，容器内另一个进程把文件内容改掉了，发出去的就是篡改后的版本（TOCTOU 竞态）。要堵住这个时间差，审批记录必须直接绑定不可变的内容哈希，不能只绑文件路径：发起审批前就把附件固化为只读版本，或者用 Linux `memfd_create` 配合 `F_ADD_SEALS` 锁死写操作 [13]，真正发请求前再核对一次目标账号、参数和内容摘要。

### 4.3 Dots：分项授权、自动审查与本地电脑风险

Dots 没有公布底层进程和容器的切分方式，公开的是应用与规则层的做法 [3–6]。

用户给 dot 授权时，云电脑、本地电脑、云浏览器、网络访问和密码管理器分别独立控制；具体操作同时受应用权限、`Custom Rules` 和 `Auto-review` 约束，发邮件前自动审查会检查收件人和正文，且核心安全检查不会被用户自定义规则绕过。遇到网站登录或敏感页面时，画面切给用户接管，密码由宿主侧填充，不暴露给模型上下文；后台主动研究则锁死在只读连接器上。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-06-authorization.mobile.svg"><img loading="lazy" alt="Muse 与 Dots 的操作控制路径" src="/assets/img/posts/personal-agent-runtime/fig-06-authorization.svg"></picture>

两家摆在一起，差异不只是信息公开程度不同。Muse 把整条防线压在云端 Linux 内核与受控代理上，模型即使被诱导跑出恶意指令，破坏范围也会先被容器和外层代理卡住；Dots 一旦在桌面端打开本地电脑授权，云端任务就能直接接触用户自己的文件系统、本机浏览器和本机 Skills。个人宿主机上堆满长期登录态、SSH 密钥和私人文件，这时承担的已经完全是另一类风险。

---

## 5. 长周期运行绕不开的三个底层问题

### 5.1 外部写操作的不可逆窗口

数据库里的状态更新可以包进单个事务，要么全成、要么回滚；但 Personal Agent 调第三方接口发邮件、改日程、填表单，远端服务不在本地事务里。

整个故障恢复里，真正难处理的窗口只有一个：Worker 先把本地状态落盘记成“已提交”，把请求发了出去，远端也确实执行成功了，但 Worker 在收到响应、把本地标成“已完成”之前进程挂了。新 Worker 接手恢复时，本地数据库里只写着“已提交”，分不清远端到底成没成。

LangGraph 的 `interrupt()` 恢复时会重跑中断节点，Temporal 重放事件历史后也可能重新调度 Activity [10, 16]。本地数据库的代次校验只能拦住旧 Worker 覆盖本地状态，第三方接口根本不认你的代次号。这时候能不能自动重试，只取决于下游服务给不给对应能力：

1. **支持服务端幂等键**（如 Stripe API [17]）：重试时带上首次落盘就固定下来的动作 ID，远端识别重复键后直接返回首次结果，避免重复生效。
2. **支持按业务单号可靠反查**：恢复前先查远端记录，确认已生效且参数一致后再在本地补记完成。需要注意，查不到记录也可能是下游延迟可见，不能直接当成原请求失败就立刻重发。
3. **既无幂等键，也无可靠反查**（普通发信、网页表单提交和大多数浏览器点击都落在这类）：**绝不能自动重发**，必须把任务停在 `UNKNOWN` 状态，等用户或人工对账后再决定是否继续。

只要外部接口既不支持幂等、也没法反查结果，“崩溃后 100% 自动续跑”和“绝不重复发信扣款”就不可兼得。对 Personal Agent 来说，停下来等人工确认永远比替用户重复发邮件或重复下单安全。

### 5.2 删除记忆后的派生残留与跨天 KV Cache

Personal Agent 会把跨任务的文件、偏好和项目事实长期留下来。Muse 允许用户直接查看、编辑和删除工作空间中的 Memory 文件；Dots 会从 ChatGPT Memory 获取初始上下文并在日常工作中继续攒 Dot Memory，同时官方文档专门说明，**断开某个插件连接不会自动删掉此前已经形成的记忆** [2, 4]。

用户一旦删除一封敏感邮件或某条记忆，原始数据往往已经衍生出全文索引、向量条目、历史摘要、组装好的 Prompt 以及推理侧的 KV Cache。只删原始记录或只清一条向量，旧摘要和缓存块照样会在下次生成时把已删内容带出来。落盘文件时要先写不可变文件和内容哈希、再单事务提交数据库引用（宁留待回收的孤立文件也不留悬空引用）；权限和可见性则挂一个单调递增的版本号：用户删数据或撤权限时先同步递增版本号，读摘要和复用缓存前先核对版本，让旧派生结果立刻逻辑不可见，后台再异步清物理副本。用 PostgreSQL PITR 做时间点恢复时 [11]，恢复完也要先和独立的删除、撤权日志对账，防止把备份时间点之后删掉的私密数据重新恢复出来。

顺带一提检索后端的选型：个人记忆查询大多先按用户 ID 和时间过滤，过滤完往往只剩几十到几百条候选，关系库索引加 CPU 距离计算就够快；只有跨用户共享文档库或大并发向量召回，才有必要引入 GPU 近似最近邻引擎。

再看推理显存。一次长上下文任务的 KV Cache 动辄占掉数 GiB GPU 显存，具体量级取决于模型层数、KV Head 数、量化精度和序列长度。Personal Agent 等审批、等定时唤醒动辄几小时，把 KV 一直按在 HBM 里，在线推理并发很快就会掉下来。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.mobile.svg"><img loading="lazy" alt="长任务中任务记录、执行进程与 KV Cache 的不同寿命" src="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.svg"></picture>

工程上通常按等待时长分层处理：几秒内的短工具调用留在本地 HBM 或下沉到 Host 内存；分钟到小时级的等待，通过 [SGLang HiCache](/posts/sglang-hicache/) 这类分层缓存异步写到 L3 存储池再腾出显存，或者直接淘汰。

但任务醒来后，**并不是只要存了旧 KV 就值得搬回来**。vLLM 这类基于块级哈希链的 Prefix Caching，要求前面连续块的 Token 序列完全一致，并用 `cache_salt` 隔离不同用户的缓存 [18]。Personal Agent 睡了一夜醒来，前面拼进去的动态 Memory、近期日程摘要或工具列表往往已经变了几行，改动位置之后的块全部失效，只能命中开头没动过的那段。再加上模型权重、量化格式、TP 切分、当前权限版本号的校验，以及从远端读回再加载进显存的排队与搬运时间，如果前缀改动大，直接重算 Prefill 往往比跨节点恢复更快。

### 5.3 线上轨迹进 RL 训练的三个前提

Muse 说明交互对话和工具/子 Agent 轨迹清理 PII 后可用于模型训练，用户可以选择退出；Dots 个人版由模型改进开关控制训练用途，主动后台研究及笔记默认不直接用于训练 [2, 6]。

不过，产品界面里给用户看的活动日志，离能进强化学习训练集还差三道坎。结合 [Search-R1 训练笔记](/posts/search-r1-notes/) 和 veRL Agent Loop 的做法 [19]，数据管道至少要过下面三关。

最直接的一关是用 `response_mask` 盖住非模型采样的 Token。一条完整轨迹里混着模型自己生成的动作、工具吐回来的网页正文、Shell 输出和用户审批信号。算 Policy Loss 时，必须用 `response_mask`（对应 Search-R1 的 `info_mask`）把外部注入的 Token 置 0，让它们只参与后续推理的 Attention，不参与策略梯度更新。

更隐蔽的坑在隐私脱敏之后：旧的 `logprob` 不能继续沿用。Personal Agent 的真实轨迹里满是姓名、邮箱、手机号和私密文件片段。脱敏流程把前文条件上下文里的真实信息换成占位符后，新序列与线上采样时记录的旧策略对数概率在概率条件上已经不对应。如果拿脱敏后的文本硬配脱敏前的旧 `logprob` 去算 PPO 重要性采样比率，梯度估计会直接跑偏。工程上要么在受控环境内基于原始 Token 序列处理，要么对脱敏后的新序列重新前向计算参考分布，要么在 τ-bench 这类按最终状态验结果的模拟环境里重新采样 [20]。

并发子 Agent 的日志也不能按时间戳硬拼成单条序列。父任务同时起几个子 Worker 查资料、跑脚本时，直接按时间顺序把所有日志拼成一条线性样本，会凭空造出“Worker B 在做决定前已经看到 Worker A 中间输出”的假因果。样本构造必须记下每次模型调用当时真实可见的输入范围，在每个独立策略主体内部单独组织采样序列。

---

## 参考资料

1. [Meta — How We Designed Muse](https://introducing.muse.ai/)（2026-09）
2. [Meta — How We Built Safety Into Muse](https://research.meta.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse)（2026-09-08）
3. [OpenAI — Introducing dots](https://openai.com/index/introducing-dots/)（2026-09-29）
4. [OpenAI Help — Getting started with your dot](https://help.openai.com/en/articles/20001530-getting-started-with-your-dot)
5. [OpenAI Help — Manage dots in ChatGPT workspaces](https://help.openai.com/en/articles/20001554-manage-dots-in-chatgpt-workspaces)
6. [OpenAI Help — Dots privacy, security, and safety FAQs](https://help.openai.com/en/articles/20001529-dots-privacy-security-and-safety-faqs)
7. [Anthropic — Managed Agents](https://www.anthropic.com/engineering/managed-agents)
8. [systemd-nspawn(1) — Linux manual page](https://man7.org/linux/man-pages/man1/systemd-nspawn.1.html)
9. [user_namespaces(7) — Linux manual page](https://man7.org/linux/man-pages/man7/user_namespaces.7.html)
10. [Temporal — Tasks and Workflow Replay](https://docs.temporal.io/tasks)
11. [PostgreSQL — Continuous Archiving and Point-in-Time Recovery (PITR)](https://www.postgresql.org/docs/current/continuous-archiving.html)
12. [unix(7) — SO_PEERCRED and SCM_RIGHTS](https://man7.org/linux/man-pages/man7/unix.7.html)
13. [memfd_create(2) — File Sealing](https://man7.org/linux/man-pages/man2/memfd_create.2.html)
14. [Anthropic — How we contain Claude across products](https://www.anthropic.com/engineering/how-we-contain-claude)（2026-05-25）
15. [Linux Kernel — LSM BPF Programs](https://docs.kernel.org/bpf/prog_lsm.html)
16. [LangGraph — Interrupts and Checkpointing](https://docs.langchain.com/oss/python/langgraph/interrupts)
17. [Stripe API — Idempotent Requests](https://docs.stripe.com/api/idempotent_requests)
18. [vLLM — Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
19. [veRL — Agent Loop Documentation](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)
20. [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)
