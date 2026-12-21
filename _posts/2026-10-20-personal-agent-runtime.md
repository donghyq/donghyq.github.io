---
title: "Personal Agent 架构解析：Muse 与 OpenAI Dots"
date: 2026-10-20 12:00:00 +0800
categories: [LLM Infra, Agent]
tags: [personal-agent, agent-runtime, cloud-computer, durable-execution, memory, security, kv-cache, agentic-rl]
description: "从主动触发和跨月长运行切入，拆解 Personal Agent 与对话助手、Coding Agent 的工程差别：休眠 VM 怎么被外部唤醒、四类触发与防噪门控、Muse 容器内外拆权与 eBPF 盲区、Dots 本地电脑授权风险，以及无幂等外部写操作与长期记忆脏账。"
redirect_from:
  - /posts/muse-architecture/
toc: true
---

## 太长不看（TL;DR）

2026 年 9 月，Meta 发布 Muse，OpenAI 推出基于 GPT-6 Astra 的 Dots [1, 3]。两款产品均未开源：Muse 披露了单用户 VM 内的容器与进程实现 [1, 2]，Dots 公开了云电脑、本地设备授权与规则审批的产品设计 [3–6]。下文顺着 Personal Agent 独有的主动触发、执行载体和长周期约束往下拆，产品未披露部分均按公开系统原理推演。

1. **休眠省钱和主动触发天生打架**。空闲云电脑必须挂起才能控住单用户内存成本，但 VM 一睡着，内部 `crond` 不会响，外部 webhook 也打不进去，系统必须在 VM 之外另起一层轻量的共享常驻看门服务。
2. **主动触发能不能跑通，取决于多少无效事件被挡在模型前面**。面对每天几百条邮件与群聊变动，真正吃工程量的是增量游标、去重防抖、Agent 自调度，以及判定“无事发生”后直接 `NO_OP` 安静退出。
3. **无人值守唤醒把收件箱变成了远程执行入口**。陌生邮件里的提示词注入可以直接叫醒后台任务，Muse 靠容器内外拆进程、外置密钥与 eBPF 污点追踪兜底，Dots 靠把后台主动研究锁死在只读连接器上兜底。
4. **跨月运行绕不开三笔脏账**：无幂等且不可反查的外部写操作崩溃后只能停在 `UNKNOWN` 问人；长期记忆会积累偏好打架和删除后的派生残留；动态记忆改写前缀会打穿旧 KV 缓存，隐私脱敏则会破坏 RL 训练的旧 `logprob`。

| 对比项 | Anthropic Managed Agents | Meta Muse（2026.09） | OpenAI Dots（2026.09） |
|---|---|---|---|
| **执行环境** | `session` / `harness` / `sandbox` 拆成独立接口，按需拉起沙箱 [7] | 每用户一台独立 Linux VM，含 Chromium、工作空间与 PostgreSQL [1, 2] | 每个 dot 一台云电脑与云浏览器，桌面端可再授权连用户本地电脑 [3–5] |
| **主动触发能力** | 由调用方自行编排事件与恢复 | VM 内 cron、后台任务、多子 Agent [1, 2] | `Scheduled`、`Proactive Research`、跨端（ChatGPT/Slack/Teams/Mobile）续跑 [3, 4] |
| **密钥与权限控制** | 按会话隔离沙箱 | `Hatch` 在 `runtime cell` 内；`hatch-authd`、`privsep`、`Sentinel` 在外 [2] | 云电脑、本地电脑、云浏览器、密码管理器分项授权；Custom Rules + Auto-review [4–6] |
| **后台自动动作限制** | 取决于外部编排 | 读过私密文件的进程标 `Tainted`，外发强制转 `Sentinel` 确认 [2] | `Proactive Research` 仅限只读连接器，禁发消息与控浏览器/电脑 [3, 6] |
| **官方公开深度** | 披露接口拆分与 TTFT 收益 | 披露 VM 内组件、Linux 命名空间与 IPC 路径 | 仅披露产品机制与权限规则，未披露底层虚拟化与调度 |

---

## 1. Coding Agent 与 Personal Agent 的环境差异

普通对话助手最好管：用户发一句，网关拼历史、调模型和工具、流式吐回页面，关掉标签页后临时沙箱顺手就能回收。

哪怕把任务拉长到几十分钟的 Coding Agent，运行环境其实也干净得多。代码改坏了有 `git reset`，对不对有编译器和单测给客观反馈，工具活动范围基本封闭在代码仓库里，而且绝大多数时候依然是人敲下一条指令、Agent 跑完一轮再停下来等人看 diff。

换成 Personal Agent，这几条前提同时失效。设想两个最常见的日常托付：“每天早上九点翻一遍项目邮件，发现客户改了交付日期就顺手核对下周日程，草拟回复等我拍板”；或者“我刚发完一封催款邮件，如果 48 小时对方没回，后天下午叫醒我并把跟进邮件写好”。

这类任务在没人盯着屏幕时就会自己醒来，客户端早就断开了，执行过程必须脱离单次网络连接独立活着。它碰的外部世界也没有 `git revert`：邮件发出去收不回，日程一改通知立刻飞到同事手机上，网页表单点完提交就成了真实订单。

更别扭的地方在于，用户本人也在正常生活里操作同一个邮箱、日历和 Slack。后台任务昨天记下“周四下午空闲”，今天上午用户自己约了一场面试；任务刚草拟好回复准备等确认，用户在手机上随手已经把那封邮件回掉了。后台系统永远和真人并发修改同一份外部世界。

与此同时，它还要替一个人连续工作几个月。上周写的月报脚本、装好的 CLI 依赖、云浏览器里的登录态、慢慢攒下来的个人偏好和项目背景，下次醒来都得接着用；但昨天从陌生网页或垃圾邮件里读到的文本，又绝不能顺手带进后续任务的权限里。这些条件叠在一起，决定 Personal Agent 能不能长期跑下去的，就变成了无人值守下的休眠唤醒、权限隔离和长期状态维护。

---

## 2. 主动触发架构：看门层、唤醒方式与防噪门控

### 2.1 休眠 VM 与外部常驻看门层

像 Muse 那样给每位用户配一台独立 Linux VM，里面装好 Chromium、工作目录和 PostgreSQL [1, 2]，马上会撞上一个绕不开的账：要省钱就得休眠，可 VM 一休眠，里面的主动触发就全哑火了。

假设 10 万个注册用户里，任意一分钟真正有后台任务在跑的只有 2,000 个。如果为了等明天早上九点的 cron 或一天两封新邮件，让 10 万台带着浏览器和数据库的 Linux VM 全天候热跑，空闲内存和宿主调度开销会直接跟着总注册人数线性膨胀，单用户成本根本兜不住。

可一旦把空闲 VM 挂起到磁盘，跑在 VM 里的 `crond` 进程也跟着停了；邮箱或 Slack 发来的外部 webhook 更打不到一台已经休眠的虚拟网卡上。另外还有一个上线后才容易踩到的坑：多数外部连接器的 OAuth `access_token` 一两小时就会过期，如果 VM 连续睡了一周没人理，连 `refresh_token` 都因为长期未轮换而失效，下一次定时任务醒来只会静默报鉴权失败。

因此，无论执行环境选的是休眠 VM 还是按需容器，系统都必须把**常驻看门层**抽到用户计算环境之外。定时调度轮、外部连接器的 webhook 入口、低频轮询器、OAuth 令牌的后台续期，以及待审批任务的唤醒条件，统一交由共享的多租户轻量服务托管。平时用户 VM 安心挂起，只占一块冷磁盘；只有看门层判定确实有事可干，才触发 VM 唤醒或拉起容器，把增量事件塞进去跑完这一步，撞到下一个等待点立刻再次释放计算进程。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-01-proactive-trigger.mobile.svg"><img loading="lazy" alt="Personal Agent 外部常驻看门层与休眠 VM 按需唤醒路径" src="/assets/img/posts/personal-agent-runtime/fig-01-proactive-trigger.svg"></picture>

Muse 明确披露 VM 内部装有 cron 与 PostgreSQL [1, 2]，Dots 对外只承诺每个 dot 配有持久云电脑以及定时和主动研究能力，两家都没有公开休眠镜像的唤醒耗时与外部触发层拆分方式 [3, 4]。但这层看门服务做得够不够薄、休眠 VM 拉起来要 2 秒还是 20 秒，直接决定这套架构在 C 端能不能规模化。

### 2.2 四类触发与真实世界的接入短板

看门层面对的触发源大致分成四类，每一类在工程上都有自己的短板。

最省事的是**固定定时（Cron / Scheduled）**，适合早报、周报和固定巡检，Muse 的 VM 内 cron 和 Dots 的 `Scheduled` 都属于这一类 [1, 3]。它的毛病也很直观：周期设密了全是无效空转，设疏了又赶不上需要立刻处理的急事。

响应最快的是**外部推送（Webhook 或长连接）**，Slack、GitHub 和部分企业邮箱支持有新变动立刻推回调。问题在于，真实世界里大量 C 端工具和个人 SaaS 压根不给第三方开放 webhook，或者把推送接口锁在昂贵的企业套餐里；个人常用的航班动态、账单页面和普通网站甚至连正式 API 都没有。

于是**降级轮询（Adaptive Polling）**在 Personal Agent 里躲不掉。碰到没有推送能力的数据源，只能由外部看门层按自适应节奏去拉增量：白天活跃时段每十几分钟查一次，凌晨自动拉长到两小时，连续多次没变化就做指数退避。轮询量一上去，还要紧盯上游平台的全局频率限制，防止替几万个用户做后台巡检把整个应用的 API 配额直接打穿。

真正让 Personal Agent 摆脱“定时脚本”感的，是第四类 **Agent 自调度（Self-Scheduling）**。很多唤醒点根本没法让用户提前写死 cron：比如 Agent 刚帮用户发出那封催款邮件，它在结束本轮执行前，自己往看门层注册一条“48 小时后唤醒我检查对方有没有回复”的一次性检查点；如果对方 3 小时后就回了邮件，外部事件提前叫醒任务，并顺手把那条 48 小时检查点撤销掉。唤醒条件从此由任务状态动态生成，跟着外部反馈走。

### 2.3 把无效唤醒挡在模型前面

触发接通之后，系统最容易死在另一种故障上：醒得太勤，说得太碎。一个工作邮箱加上几个活跃 Slack 频道，一天进出几百条动态。如果每来一条都把休眠 VM 拉起来、把几万 token 的记忆和工作文件灌进前沿模型，不仅算力账单扛不住，模型每隔十几分钟弹一条“刚收到一份周会纪要”，用户两天就会把通知全关掉。

看门层必须在模型前面挡住几件事。先是**增量游标（Watermark）与事件去重**：定时器和外部 webhook 都是至少一次投递，网络抖动或下游重试很容易把同一封邮件送来两遍；轮询拉回来的列表里更混着昨天已经看过的旧条目。看门层必须按每个数据源记录上次消费到的游标（例如邮箱的 `historyId`、消息时间戳或文档版本号），配合事件级去重键，否则 Agent 每次醒来都会对着同一封未读邮件反复总结、反复发提醒。

过了去重，进来的新事件先走**便宜的确定性规则与防抖合并**：按发件人、频道或关键词筛一遍；同一个 Slack 讨论串三分钟里连蹦二十条消息，先按防抖窗口攒成一条批次事件再评估；实在需要语义判断“这封邮件算不算紧急”，也先用小模型或轻量分类器做前置筛选，过了阈值才唤醒云电脑和主力模型。

即便云电脑真的被叫醒了，运行时协议里也必须把 **`NO_OP`（安静退出）** 做成一等返回值。大量后台巡检读完一圈，结论就是“今天一切正常，无需打扰”。如果模型每次空跑都往主对话里写一句“我上午九点查了邮件，没有异常”，跑上两个月，主上下文就会被成百上千条废话迅速淹没。正常做法是允许任务静默结束，只更新游标不发通知、也不污染主对话流；同时给用户设打扰冷却窗口，低优发现攒成早晚一次的摘要，真正紧急的变动（如会议改期、航班取消）才即时推送。

当同一个任务的定时检查点和外部回复撞在一起，或者旧 Worker 网络卡顿超时被新 Worker 接管时，任务状态写回必须附带单调递增的执行代次（generation）做条件更新，由存储层直接拒收旧 Worker 晚到的写入；像 Temporal 这类持久工作流系统，本质上也是靠外置事件历史把等待过程和 Worker 进程寿命隔开 [10]。多子 Agent 并发派生的浏览器实例、token 预算和外部 API 频次，同样要挂在根任务上统一扣减，防止一次后台巡检派生多层子任务瞬间打出十几路并发，把账号限流打爆。

### 2.4 真人插话、状态漂移与画面接管

离线批处理最省心的地方在于，任务跑完前没人会去动输入数据。Personal Agent 在后台休眠等待的几个小时里，用户本人正拿着手机正常回邮件、删日程、改文档。

OpenAI Dots 把用户从 ChatGPT、Slack、Teams 和移动端发给同一个 dot 的目标与修改指令统一收进 `In progress`、`Scheduled`、`Completed` 视图，并在云浏览器撞上登录二次验证或敏感页时，允许用户点 `Take over` 直接接管屏幕，操作完再把控制权交回去 [3, 4]。

落到运行时设计上，后台任务不能按一张写死的静态流程图闷头跑到底。每次从休眠醒来、或者准备把一封草稿真正发出去之前，系统都要先检查有没有跨端进来的新指令要合并到当前任务里，并重新拉一次目标对象的最新外部状态做核对，确认那封邮件用户自己还没有回过、那场会议也没有被改期，再决定下一步动作。

---

## 3. 执行载体与权限防线：Muse 与 Dots 的两种解法

### 3.1 按需拆沙箱与持久云电脑的取舍

任务跨天休眠又要保留工作环境，底层算力组织于是出现了一条清晰的分叉。

Anthropic 在 Managed Agents 里选择把执行链路拆碎：将 `session`（外置事件记录）、`harness`（执行循环）和 `sandbox`（沙箱环境）拆成三个独立接口，只有模型真要跑命令时才临时拉起沙箱。官方披露，改成按需创建环境后，中位首字延迟（TTFT）降了约 60%，P95 降了 90% 以上 [7]。这套拆法优先压低冷启动和空转开销，适合把计算做得尽量轻、尽量无状态。

Meta Muse 和 OpenAI Dots 反过来都选了**持久云电脑**。Personal Agent 干活不像跑一次独立代码评测，它反复依赖同一份工作目录、自己封装的 CLI 工具、装好的编译依赖和云浏览器登录态，遇到没开放 API 的软件还要靠浏览器和 Shell 硬顶。如果每次定时醒来都要从裸容器重新装包、重新挂载、重新登录，连贯性会断掉。

两家在落地形态上各有侧重：Muse 为每位用户分配一台独立的 Linux VM，内置 Chromium、编译工具链、文件系统和本地 PostgreSQL，大模型推理和遥测统一经受控代理发往远端 GPU 集群 [1, 2]；Dots 为每个 dot 配了一台云电脑和云浏览器，云端网站登录态与用户本机浏览器分开保存，同时允许用户在桌面端额外授权，把需要访问本地代码库或本机 Skills 的任务派给用户自己的本地电脑，也能委派给 Codex [3–5]。

### 3.2 Muse：VM 内把模型关进容器，密钥和审批留在外面

主动触发一旦打开，提示词注入的破坏力就完全变了味。聊天气泡里中招，顶多是模型嘴里胡说几句；但在没人盯着屏幕的后台任务里，一封发给用户的陌生邮件就能把 Agent 叫醒。如果执行工具的进程手里直接捏着 OAuth 密钥，或者能改防火墙和审批规则，收件箱就等于直接暴露给了远程指令。

Muse 公开了目前最细的一套操作系统级拆分做法 [2]。它的执行框架叫 `Hatch`，如果直接用 VM 的 root 权限跑，被劫持后就能顺手读磁盘凭据、关掉安全服务。Meta 在单台用户 VM 内部再切了一刀：用 `systemd-nspawn` 把 `Hatch`、工作目录和工具脚本关进 `runtime cell` 容器；连接器执行（`privsep`）、真实密钥托管（`hatch-authd`）、动作与出口审批（`Sentinel`）、输入输出检查（`hatch-safety`）、PostgreSQL 和推理/遥测代理，全部作为独立 systemd 服务放在容器外的 VM 宿主侧。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.mobile.svg"><img loading="lazy" alt="Muse VM 容器内外组件划分" src="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.svg"></picture>

容器内安装依赖和管理文件仍需要 `root` 视图，Muse 靠 Linux User Namespace 把容器里的 `uid=0` 映射到外层的普通非特权 UID [8, 9]，同时剥离 `CAP_SYS_PTRACE`、`CAP_NET_ADMIN` 等内核能力位，禁掉 `io_uring` 这类高风险系统调用 [2]。容器内的工具进程就算被诱导跑了恶意脚本，也碰不到外层 `Sentinel` 的策略和 `hatch-authd` 的内存。

调用邮件、日历等内置连接器时，容器里的 CLI 只负责解析参数和打开自己有权读的本地文件，再经 Unix Domain Socket 发给外层的 `privsep` worker。外层不采信请求体里自报的身份，直接走内核的 `SO_PEERCRED` 读取对端真实的 `PID / UID / GID`，走 `SCM_RIGHTS` 接过已打开的文件描述符 [2, 11]。容器内拿到的永远只是 `hatch-authd` 发放的替身令牌（Stub Token），请求过了 `Sentinel` 审批后，才由出口代理在流量发出前替换为真实 OAuth 密钥。浏览器走的是同一套路子：Chrome DevTools Protocol（CDP）放在容器外托管，浏览器子 Agent 只能读无障碍树快照和调受限操作接口，无法向网页注入任意 JavaScript [2]。

这里要分清三件不同层面的防护：租户间的独立 VM 防的是跨用户串数据；单台 VM 内的容器内外切分防的是模型越权篡改自己的规则；至于云服务商能不能读到 VM 内存，前两层都管不到，那要靠硬件级机密虚拟机（Confidential VM），Meta 在架构说明里也明确把它放在当前 Secure VM 之后的下一步规划中 [2]。

### 3.3 网络出口与审批时间差：白名单和 eBPF 各自的盲区

只靠域名白名单管不住外发泄密。Anthropic 在 2026 年 5 月的公开复盘里给过一个很直接的例子：白名单放行的合法域名自己就带上传 API，容器里的私有文件照样能被发进外部账号 [13]。域名白名单授予的是整座域名下所有接口的可达性，出事时往往得核对请求方法、目标账号和数据来源。

Muse 在网络出口上加了 **Tainted Egress** [2, 14]：用 Linux eBPF 和 LSM 钩子盯住进程有没有读过用户私密文件；只要读过，内核就给该进程打上污点标记，并顺着子进程、管道和共享内存往下传。带标记的进程一旦尝试发网络请求，自动放行规则立刻失效，强制转交 `Sentinel` 等用户确认。

这套内核污点追踪能防住“进程偷读文件再直接 `curl` 出去”的直球外泄，但有两处天然盲区。内核盯的是操作系统层面的进程数据流，盯不住绕过模型上下文的语义转述：模型先在某个读取动作里看到私密数字，下一轮换种说法拼进另一个无关工具的参数里，内核很难把两次独立调用判成同一条污点链。另一个问题是污点过度扩散：标记一旦沿着常驻进程或共享通道传开，后面几乎所有外发请求都弹人工审批，用户很快会点到麻木，人工确认就形同虚设。

另一个容易漏掉的口子在审批和上传之间的时间差。哪怕外层服务通过 `SCM_RIGHTS` 接住了待发附件的文件描述符，文件描述符锁的是文件对象（inode），锁不住审批那一刻的字节内容。如果用户在确认界面看完 `report.pdf` 点了同意，在真正上传前的瞬间，容器内另一个进程把文件内容改写了，发出去的就是掉包后的版本（TOCTOU 竞态）。要堵住这个时间差，审批记录必须直接绑定不可变的内容哈希，不能只绑文件路径：发起审批前就把附件固化为只读快照，或者用 Linux `memfd_create` 配合 `F_ADD_SEALS` 锁死写操作 [12]，真正发请求前再核对一次目标账号、参数和摘要。

### 3.4 Dots：只读主动研究，以及连上本地电脑后的另一类风险

Dots 没有披露底层进程和容器的隔离方式，公开的是应用权限与审查层的做法 [3–6]。云电脑、本地电脑、云浏览器、网络访问和密码管理器分别独立开关；具体动作同时受应用权限、`Custom Rules` 和 `Auto-review` 约束（比如发邮件前自动审查会检查收件人与正文），且核心安全检查不受用户自定义规则绕过；网站密码由宿主侧填充，不暴露给模型上下文。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.mobile.svg"><img loading="lazy" alt="Dots 云电脑、连接器与可选本地电脑" src="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.svg"></picture>

对应到第 2 章说的主动触发注入风险，Dots 在 `Proactive Research` 上划了一道硬红线：后台主动研究**只能使用只读连接器信息**，禁止发消息、禁止改插件数据、禁止操控浏览器和电脑；凡是涉及外部写操作，必须回到用户明确下达的任务流里再过规则和审查 [3, 6]。

不过，一旦用户在桌面端开启了本地电脑授权，Dots 面对的风险模型就和 Muse 拉开了代差。Muse 尽量把所有模型动作锁在云端 Linux 容器与外置代理之间，即便模型被劫持，破坏范围先被云端宿主兜住；Dots 连上用户本地电脑后，云端任务直接触达的是装满个人长期登录态、SSH 密钥、未隔离文档和本机浏览器的个人操作系统。此时防线主要押在应用级权限开关和自动审查上，破坏半径完全不同。

---

## 4. 跨天跨月活下去的三笔脏账

### 4.1 无幂等外部写操作的崩溃恢复

本地数据库的状态变更可以包进单个事务，要么全成、要么回滚；但 Personal Agent 调第三方接口发邮件、改日程、填网页表单，远端服务不在本地事务里。

整个崩溃恢复里最棘手的窗口只有一个：Worker 先把本地动作落盘记成“已提交”，把请求发了出去，远端也确实执行成功了，但 Worker 在收到响应、把本地标成“已完成”之前进程挂了。LangGraph 的 `interrupt()` 恢复时会重跑中断节点，Temporal 重放事件历史后也可能重新调度 Activity [10, 15]。新 Worker 接手时，本地只写着“已提交”，本地数据库的代次校验拦不住第三方接口重复执行。

这时候能不能自动重试，完全不取决于本地调度器写得多严谨，只取决于外部服务给不给接口能力：

- **支持服务端幂等键**（如 Stripe API [16]）：重试时复用首次落盘就固定下来的动作 ID，远端识别重复键后直接返回首次结果。
- **支持按业务单号可靠反查**：恢复前先查远端记录，确认已生效且参数一致后再在本地补记完成；但查不到也可能是下游延迟可见，不能直接当成失败就重发。
- **既无幂等键，也无可靠反查**（普通发信、网页表单提交和绝大多数浏览器点击都落在这类）：**绝不能自动重发**，必须把任务停在 `UNKNOWN` 状态，等人工确认后再继续。

只要外部世界不提供幂等和反查，“崩溃后 100% 自动续跑”和“绝不重复发邮件或重复下单”就不可兼得。

### 4.2 记忆攒了几个月之后：新旧冲突与删除残留

Personal Agent 一跑就是几个月，醒来几百次，不可能把所有原始事件全塞进每次对话。Muse 允许用户查看、编辑和删除工作空间里的 Memory 文件；Dots 会从 ChatGPT Memory 继承初始上下文并持续攒 Dot Memory，同时官方文档明确说明，**断开某个插件连接不会自动删掉此前已经形成的记忆** [2, 4]。

时间一拉长，长期记忆会冒出两笔麻烦账。一笔是**偏好打架与事实过期**：两个月前用户说“出差尽量订上午航班”，上周改口说“最近早起困难，改订下午”；或者旧项目已经取消，旧摘要里还写着“每周五自动催进度”。如果记忆只做追加不做覆盖和时效衰减，模型每次醒来都会被互相打架的历史指令扯着走。长期记忆必须把“稳定偏好”和“有时效的项目状态”分开管，记录来源与更新时间，新事实写入时显式覆盖或标记旧条目失效，不能全靠向量相似度把几段互相矛盾的旧文本一起塞进上下文。

另一笔是**删除和撤权后的派生残留**。用户删掉一封敏感邮件或某条私密偏好时，原始记录往往已经流进了全文索引、向量条目、历史摘要、已拼好的 Prompt 和推理缓存。只删源记录不够，旧摘要和缓存块照样会在下次生成时把已删内容带出来。实际系统需要给可见权限挂一个单调递增的版本号：删除或撤权时先同步递增版本号，读取派生摘要和复用缓存前先核对版本，让旧代次结果立刻逻辑不可见，后台再异步清物理副本。

### 4.3 长休眠和隐私数据对 KV Cache 与 RL 训练的冲击

任务周期拉长到跨天跨月，推理缓存和强化学习数据管道跟着变了样。

在推理侧，一次长上下文任务的 KV Cache 动辄吃掉数 GiB GPU 显存，任务等审批或等定时唤醒一睡几小时，把 KV 一直按在 HBM 里会直接拖垮在线并发。工程上通常按等待时长分层：几秒内的短工具调用留在 HBM 或下沉到 Host 内存，分钟到小时级的等待通过 [SGLang HiCache](/posts/sglang-hicache/) 这类分层机制异步写到 L3 存储池再腾出显存，或者直接淘汰。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.mobile.svg"><img loading="lazy" alt="长任务中任务记录、执行进程与 KV Cache 的不同寿命" src="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.svg"></picture>

但 Personal Agent 和固定前缀的多轮对话有个要命的差别：**存下来的旧 KV 未必值得搬回来**。vLLM 这类块级哈希链前缀缓存要求前面连续块的 Token 完全一致，并用 `cache_salt` 隔开不同租户 [17]。Personal Agent 睡了一夜醒来，前面拼进去的动态 Memory、近期日程摘要或工具列表经常已经改了几行，改动位置之后的块全数失效，只能命中开头没动的那段。算上模型权重、量化格式、TP 切分、当前权限版本号的核对，以及从远端读回再加载进显存的排队与搬运开销，前缀变动大时直接重算 Prefill 往往更快。

在训练侧，Muse 披露交互与工具轨迹清理 PII 后可用于模型训练（用户可退出），Dots 个人版由模型改进开关控制训练用途，主动研究及笔记默认不直接用于训练 [2, 6]。结合 [Search-R1 训练笔记](/posts/search-r1-notes/) 和 veRL Agent Loop 的实现 [18]，产品里的活动日志不能直接当 RL 样本用。工具返回的网页正文、Shell 输出和用户审批信号必须用 `response_mask`（对应 Search-R1 的 `info_mask`）从策略梯度里盖掉；并发子 Agent 的日志也不能按时间戳硬拼成单条线性序列，否则会造出“子 Agent B 在做决定前已经看到子 Agent A 中间输出”的假因果。

更棘手的问题出在 PII 脱敏上。脱敏脚本把上下文里的真实姓名、邮箱和手机号替换成占位符后，前文条件上下文已经变了；如果继续拿脱敏前线上采样记下来的旧 `logprob` 去算 PPO 重要性采样比率，条件分布错配会直接把梯度估偏。工程上要么在受控环境内基于原始 Token 序列处理，要么对脱敏后的新序列重新前向计算参考分布，要么退回到 τ-bench 这类按最终状态验结果的模拟环境里重新采样 [19]。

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
11. [unix(7) — SO_PEERCRED and SCM_RIGHTS](https://man7.org/linux/man-pages/man7/unix.7.html)
12. [memfd_create(2) — File Sealing](https://man7.org/linux/man-pages/man2/memfd_create.2.html)
13. [Anthropic — How we contain Claude across products](https://www.anthropic.com/engineering/how-we-contain-claude)（2026-05-25）
14. [Linux Kernel — LSM BPF Programs](https://docs.kernel.org/bpf/prog_lsm.html)
15. [LangGraph — Interrupts and Checkpointing](https://docs.langchain.com/oss/python/langgraph/interrupts)
16. [Stripe API — Idempotent Requests](https://docs.stripe.com/api/idempotent_requests)
17. [vLLM — Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)
18. [veRL — Agent Loop Documentation](https://verl.readthedocs.io/en/latest/advance/agent_loop.html)
19. [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://arxiv.org/abs/2406.12045)
