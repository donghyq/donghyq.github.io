---
title: "Personal Agent 架构解析：Muse 与 OpenAI Dots"
date: 2026-10-20 12:00:00 +0800
categories: [LLM Infra, Agent]
tags: [personal-agent, agent-runtime, cloud-computer, durable-execution, memory, security, kv-cache, agentic-rl]
description: "对比 Meta Muse 与 OpenAI Dots，拆解 Personal Agent 的主动触发、执行环境隔离，以及跨月运行下的状态与缓存问题。"
redirect_from:
  - /posts/muse-architecture/
toc: true
---

## 太长不看（TL;DR）

2026 年 9 月，Meta 发布 Muse，OpenAI 推出基于 GPT-6 Astra 的 Dots [1, 3]。两款产品均未开源：Muse 披露了单用户 VM 内的容器与进程实现 [1, 2]，Dots 公开了云电脑、本地设备授权与审批规则的产品设计 [3–6]。下文围绕 Personal Agent 独有的主动触发、执行载体和长周期约束展开分析，产品未公开部分按通用系统原理推演。

1. **空闲休眠与主动触发存在直接冲突**。云电脑在空闲时必须挂起才能控制内存成本，但 VM 休眠后，内部 `crond` 会停止运行，外部 webhook 也无法投递，因此事件监听与定时触发必须放在 VM 之外的轻量常驻服务中。
2. **主动触发的核心难点在于把无效事件挡在模型之前**。面对收件箱和群聊每天几百条变动，系统需要依靠增量游标、去重防抖、Agent 自调度，以及无异常时的 `NO_OP` 静默退出，才能同时控制算力消耗和通知频率。
3. **无人值守唤醒放大了提示词注入的危害**。外部邮件可以直接唤醒后台任务，Muse 通过容器内外拆分进程、外置密钥和 eBPF 污点追踪收窄风险，Dots 则将后台主动研究限制在只读连接器上。
4. **跨月运行绕不开三类长期问题**：外部写操作缺少幂等和查询能力时，崩溃恢复只能停在 `UNKNOWN` 等待人工确认；长期记忆会积累偏好冲突和删除残留；动态记忆改动会打断旧 KV 缓存复用，隐私脱敏则会破坏 RL 训练中的旧 `logprob`。

| 对比项 | Anthropic Managed Agents | Meta Muse（2026.09） | OpenAI Dots（2026.09） |
|---|---|---|---|
| **执行环境** | `session` / `harness` / `sandbox` 拆成独立接口，按需拉起沙箱 [7] | 每用户一台独立 Linux VM，含 Chromium、工作空间与 PostgreSQL [1, 2] | 每个 dot 一台云电脑与云浏览器，桌面端可再授权连用户本地电脑 [3–5] |
| **主动触发能力** | 由调用方自行编排事件与恢复 | VM 内 cron、后台任务、多子 Agent [1, 2] | `Scheduled`、`Proactive Research`、跨端（ChatGPT/Slack/Teams/Mobile）续跑 [3, 4] |
| **密钥与权限控制** | 按会话隔离沙箱 | `Hatch` 在 `runtime cell` 内；`hatch-authd`、`privsep`、`Sentinel` 在外 [2] | 云电脑、本地电脑、云浏览器、密码管理器分项授权；Custom Rules + Auto-review [4–6] |
| **后台自动动作限制** | 取决于外部编排 | 读过私密文件的进程标 `Tainted`，外发强制转 `Sentinel` 确认 [2] | `Proactive Research` 仅限只读连接器，禁发消息与控浏览器/电脑 [3, 6] |
| **官方公开深度** | 披露接口拆分与 TTFT 收益 | 披露 VM 内组件、Linux 命名空间与 IPC 路径 | 仅披露产品机制与权限规则，未披露底层虚拟化与调度 |

---

## 1. Coding Agent 与 Personal Agent 的环境差异

普通对话助手的生命周期最简单：用户发起请求，服务端组装上下文、调用模型和工具并流式返回，连接关闭后临时沙箱即可回收。

即使把执行时间拉长到几十分钟，Coding Agent 所处的环境依然相对封闭。代码改动出错可以通过 `git reset` 回退，结果对错有编译器和单元测试提供客观反馈，工具操作基本限定在代码仓库内，而且多数任务依然由用户发起、跑完一轮后等待人工确认 diff。

换成 Personal Agent，这些前提不再成立。以两个典型需求为例：“每天早上九点检查项目邮件，如果客户修改了交付日期就核对下周日程并起草回复等待确认”；或者“刚发出催款邮件，如果 48 小时对方未回复，两天后提醒我并准备跟进草稿”。

这类任务会在用户离开页面后自行触发，执行状态必须脱离单次网络连接持久存在。更重要的是，它操作的是不可回滚的外部系统：邮件发出后无法撤回，日程修改会立即同步到参会人日历，网页表单提交后会生成真实业务记录。

与此同时，用户本人也在正常使用同一个邮箱、日历和聊天工具。后台任务昨天记录的“周四下午空闲”，今天上午可能已被用户手动安排了会议；任务起草好邮件等待审批时，用户可能已经在手机端手动回复过。后台系统始终处于与用户并发修改同一外部状态的处境中。

另一方面，跨月的工作上下文必须长期保留。上周生成的月报脚本、安装的 CLI 依赖、云浏览器登录态，以及长期积累的个人偏好和项目事实，下次唤醒时都需要继续使用；但单次任务中从陌生网页或邮件读取的内容，绝不能扩散到后续任务的权限范围里。这些约束叠加起来，使 Personal Agent 的工程重点落在休眠唤醒、权限隔离和长期状态维护上。

---

## 2. 主动触发架构：外部监听、唤醒方式与防噪门控

### 2.1 休眠 VM 与外部常驻监听层

像 Muse 那样为每位用户分配一台独立 Linux VM，并在 VM 内安装 Chromium、工作目录和 PostgreSQL [1, 2]，很快会遇到空闲成本与主动唤醒的冲突。

假设 10 万个注册用户中，任意一分钟处于活跃状态的任务只有 2,000 个。如果为了等待次日九点的定时任务或每天几封新邮件，让 10 万台带浏览器和数据库的 Linux VM 持续保持运行，空闲内存与宿主机调度开销会随注册用户数线性增长，单用户成本难以控制。

但只要把空闲 VM 挂起到磁盘，运行在 VM 内部的 `crond` 进程就会停止，邮箱或 Slack 发来的外部 webhook 也无法投递到已休眠的虚拟网卡。另一个容易忽略的问题是凭据过期：外部连接器的 OAuth `access_token` 通常一两小时失效，若 VM 连续休眠数天未唤醒，连 `refresh_token` 都可能因长期未轮换而过期，导致下次定时唤醒时鉴权失败。

因此，无论执行环境采用休眠 VM 还是按需容器，系统都需要将**常驻监听层**抽离到用户计算环境之外。定时调度、连接器 webhook 入口、低频轮询、OAuth 令牌后台续期，以及待审批任务的唤醒条件，统一交由共享的多租户轻量服务维护。空闲时用户 VM 挂起落盘，仅占用冷存储；只有监听层确认存在待处理事件，才唤醒 VM 或拉起容器，注入增量事件执行完当前步骤，进入下一轮等待后再次释放计算进程。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-01-proactive-trigger.mobile.svg"><img loading="lazy" alt="Personal Agent 外部常驻监听层与休眠 VM 按需唤醒路径" src="/assets/img/posts/personal-agent-runtime/fig-01-proactive-trigger.svg"></picture>

Muse 公开说明 VM 内部运行有 cron 与 PostgreSQL [1, 2]，Dots 公开了每 dot 独立云电脑及定时/主动研究能力，两者均未披露休眠镜像的唤醒耗时和外部触发层拆分方式 [3, 4]。但外部监听层的资源占用与休眠 VM 的恢复延迟，直接决定了这套架构在 C 端大规模部署时的边际成本。

### 2.2 四类触发与外部接入限制

监听层需要处理四类触发来源，每类都有各自的适用条件与工程限制。

**固定定时（Cron / Scheduled）** 实现最直接，适合早报、周报和固定巡检，Muse 的 VM 内 cron 与 Dots 的 `Scheduled` 均属此类 [1, 3]。它的局限在于周期难以兼顾：间隔过短会产生大量无效空跑，间隔过长则无法及时响应突发事件。

**外部推送（Webhook 或长连接）** 的响应延迟最低，Slack、GitHub 及部分企业邮箱支持事件变更后即时回调。但在个人场景下，大量 C 端应用不向第三方开放 webhook，或将推送接口限定在企业版套餐内；航班页、账单页等常见网站甚至没有标准 API。

**自适应轮询（Adaptive Polling）** 因此不可避免。面对缺乏推送能力的数据源，外部监听层只能按动态间隔拉取增量：白天活跃时段缩短间隔，夜间自动拉长，连续多次无变更则指数退避。规模扩大后，轮询调度还必须严格控制对上游服务的请求频次，避免多用户后台巡检触发平台限流。

**Agent 自调度（Self-Scheduling）** 补足了静态定时器的短板。许多跟进节点无法由用户预先设定周期：例如 Agent 发出询价或催款邮件后，在本轮执行结束前向监听层注册一条“48 小时后检查是否收到回复”的一次性检查点；若对方 3 小时后即回复邮件，外部事件会提前唤醒任务，并顺带取消这条 48 小时定时器。唤醒逻辑由此从静态闹钟转变为随任务状态动态生成。

### 2.3 将无效唤醒挡在模型之前

触发通路建好后，系统紧接着会遇到噪声与成本问题。一个工作邮箱加上几个活跃 Slack 频道，每天产生数百条消息变动。如果每次变动都唤醒云电脑、将数万 token 的记忆和工作文件送入主力模型，算力成本和通知打扰都会迅速失控。

监听层需要在模型调用前加设多层过滤。首先是**增量游标（Watermark）与事件去重**：定时器与外部 webhook 通常只保证至少一次投递，网络重试容易导致同一事件重复到达；轮询拉回的列表也包含此前已处理过的条目。监听层必须为每个数据源维护消费游标（如邮箱 `historyId`、消息时间戳或文档版本号）及事件去重键，防止 Agent 每次唤醒都对同一封旧邮件重复汇总。

通过去重后，新事件应先经过**规则过滤与防抖合并**：先按发件人、频道和关键词筛掉无关消息；同一个讨论串在几分钟内连续出现多条回复时，按防抖窗口合并成单次批次事件；需要语义判断事件紧急程度时，优先由小模型或轻量分类器完成初筛，达到阈值后再唤醒云电脑和主力模型。

即便执行环境被唤醒，运行时协议也应将 **`NO_OP`（静默退出）** 设为标准返回状态。许多定时巡检读完增量信息后并无异常，如果每次空跑都将“今日检查无异常”写入主对话历史，运行数月后主上下文就会被大量无效记录填满。合理的做法是允许任务静默结束，仅推进游标而不发送通知、也不写入主对话流；同时设置主动通知的冷却窗口，低优先级信息汇总为早晚摘要，仅对会议改期、航班取消等高优先级变更即时推送。

当同一任务的定时检查点与外部回调并发到达，或旧 Worker 因网络卡顿超时而被新 Worker 接管时，状态提交必须携带单调递增的执行代次（generation）做条件更新，由存储层拒收旧代次的晚到写回；Temporal 等持久工作流引擎也是依托外置事件历史将等待状态与 Worker 进程寿命解耦 [10]。并发派生多个子 Agent 时，浏览器实例数、token 预算和外部 API 频次都应绑定在根任务上统一计量，避免单次后台任务扇出过多请求导致限流。

### 2.4 真人并发修改与画面接管

离线批处理作业执行期间，外部输入通常保持静态；Personal Agent 在后台等待的数小时内，用户本人仍在正常回复邮件、调整日程和编辑文档。

OpenAI Dots 将用户从 ChatGPT、Slack、Teams 和移动端向同一个 dot 发出的任务与变更指令汇聚在 `In progress`、`Scheduled`、`Completed` 视图中；云浏览器遇到二次验证或敏感页面时，支持用户点击 `Take over` 接管画面，完成登录后再将控制权交还 [3, 4]。

这意味着后台任务不能按静态流程单向执行到底。每次从休眠唤醒或在执行外部写操作前，系统需要先检查是否有来自其他终端的新指令需要并入当前任务，并重新拉取目标对象的最新外部状态，确认邮件尚未被用户手动回复、日程未被手动更改后再继续执行。

---

## 3. 执行载体与权限控制：Muse 与 Dots 的两种设计

### 3.1 按需拆沙箱与持久云电脑的取舍

面对跨天休眠与长期文件留存的需求，现有实现分化出两种资源组织方式。

Anthropic 在 Managed Agents 中将执行结构拆开，把 `session`（外置事件记录）、`harness`（执行循环）和 `sandbox`（沙箱环境）分离为独立接口，仅在模型需要执行命令时临时创建沙箱。官方披露，改为按需创建执行环境后，中位首字延迟（TTFT）降低约 60%，P95 降低 90% 以上 [7]。这种设计优先压缩冷启动延迟与空闲计算开销。

Meta Muse 和 OpenAI Dots 则选择了**持久云电脑**。Personal Agent 需要反复使用同一工作目录、自建 CLI 工具、已安装依赖以及云浏览器登录态，遇到缺乏 API 的应用还必须通过浏览器和 Shell 操作。如果每次定时唤醒都从空白容器重新安装环境并重新登录，任务连贯性难以维持。

两家产品的形态略有差异：Muse 为每位用户分配独立 Linux VM，内置 Chromium、编译工具链、工作目录和本地 PostgreSQL，大模型推理与遥测经受控代理访问远端 GPU 集群 [1, 2]；Dots 为每个 dot 提供独立云电脑和云浏览器，网站登录态与用户本机浏览器隔离，并允许用户在桌面端显式授权后向本地电脑派发任务或委派给 Codex [3–5]。

### 3.2 Muse：VM 内将模型隔离在容器内，密钥与审批留在容器外

开启主动触发后，提示词注入的风险显著升高。普通对话中被注入通常只影响文本回复，但在无人值守的后台任务中，一封陌生邮件即可触发 Agent 唤醒。如果执行工具的进程直接持有 OAuth 密钥，或具备修改防火墙和审批规则的权限，收件箱就会演变为远程执行入口。

Muse 公开了目前最细致的操作系统级进程拆分方案 [2]。其执行框架为 `Hatch`，若让 `Hatch` 直接以 VM 的 root 权限运行，进程被劫持后就能读取磁盘凭据并绕过安全检查。Meta 在单台用户 VM 内使用 `systemd-nspawn` 将 `Hatch`、工作目录和工具脚本限制在 `runtime cell` 容器内；连接器执行（`privsep`）、真实密钥保管（`hatch-authd`）、动作与出口审批（`Sentinel`）、安全检查（`hatch-safety`）、PostgreSQL 及推理/遥测代理，均作为独立 systemd 服务运行在容器外的 VM 宿主侧。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.mobile.svg"><img loading="lazy" alt="Muse VM 容器内外组件划分" src="/assets/img/posts/personal-agent-runtime/fig-02-muse-vm.svg"></picture>

容器内安装依赖与管理文件仍需要 `root` 视图，Muse 通过 Linux User Namespace 将容器内的 `uid=0` 映射到宿主侧的普通非特权 UID [8, 9]，同时剥离 `CAP_SYS_PTRACE`、`CAP_NET_ADMIN` 等能力位并禁用 `io_uring` 等高风险系统调用 [2]。即使容器内进程执行了恶意命令，也无法修改外层 `Sentinel` 策略或读取 `hatch-authd` 内存。

调用内置连接器时，容器内 CLI 仅负责解析参数与打开调用方有权读取的本地文件，再经 Unix Domain Socket 请求容器外的 `privsep` worker。外层不信任请求体自报的身份，直接通过内核 `SO_PEERCRED` 获取对端真实 `PID / UID / GID`，通过 `SCM_RIGHTS` 接收已打开的文件描述符 [2, 11]。容器内代码只接触 `hatch-authd` 发放的替身令牌（Stub Token），请求经 `Sentinel` 批准后，才由出口代理在发出前替换为真实 OAuth 密钥。浏览器采用类似隔离：Chrome DevTools Protocol（CDP）托管在容器外，浏览器子 Agent 只能读取无障碍树快照并调用受限动作，不能执行任意页面 JavaScript [2]。

这里需要区分三层防护对象：不同用户间的独立 VM 防止跨租户数据访问；单台 VM 内的容器内外拆分防止模型越权修改自身规则；云服务商能否读取 VM 内存则取决于硬件级机密虚拟机（Confidential VM），Meta 在架构说明中也将其列为当前 Secure VM 之后的后续方向 [2]。

### 3.3 网络出口与审批时间差：白名单和 eBPF 的局限

单纯依赖域名白名单无法阻断数据外泄。Anthropic 在 2026 年 5 月的安全复盘中记录过具体案例：白名单内放行的合法域名同时提供文件上传接口，容器内的私有文件借此被提交到了外部账户 [13]。域名白名单开放的是域名下的全部接口可达性，出口控制仍需校验请求方法、目标账户与数据来源。

Muse 在网络出口引入了 **Tainted Egress** [2, 14]：利用 Linux eBPF 与 LSM 钩子追踪进程是否读取过用户私密文件，一旦读取即标记为污点进程，并将标记沿子进程、管道与共享内存传播。带标记进程发起外发请求时，自动放行规则失效，强制转交 `Sentinel` 由用户确认。

内核级污点追踪能够拦截进程直接读取私密文件再对外发送的泄露，但存在两处固有局限。一方面，内核只能观测操作系统层的进程数据流，难以追踪经由模型上下文完成的语义转述：模型在上一轮读取了敏感数值，下一轮换一种表述拼入另一个无关工具的参数中，内核未必能将两次独立调用关联为同一污点链。另一方面，若污点沿常驻进程或共享通道过度扩散，后续几乎所有外发请求都会弹出确认窗口，用户产生审批疲劳后，人工防线便会形同虚设。

审批与实际发送之间的时间差同样需要封堵。即使外层服务经 `SCM_RIGHTS` 接收了待发附件的文件描述符，文件描述符锁定的只是文件对象（inode），并不能锁定审批时刻的文件字节内容。如果用户在审批界面确认发送 `report.pdf` 之后、上传执行之前，容器内另一进程改写了该文件，最终发出的就是被篡改的版本（TOCTOU 竞态）。因此，审批记录必须绑定不可变的内容哈希，不能仅绑定文件路径：审批前应将附件固化为只读快照，或借助 Linux `memfd_create` 配合 `F_ADD_SEALS` 施加写封印 [12]，派发前再次校验目标账户、参数与内容摘要。

### 3.4 Dots：只读主动研究与本地电脑授权风险

Dots 未披露底层进程与容器实现，公开的控制机制集中在应用权限与操作审查层 [3–6]。云电脑、本地电脑、云浏览器、网络访问和密码管理器分别设有独立授权开关；具体操作同时受应用权限、`Custom Rules` 与 `Auto-review` 约束（例如发邮件前自动审查会校验收件人与内容），核心安全检查不会被用户自定义规则覆盖；网站密码由宿主侧安全填充，不进入模型上下文。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.mobile.svg"><img loading="lazy" alt="Dots 云电脑、连接器与可选本地电脑" src="/assets/img/posts/personal-agent-runtime/fig-03-dots-computer.svg"></picture>

针对无人值守触发带来的注入风险，Dots 对 `Proactive Research` 设定了明确的只读限制：后台主动研究**仅可使用只读连接器信息**，不能发送消息、修改插件数据或操控浏览器与电脑；外部写操作必须来自用户明确下达的任务，并经过规则和自动审查 [3, 6]。

但当用户在桌面端开启本地电脑授权后，Dots 承担的风险模型与 Muse 明显不同。Muse 将模型执行尽量收束在云端 Linux 容器与受控代理内，模型异常时影响范围先受云端宿主约束；Dots 连接用户本地电脑后，云端任务直接触达的是存有个人长期登录态、SSH 密钥、未隔离文件与本机浏览器的宿主机环境，此时防线更多依赖应用级权限与自动审查，潜在影响范围远大于云端沙箱。

---

## 4. 长周期运行下的三个工程问题

### 4.1 无幂等外部写操作的崩溃恢复

本地数据库的状态更新可以封装在单事务中原子提交或回滚，但 Personal Agent 调用第三方接口发邮件、改日程、提交网页表单时，外部服务不在本地事务覆盖范围内。

故障恢复中最难处理的窗口只有一个：Worker 已将本地状态落盘记为“已提交”并发出请求，远端服务也已完成执行，但 Worker 在收到响应并将本地标记为“已完成”前崩溃。LangGraph 的 `interrupt()` 恢复时会重跑中断节点，Temporal 重放事件历史后也可能重新调度 Activity [10, 15]。新 Worker 接手时，本地记录停留在“已提交”，本地数据库的代次校验无法阻止第三方服务重复执行。

恢复阶段能否自动重试，取决于外部服务提供的接口能力：

- **支持服务端幂等键**（如 Stripe API [16]）：重试时复用首次落盘时生成的稳定动作 ID，远端识别重复键后直接返回首次执行结果。
- **支持按业务单号可靠反查**：恢复前先查询远端记录，确认已生效且参数一致后再在本地补记完成；需要注意查询不到也可能源于下游延迟可见，不能直接推定原操作失败而立即重发。
- **既无幂等键，也无可靠反查**（普通邮件发送、网页表单提交和绝大多数浏览器点击都属此类）：**不能自动重发**，状态机必须停在 `UNKNOWN` 状态，等待人工核对后再决定后续动作。

只要外部接口既不提供幂等去重、也无法可靠查询结果，“崩溃后全自动续跑”与“绝不重复执行外部操作”在逻辑上就不可兼得。

### 4.2 长期记忆的新旧冲突与删除残留

Personal Agent 连续运行数月、经历数百次唤醒后，无法将全部原始记录直接塞入每次对话。Muse 允许用户查看、编辑和删除工作空间内的 Memory 文件；Dots 会继承 ChatGPT Memory 并在日常任务中持续积累 Dot Memory，同时官方文档注明，**断开插件连接不会自动删除此前已形成的记忆** [2, 4]。

时间拉长后，长期记忆会暴露两个典型问题。一是**偏好冲突与事实过期**：用户两个月前偏好“出差订上午航班”，上周改为“尽量订下午”；或者旧项目已终止，旧摘要中仍保留“每周五跟进”。如果记忆只做追加而不处理覆盖与失效，模型在唤醒后会同时收到互相矛盾的历史指令。因此长期记忆需要区分“稳定偏好”与“带时效的项目状态”，记录来源与更新时间，新事实写入时显式覆盖或标记旧条目失效，不能仅靠向量相似度将多段冲突文本一并拼入上下文。

二是**删除与撤权后的派生残留**。用户删除一封敏感邮件或某条私密记忆时，原文往往已经衍生出全文索引、向量条目、历史摘要、已拼装的 Prompt 以及推理缓存。仅删除源记录无法阻止已删内容通过旧摘要或缓存重新出现。工程上通常在权威状态中维护单调递增的可见性版本号：删除或撤权时同步递增版本号，读取派生摘要与复用缓存前核对版本，使旧代次派生对象立即在逻辑上失效，后台再异步回收物理副本。

### 4.3 长休眠与隐私脱敏对 KV Cache 和 RL 训练的影响

跨天休眠与高度私密的数据形态，同时改变了推理缓存复用和强化学习样本构造的边界条件。

推理侧方面，单个长上下文任务的 KV Cache 通常占用数 GiB 显存；若任务在审批等待或休眠期间持续占用 GPU HBM，在线并发容量会迅速受限。常规做法是按等待时长分层管理：数秒级的短工具调用留在 HBM 或下沉至 Host 内存，分钟至小时级的等待通过 [SGLang HiCache](/posts/sglang-hicache/) 这类分层缓存异步写入 L3 存储池并释放显存，或直接淘汰。

<picture class="architecture-figure"><source media="(max-width: 680px)" srcset="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.mobile.svg"><img loading="lazy" alt="长任务中任务记录、执行进程与 KV Cache 的不同寿命" src="/assets/img/posts/personal-agent-runtime/fig-08-kv-lifecycle.svg"></picture>

但与前缀基本固定的多轮对话不同，Personal Agent 保存下来的旧 KV 恢复时未必划算。vLLM 等基于块级哈希链的 Prefix Caching 要求连续前缀块的 Token 序列完全一致，并通过 `cache_salt` 隔离不同租户 [17]。Personal Agent 跨夜唤醒后，前置注入的动态 Memory、近期日程摘要或工具列表经常已发生变化，修改位置之后的缓存块全部失效，只能命中开头未变动的部分。综合权限版本号校验、远端读取排队与 H2D 搬运延迟，前缀改动较大时直接重算 Prefill 往往更快。

训练侧方面，Muse 说明交互与工具轨迹经 PII 清理后可用于模型训练（支持用户退出），Dots 个人版受模型改进开关控制，主动研究及笔记默认不直接用于训练 [2, 6]。结合 [Search-R1 训练笔记](/posts/search-r1-notes/) 与 veRL Agent Loop 的设计 [18]，线上活动日志不能直接作为 RL 样本使用：工具返回的网页正文、Shell 输出和用户审批信号必须通过 `response_mask`（对应 Search-R1 的 `info_mask`）从策略梯度中屏蔽；并发子 Agent 的日志也不能按时间戳直接拼接成单条线性序列，否则会引入“子 Agent B 在决策前已观察到子 Agent A 中间输出”的伪因果关系。

更关键的约束在于 PII 脱敏。脱敏流程将上下文中的真实姓名、邮箱与手机号替换为占位符后，前文条件上下文已经发生改变；若继续用脱敏后的文本搭配脱敏前线上采样记录的旧 `logprob` 计算 PPO 重要性采样比率，条件分布错配会直接导致梯度估计失真。工程上要么在受控环境内基于原始 Token 序列完成校验，要么对脱敏后的新序列重新前向计算参考分布，要么在 τ-bench 这类按最终状态评测的模拟环境中重新采样 [19]。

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
