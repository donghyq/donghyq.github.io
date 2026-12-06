---
layout: post
title: "Mooncake 全链路拆解：一次 PD 分离请求从 Proxy 到 Decode 走过了什么"
date: 2026-12-06 10:00:00 +0800
categories: [LLM Infra, Mooncake]
tags: [mooncake, pd-disaggregation, kv-cache, transfer-engine, rdma, mooncake-store, conductor, vllm]
description: "照着 Mooncake 仓库源码把一次 PD 分离推理请求从头到尾走一遍：Proxy 怎么编排 P/D、vLLM connector 的 scheduler/worker 两半各干什么、ZMQ 旁路为什么必须存在、Transfer Engine 怎么把一次 batch 切成 slice 并选 transport、Store 的 Put 与淘汰和 HA 各自管什么、KV 事件怎么回流到 Conductor，以及这条链路上目前还没接上的那一环。"
toc: true
---

## 太长不看（TL;DR）

Mooncake 不是推理引擎，是引擎旁边的**KV 搬运与缓存层**。一次 PD 分离请求里，它只做两件事：把 Prefill 算出来的 KV 字节搬到 Decode 的显存里（数据面），以及把「这段 prefix 在谁那里」告诉路由方（控制面）。下面按源码拆五部分：请求怎么编排、握手怎么发生、字节怎么搬、Store 怎么记账、控制面怎么回流。仓库口径给代码位置（文末有对照表）。

1. **这条链路上没有 Store**。`mooncake_connector_v1.py` 只 import `TransferEngine`，KV 是 RDMA 直写 Decode 的 GPU 显存，不经过 Store 的 put/get。Store 是另一条独立的缓存路径，两者只在 Conductor 的索引里汇合。
2. **握手走 ZMQ 旁路，数据走 RDMA 直写**。因为 vLLM 的 paged KV cache 是引擎私有的内存布局，Decode 必须把「我的显存基址 + 我要哪几个 block」告诉 Prefill，这个元数据交换走 ZMQ REQ/ROUTER，真正的字节走 Transfer Engine 的 `batch_transfer_sync_write`。
3. **`remote_port` 一词两义是这条链路最容易踩的坑**。`kv_transfer_params` 里的 `remote_port` 是 ZMQ side channel 端口，`MooncakeAgentMetadata` 里的 `remote_port` 是 Decode 的 Transfer Engine RPC 端口。混用会连错。
4. **传输不是 layer-wise 的**。三个 layer 钩子全是 no-op，Prefill 在请求 `FINISHED_LENGTH_CAPPED` 之后一次性把「所有层 × 所有连续 block 组」塞进一个 batch 提交。
5. **Transfer Engine 的核心是「选 transport + 切 slice + 忙轮询收完成」**。BatchID 就是 `BatchDesc*` 的裸指针；多协议段按 `hylink(5) > hip/maca/musa/shm(4) > cxl(3) > rdma(2) > tcp(1)` 选路，跨节点会跳过 GPU-IPC 类 buffer；RDMA 切片默认 64KB，worker 线程忙轮询 CQ 而不是靠 eventfd 唤醒。
6. **Store 的淘汰不是 LRU，是 lease 到期时间分桶**。`LeaseEvictionIndex` 按 lease deadline 排 age band，读只延长 lease 不改桶位；`Evictor` 强制 hard-pin 与未过期对象不可回收。
7. **Conductor 目前没接进这条链路**。Proxy 是 vLLM toy proxy 的拷贝，选 P/D 纯 round-robin；connector 自己也不发任何 KV 事件。要做 cache-aware 路由，得另外让 vLLM 开 `--kv-events-config` 并在 Conductor 侧注册。

---

**Part I — 全景**

1. [Mooncake 的系统边界](#ch1)
2. [一次请求的十个阶段](#ch2)
3. [控制面与数据面的分工](#ch3)

**Part II — 入口与编排**

4. [Proxy：PD 分离的编排器](#ch4)
5. [`kv_transfer_params` 的契约流转](#ch5)
6. [Connector 的两半：scheduler 与 worker](#ch6)

**Part III — 握手与地址**

7. [ZMQ side channel：为什么必须有旁路](#ch7)
8. [`MooncakeAgentMetadata`：Decode 交出的全部信息](#ch8)
9. [地址怎么拼：逐层 × 连续 block 组](#ch9)

**Part IV — 数据面**

10. [Transfer Engine 的对外契约](#ch10)
11. [submitTransfer 内部：BatchDesc、task、transport 分桶](#ch11)
12. [transport 怎么选：优先级表与同机门控](#ch12)
13. [RDMA 切片与完成收割](#ch13)

**Part V — 存储层**

14. [Store 的 Put：PutStart → 传输 → PutEnd](#ch14)
15. [副本、分配策略与 slice 上限](#ch15)
16. [淘汰：lease 分桶而非 LRU](#ch16)
17. [HA：Redis profile、WAIT/WAITAOF、OpLog 快照](#ch17)

**Part VI — 控制面回流与代价**

18. [KV 事件：谁发、什么线格式、Conductor 怎么收](#ch18)
19. [Conductor 的索引与查询入口](#ch19)
20. [失败模式清单](#ch20)
21. [新模块：TENT、store-rs、reshard](#ch21)

---

<a id="ch1"></a>
## 1. Mooncake 的系统边界

先把边界说清楚，否则容易把 Mooncake 读成推理框架。

| 组件 | 是什么 | 不是什么 |
|------|------|------|
| Transfer Engine (TE) | 注册内存 + 跨节点搬字节的传输层，支持 RDMA/TCP/NVLink/CXL/EFA 等 | 不管 KV 的语义，不知道 block 是什么 |
| Mooncake Store | 分布式 KV 对象存储，有 master 记账、副本、淘汰、HA | 不是这条 PD 链路的必经路径 |
| Conductor | 全局前缀索引服务，订阅 KV 事件，回答「这段 prefix 在谁的哪一层」 | 不存任何 KV 字节 |
| vLLM connector | 把 vLLM 的 paged KV cache 接到 TE 上 | 不做调度决策，只做元数据与搬运 |

仓库里还有 `mooncake-pg`（torch ProcessGroup 后端）、`mooncake-ep`（Expert Parallelism）、`mooncake-p2p-store`、`mooncake-rl`、`mooncake-reshard`、`mooncake-store-rs`。它们各自独立，不在一次 PD 推理请求的关键路径上。

<a id="ch2"></a>
## 2. 一次请求的十个阶段

```text
① Client ──POST /v1/chat/completions──▶ Proxy
② Proxy ──注入 kv_transfer_params, max_tokens=1──▶ Prefill
③ Prefill 算完，scheduler.request_finished
        └─ 回传 {do_remote_prefill, remote_host, remote_port, remote_request_id}
④ Proxy ──原样回填 kv_transfer_params, stream=True──▶ Decode
⑤ Decode scheduler.get_num_new_matched_tokens → (count, True)  声明异步拉取
⑥ Decode worker.start_load_kv → ZMQ REQ ──msgpack(MooncakeAgentMetadata)──▶ Prefill
⑦ Prefill 侧 ROUTER 收到 → _build_transfer_params（await ready、分组、拼地址）
⑧ Prefill ──batch_transfer_sync_write──▶ RDMA 直写 Decode 显存
⑨ Prefill 回 TRANS_DONE → Decode 标记 finished_recving → vLLM 开始 decode
⑩ （旁路）引擎/Store ──ZMQ PUB KV event──▶ Conductor ──query──▶ 路由方
```

关键的**两次 HTTP + 一次 ZMQ + 一次 RDMA**：HTTP 传的是「谁要什么」，ZMQ 传的是「往哪写」，RDMA 传的是字节本身。三者分工不能混。

<a id="ch3"></a>
## 3. 控制面与数据面的分工

```text
   ┌──────────────── 控制面（异步旁路，不阻塞请求）────────────────┐
   │  vLLM 引擎 ──KV event──▶ Conductor ──/query──▶ 路由方         │
   │  Store master ─KV event──▶  （前缀索引）        （选实例）      │
   └───────────────────────────────────────────────────────────────┘
                                    │
   Client ─▶ Proxy ─▶ Prefill ─KV─▶ Decode ─▶ Client
                       │              │
                       └── 数据面（同步）──┘
                          Transfer Engine (RDMA)
```

数据面是同步的：Decode 必须等 KV 落到位才能开始 decode。控制面是旁路的：事件晚到、丢事件、索引被容量淘汰，都只影响命中率，不影响正确性。这个「正确性只依赖数据面」的划分，是理解整个系统的前提。

---

<a id="ch4"></a>
## 4. Proxy：PD 分离的编排器

入口是 FastAPI，两个 endpoint：

```258:265:mooncake-wheel/mooncake/vllm_v1_proxy_server.py
@app.post("/v1/completions")
async def handle_completions(request: Request):
    return await _handle_completions("/completions", request)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    return await _handle_completions("/chat/completions", request)
```

主流程是「先 P 后 D」：

```213:245:mooncake-wheel/mooncake/vllm_v1_proxy_server.py
async def _handle_completions(api: str, request: Request):
    try:
        req_data = await request.json()
        request_id = str(uuid.uuid4())

        # Get the next prefill client in round-robin fashion
        prefill_client_info = get_next_client(request.app, "prefill")

        # Send request to prefill service
        response = await send_request_to_service(
            prefill_client_info, api, req_data, request_id
        )

        # Extract the needed fields
        response_json = response.json()
        await response.aclose()  # CRITICAL: Release connection back to pool
        kv_transfer_params = response_json.get("kv_transfer_params", {})
        if kv_transfer_params:
            req_data["kv_transfer_params"] = kv_transfer_params

        # Get the next decode client in round-robin fashion
        decode_client_info = get_next_client(request.app, "decode")
        ...
```

三件事值得注意：

1. **Prefill 是非流式的**，`max_tokens=1`。它只需要算出 KV，不需要吐 token。
2. **`request_id` 由 proxy 生成**，P/D 共用同一个 uuid，`X-Request-Id` 头带上。
3. **选址是纯 round-robin**：

```67:69:mooncake-wheel/mooncake/vllm_v1_proxy_server.py
    # Initialize round-robin iterators
    app.state.prefill_iterator = itertools.cycle(range(len(app.state.prefill_clients)))
    app.state.decode_iterator = itertools.cycle(range(len(app.state.decode_clients)))
```

文件头自己承认了来源：

```1:4:mooncake-wheel/mooncake/vllm_v1_proxy_server.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# This is a copy from vLLM repo at tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
```

所以它是 **toy proxy**，没有 cache-aware 路由，没有负载感知，没有接 Conductor（import 清单里既没有 `mooncake.conductor` 也没有 `mooncake.store`）。生产部署要自己写 router。

<a id="ch5"></a>
## 5. `kv_transfer_params` 的契约流转

发往 P 的请求被改写成：

```162:191:mooncake-wheel/mooncake/vllm_v1_proxy_server.py
    req_data = req_data.copy()
    req_data["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    req_data["stream"] = False
    req_data["max_tokens"] = 1
    if "max_completion_tokens" in req_data:
        req_data["max_completion_tokens"] = 1
    if "stream_options" in req_data:
        del req_data["stream_options"]
    headers = {
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY')}",
        "X-Request-Id": request_id,
    }
```

P 侧跑完后回传：

```373:391:mooncake-wheel/mooncake/mooncake_connector_v1.py
        if (not params.get("do_remote_decode")
                or request.status != RequestStatus.FINISHED_LENGTH_CAPPED):
            return False, None

        assert self.kv_role != "kv_consumer"

        # TODO: check whether block_ids actually ever be 0. If not we could
        # remove the conditional below
        delay_free_blocks = len(block_ids) > 0

        if delay_free_blocks:
            self._reqs_need_send[request.request_id] = block_ids

        return delay_free_blocks, dict(
            do_remote_prefill=True,
            do_remote_decode=False,
            remote_host=self.side_channel_host,
            remote_port=self.side_channel_port,
            remote_request_id=request.request_id)
```

`delay_free_blocks=True` 是关键：**P 侧的 block 在 KV 被取走之前不能释放**，否则 Decode 来拉的时候显存已经被回收了。

完整契约表：

| 方向 | 字段 | 来源 |
|------|------|------|
| proxy→P | `do_remote_decode=True`、`do_remote_prefill=False` | proxy 写死 |
| P→proxy | `do_remote_prefill=True`、`remote_host`、`remote_port`、`remote_request_id` | P 的 connector 生成 |
| proxy→D | 上面整个字典 | proxy 原样回填 |
| P/D 共用 | `X-Request-Id: <uuid4>` | proxy 生成 |

<a id="ch6"></a>
## 6. Connector 的两半：scheduler 与 worker

`MooncakeConnector` 按角色二选一：

```128:141:mooncake-wheel/mooncake/mooncake_connector_v1.py
    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole):
        assert vllm_config.kv_transfer_config is not None
        assert vllm_config.kv_transfer_config.engine_id is not None
        super().__init__(vllm_config, role)
        self.engine_id: EngineId = vllm_config.kv_transfer_config.engine_id
        
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler: Optional[MooncakeConnectorScheduler] = \
                MooncakeConnectorScheduler(vllm_config, self.engine_id)
            self.connector_worker: Optional[MooncakeConnectorWorker] = None
        elif role == KVConnectorRole.WORKER:
            self.connector_scheduler = None
            self.connector_worker = MooncakeConnectorWorker(
                vllm_config, self.engine_id)
```

**Scheduler 侧只做元数据决策**（进程内，不碰数据）：

| 方法 | D 侧行为 | P 侧行为 |
|------|---------|---------|
| `get_num_new_matched_tokens` | 返回 `(prompt_len - computed, True)`，声明异步拉取 | 返回 `(0, False)` |
| `update_state_after_alloc` | 记下本地 unhashed block ids | 建一个未就绪的 `SendBlockMeta` |
| `build_connector_meta` | 打包 `reqs_to_recv` | 打包 `reqs_to_send` |
| `request_finished` | — | 回传 `remote_host/port`，延迟释放 block |

**Worker 侧真正搬数据**，负责注册显存、起 ZMQ 线程、做 RDMA 收发。

显存注册这一步决定了后面所有地址计算的形状：

```693:742:mooncake-wheel/mooncake/mooncake_connector_v1.py
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        """Register the KV Cache data in mooncake."""

        logger.info("Registering KV_Caches. use_mla: %s", self.use_mla)

        kv_data_ptrs = []
        kv_data_lens = []
        seen_base_addresses = []

        self.split_k_and_v = not (self.use_mla or self._use_pallas_v1
                                  or self._use_flashinfer)
        tensor_size_bytes = None
        for layer_name, cache_or_caches in kv_caches.items():
            ...
            for cache in cache_list:
                base_addr = cache.data_ptr()
                if base_addr in seen_base_addresses:
                    continue

                seen_base_addresses.append(base_addr)
                curr_tensor_size_bytes = cache.nbytes
                ...
                kv_data_ptrs.append(base_addr)
                kv_data_lens.append(tensor_size_bytes)

        self.kv_caches_base_addr = seen_base_addresses

        ret_value = self.engine.batch_register_memory(kv_data_ptrs,
                                                      kv_data_lens)
        if ret_value != 0:
            raise RuntimeError("Mooncake batch memory registration failed.")

        assert tensor_size_bytes is not None
        assert self.num_blocks != 0
        assert tensor_size_bytes % self.num_blocks == 0
        self.block_len = tensor_size_bytes // self.num_blocks
```

三个要点：

- 用的是 **TE 的 `batch_register_memory`**，不是 Store 的 `register_buffer`。没有内存池，直接注册 vLLM 自己的 paged GPU cache。
- `block_len = nbytes // num_blocks` 是**每层每 block 的字节数**，后面所有地址都是 `base + block_id * block_len`。
- `split_k_and_v`（非 MLA / 非 flashinfer / 非 pallas）时 K、V 是两个 tensor，所以 `kv_caches_base_addr` 每层有 2 个基址。

传输是整块而非 layer-wise，三个 layer 钩子全是空实现：

```218:228:mooncake-wheel/mooncake/mooncake_connector_v1.py
    def wait_for_layer_load(self, layer_name: str) -> None:
        """MooncakeConnector does not do layerwise saving."""
        pass

    def save_kv_layer(self, layer_name: str, kv_layer: torch.Tensor,
                      attn_metadata: "AttentionMetadata", **kwargs) -> None:
        """MooncakeConnector does not save explicitly."""
        pass

    def wait_for_save(self):
        pass
```

也就是说没有「算一层推一层」的流水，KV 在请求整体算完之后一次性推出。好处是实现简单、batch 更大；代价是首字延迟要等整个 prefill 结束。

---

<a id="ch7"></a>
## 7. ZMQ side channel：为什么必须有旁路

问题在于：**RDMA 只能写地址，不能传语义**。Prefill 要往 Decode 写 KV，必须先知道三件事：Decode 的 TE RPC 端口在哪、Decode 的 KV cache 基址是多少、Decode 给自己分配了哪些 block id。这三件事都不是 vLLM HTTP 接口能传的（vLLM 的 block table 是引擎私有的）。

于是有了一条旁路：

| 方向 | socket | 位置 |
|------|--------|------|
| P 侧 | `zmq.ROUTER`（bind） | `mooncake_connector_v1.py:541-542` |
| D 侧 | `zmq.REQ`（connect，`linger=0`） | `mooncake_connector_v1.py:839-842` |

端口公式：

```953:959:mooncake-wheel/mooncake/mooncake_connector_v1.py
def get_mooncake_side_channel_port(vllm_config: VllmConfig) -> int:
    # This logic is now centralized
    return (
        VLLM_MOONCAKE_SIDE_CHANNEL_PORT
        + vllm_config.parallel_config.data_parallel_rank
        * vllm_config.parallel_config.tensor_parallel_size
    )
```

`VLLM_MOONCAKE_SIDE_CHANNEL_PORT` 默认 6557。有效端口 = `6557 + dp_rank * tp_size + tp_rank`，D 的 rank r 连 P 的 rank r——**每个 TP rank 一条独立通道**，避免跨 rank 的地址错配。

握手消息只有两种：

```63:68:mooncake-wheel/mooncake/mooncake_connector_v1.py
TRANS_DONE = b"trans_done"
TRANS_ERROR = b"trans_error"
VLLM_MOONCAKE_SIDE_CHANNEL_PORT = int(getenv("VLLM_MOONCAKE_SIDE_CHANNEL_PORT", 6557))
VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT = int(getenv("VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 120))
VLLM_MOONCAKE_SENDER_WORKERS = int(getenv("VLLM_MOONCAKE_SENDER_WORKERS", 10))
VLLM_MOONCAKE_PROTOCOL = getenv("VLLM_MOONCAKE_PROTOCOL", "rdma")
```

- **D → P**：msgpack 编码的 `MooncakeAgentMetadata`（单帧）
- **P → D**：ROUTER 三帧 `[identity, b"", TRANS_DONE|TRANS_ERROR]`

P 侧的接收与派发：

```568:584:mooncake-wheel/mooncake/mooncake_connector_v1.py
    async def _sender_worker(self, sock: zmq.asyncio.Socket):
        while True:
            try:
                identity, metadata_bytes = await self.sender_worker_queue.get()
                try:
                    metadata = self._decoder.decode(metadata_bytes)
                    await self.send_kv_to_decode(metadata)
                    await sock.send_multipart((identity, b"", TRANS_DONE))
                except Exception as e:
                    logger.error("Error processing Mooncake xfer request: %s", e)
                    await sock.send_multipart((identity, b"", TRANS_ERROR))
                finally:
                    self.sender_worker_queue.task_done()
```

`VLLM_MOONCAKE_SENDER_WORKERS` 默认 10 个 sender 协程，从队列取任务并发处理。同一 path（同 P 实例同 rank）上的多个请求会被**合并成一次 ZMQ 交换**，`request_ids` / `block_ids` 都是列表——一次 RDMA batch 传多个请求。

<a id="ch8"></a>
## 8. `MooncakeAgentMetadata`：Decode 交出的全部信息

```73:97:mooncake-wheel/mooncake/mooncake_connector_v1.py
class MooncakeAgentMetadata(
        msgspec.Struct,
        omit_defaults=True,  # type: ignore[call-arg]
        # required for @cached_property.
        dict=True):
    remote_hostname: str
    remote_port: int
    request_ids: list[ReqId]
    kv_caches_base_addr: list[int]
    block_ids: list[list[int]]


@dataclass
class RecvReqMeta:
    local_block_ids: list[int]
    remote_host: str
    remote_port: int
    remote_request_id: Optional[ReqId] = None


@dataclass
class SendBlockMeta:
    local_block_ids: list[int]
    ready: asyncio.Event
    expire_time: float = float("inf")
```

| 字段 | 含义 |
|------|------|
| `remote_hostname` | D 侧 worker 的 `get_ip()` |
| `remote_port` | **D 侧 Transfer Engine 的 RPC 端口**（`engine.get_rpc_port()`） |
| `request_ids` | D 侧请求 id 列表 |
| `kv_caches_base_addr` | D 侧已注册到 TE 的每层 KV cache 基址 |
| `block_ids` | D 侧为每个请求分配的目标 block id |

**这里就是 `remote_port` 一词两义的地方**：本结构里的 `remote_port` 是 TE RPC 端口，而 `kv_transfer_params` / `RecvReqMeta` 里的 `remote_port` 是 ZMQ side channel 端口。两个字段同名、语义完全不同，读代码时极易混。

D 侧发出：

```830:845:mooncake-wheel/mooncake/mooncake_connector_v1.py
        encoded_data = self._encoder.encode(metadata)
        ...
        # Send query for the request.
        sock: zmq.asyncio.Socket = make_zmq_socket(
            self.async_zmq_ctx, path, zmq.REQ, bind=False, linger=0
        )
        sock.setsockopt(zmq.RCVTIMEO, 60000)
        try:
            await sock.send(encoded_data)
            ret_msg = await sock.recv()
```

`RCVTIMEO = 60000`，即 60 秒超时。

<a id="ch9"></a>
## 9. 地址怎么拼：逐层 × 连续 block 组

P 侧收到 metadata 后拼三组等长数组：

```616:672:mooncake-wheel/mooncake/mooncake_connector_v1.py
    async def _build_transfer_params(
        self,
        send_reqs: list[tuple[ReqId, SendBlockMeta]],
        agent_meta: MooncakeAgentMetadata,
    ) -> tuple[list[int], list[int], list[int]]:
        src_ptrs = []
        dst_ptrs = []
        lengths = []
        local_base_addr = self.kv_caches_base_addr
        remote_base_addr = agent_meta.kv_caches_base_addr
        block_len = self.block_len
        remote_session = f"{agent_meta.remote_hostname}:{agent_meta.remote_port}"

        assert len(send_reqs) == len(agent_meta.block_ids)
        for (req_id, send_meta), remote_block_ids in zip(
            send_reqs, agent_meta.block_ids
        ):
            await send_meta.ready.wait()

            num_remote_blocks = len(remote_block_ids)
            if num_remote_blocks == 0:
                continue

            local_block_ids = send_meta.local_block_ids
            # Partial prefix cache hit: just read uncomputed blocks.
            num_local_blocks = len(local_block_ids)
            assert num_local_blocks >= num_remote_blocks
            if num_local_blocks > num_remote_blocks:
                local_block_ids = local_block_ids[-num_remote_blocks:]

            # Group by indices
            group_local_block_ids, group_remote_block_ids = group_concurrent_contiguous(
                local_block_ids, remote_block_ids
            )

            for local_layer_addr, remote_layer_addr in zip(
                local_base_addr, remote_base_addr
            ):
                for group_local_block_id, group_remote_block_id in zip(
                    group_local_block_ids, group_remote_block_ids
                ):
                    src_ptrs.append(
                        local_layer_addr + group_local_block_id[0] * block_len
                    )
                    dst_ptrs.append(
                        remote_layer_addr + group_remote_block_id[0] * block_len
                    )
                    lengths.append(block_len * len(group_local_block_id))
```

规则拆开：

1. **`await send_meta.ready.wait()`**：等 P 侧 `request_finished` 把最终 block_ids 定稿。`update_state_after_alloc` 时建的是未就绪的 `SendBlockMeta`。
2. **部分前缀命中时截尾**：`num_local_blocks > num_remote_blocks` 时只取**最后** `num_remote_blocks` 个，因为 D 只需要它缺的那段。
3. **连续 block 合并**：`group_concurrent_contiguous` 用 numpy 找断点，把「本地连续且远端也连续」的 block 合成一个传输单元。

```936:951:mooncake-wheel/mooncake/mooncake_connector_v1.py
def group_concurrent_contiguous(
        src_indices: list[int],
        dst_indices: list[int]) -> tuple[list[list[int]], list[list[int]]]:
    """Vectorised NumPy implementation."""
    if len(src_indices) == 0:
        return [], []

    brk = np.where((np.diff(src_indices) != 1)
                   | (np.diff(dst_indices) != 1))[0] + 1
    src_groups = np.split(src_indices, brk)
    dst_groups = np.split(dst_indices, brk)
    ...
```

4. **地址 = base + 首个 block_id × block_len**，长度 = `block_len × 组内 block 数`。
5. **一次 batch 覆盖「所有层 × 所有组」**。

```text
src_ptrs / dst_ptrs / lengths 三个等长数组

  layer 0 ─┬─ group 0: [b12,b13,b14] ──▶ [d7,d8,d9]   len = 3 × block_len
           └─ group 1: [b40]          ──▶ [d20]        len = 1 × block_len
  layer 1 ─┬─ group 0 ...
           └─ group 1 ...
  ...
  layer N ─┴─ ...
```

隐含前提：**P/D 的 `kv_caches_base_addr` 顺序、层数、每层 block 数必须一致**（`zip` 按下标配对），靠「同模型同 attention backend」保证，代码里没有校验。

真正提交在线程池里跑，避免阻塞 event loop：

```674:691:mooncake-wheel/mooncake/mooncake_connector_v1.py
    def _send_blocks(
        self,
        remote_session: str,
        src_ptrs: list[int],
        dst_ptrs: list[int],
        lengths: list[int],
    ) -> int:
        start_time = time.perf_counter()
        ret_value = self.engine.batch_transfer_sync_write(
            remote_session, src_ptrs, dst_ptrs, lengths
        )
        if ret_value == 0:
            logger.debug(
                "Sending to %s done, took %s",
                remote_session,
                time.perf_counter() - start_time,
            )
        return ret_value
```

`remote_session = "D_ip:D_TE_RPC_port"`。这就是 TE 侧 `target_id` 的来源。

---

<a id="ch10"></a>
## 10. Transfer Engine 的对外契约

C++ 侧的核心 API（`mooncake-transfer-engine/include/transfer_engine.h`）：

```124:132:mooncake-transfer-engine/include/transfer_engine.h
    int init(const std::string& metadata_conn_string,
             const std::string& local_server_name,
             const std::string& ip_or_host_name = "",
             uint64_t rpc_port = 12345);

    int init(const std::string& metadata_conn_string,
             const std::string& local_server_name,
             const std::string& ip_or_host_name, uint64_t rpc_port,
             const std::string& protocol);
```

```210:211:mooncake-transfer-engine/include/transfer_engine.h
    Status submitTransfer(BatchID batch_id,
                          const std::vector<TransferRequest>& entries);
```

```313:317:mooncake-transfer-engine/include/transfer_engine.h
    BatchID allocateBatchID(size_t batch_size);

    // An OK or BatchCleanupDeferred return invalidates batch_id. A deferred
    // cleanup means in-flight transport work may still own transfer buffers.
    Status freeBatchID(BatchID batch_id);
```

`BatchID` / `SegmentID` / `TransferRequest` / `TransferStatus` 都是 `Transport` 的别名。`TransferRequest` 带 `opcode(READ/WRITE)`、`source`、`target_id`、`target_offset`、`length`、`advise_retry_cnt`，以及 TENT 专用字段 `transport_hint` / `producer_event` / `intent_type` / `task_group_id` / `priority` / `nic_hint`。

Python 侧的 `batch_transfer_sync_write` 就是「分配 batch → 填一堆 WRITE request → 提交 → 轮询到完成 → 释放 batch」的同步封装。

<a id="ch11"></a>
## 11. submitTransfer 内部：BatchDesc、task、transport 分桶

第一件反直觉的事：**BatchID 就是堆上 `BatchDesc*` 的裸指针**，热路径免查表。

```178:180:mooncake-transfer-engine/include/transport/transport.h
    static inline BatchDesc &toBatchDesc(BatchID id) {
        return *reinterpret_cast<BatchDesc *>(id);
    }
```

`BatchDesc` 持有 `task_list`、`finished_task_count`、`has_failure`、eventfd 完成通知的 `event_enabled / terminal_notify / pending` latch，以及 `active_completion_callbacks` 引用计数——最后这个是为了防 `freeBatchID` 与完成回调之间的 UAF。`TransferTask` 持有 `slice_count / success_slice_count / failed_slice_count / transferred_bytes` 与 `slice_list`。

提交路径：

```606:723:mooncake-transfer-engine/src/multi_transport.cpp
Status MultiTransport::submitTransfer(
    BatchID batch_id, const std::vector<TransferRequest>& entries,
    std::vector<size_t>* task_sizes) {
    ...
    std::vector<Transport*> transports;
    auto select_status = selectTransports(entries, transports);
    if (!select_status.ok()) return select_status;
    ...
    for (size_t i = 0; i < entries.size();) {
        size_t count = 1;
        const auto group_id = entries[i].task_group_id;
        if (task_sizes && group_id != TransferRequest::kNoTaskGroup &&
            transports[i]->supportsGroupedScatter()) {
            while (i + count < entries.size() &&
                   entries[i + count].task_group_id == group_id &&
                   entries[i + count].opcode == entries[i].opcode &&
                   transports[i + count] == transports[i])
                ++count;
        }
        auto& task = task_list.emplace_back();
        task.batch_id = batch_id;
        task.transport_ = transports[i];
        ...
        submit_tasks[transports[i]].push_back(&task);
        ...
    }
    ...
    for (auto& entry : submit_tasks) {
        auto status = entry.first->submitTransferTask(entry.second);
        ...
    }
```

流程是：**每个 entry 选一次 transport → 相同 `task_group_id` 且同 transport 的连续请求合并成一个 task → 按 transport 分桶 → 逐桶 `submitTransferTask`**。

connector 那边「逐层 × 连续 block 组」拼出来的几百个 entry，在这里会被压成少数几个 task，再按 transport 分桶并行提交。

<a id="ch12"></a>
## 12. transport 怎么选：优先级表与同机门控

单协议段直接按 `SegmentDesc.protocol` 查表。多协议段（如 `"rdma,hip"`）按目标 offset 落在哪个 buffer，再按**固定优先级**挑：

```1335:1380:mooncake-transfer-engine/src/multi_transport.cpp
    if (proto.find(',') != std::string::npos) {
        auto protocol_priority = [](const std::string& p) {
            // hip is intra-node GPU-IPC only. On a cross-node request a
            // hip+rdma segment must fall through to rdma; ...
            if (p == "hylink") return std::getenv("MC_DISABLE_HYLINK") ? 0 : 5;
            if (p == "hip") return std::getenv("MC_DISABLE_HIP") ? 0 : 4;
            if (p == "maca") return std::getenv("MC_DISABLE_MACA") ? 0 : 4;
            if (p == "musa") return std::getenv("MC_DISABLE_MUSA") ? 0 : 4;
            if (p == "shm") return 4;
            if (p == "cxl") return 3;
            if (p == "rdma") return 2;
            if (p == "tcp") return 1;
            return 0;
        };
        ...
        const bool local_ipc_reachable = isLocalIpcReachableTarget(
            target_segment_desc->name, local_server_name_);
        ...
            if (entry.target_offset >= start &&
                entry.target_offset < start + buffer.length) {
                if ((buffer.protocol == "hip" || buffer.protocol == "musa" ||
                     buffer.protocol == "shm") &&
                    !local_ipc_reachable) {
                    continue;
                }
```

| 优先级 | 协议 | 门控 |
|------|------|------|
| 5 | `hylink` | `MC_DISABLE_HYLINK` 可关 |
| 4 | `hip` / `maca` / `musa` / `shm` | **仅同机可达**，跨节点跳过 |
| 3 | `cxl` | — |
| 2 | `rdma` | — |
| 1 | `tcp` | — |

`isLocalIpcReachableTarget` 这个门控是重点：GPU-IPC 类协议优先级比 RDMA 高，但**只在同机有效**，跨节点请求会自动 fall through 到 RDMA。这解释了为什么同一套部署里同机 P/D 走 NVLink、跨机走 RDMA，代码却只有一处。

可安装的 transport 全表在 `MultiTransport::installTransport`（`multi_transport.cpp:1100-1272`）：`rdma / rdma_twosided / ub / barex / tcp / nvmeof / nccl / ascend / nvlink_intra / hip / hylink / maca / musa / nvlink / cxl / shm / ubshmem / flagcx / efa / cxi / sunrise_link`。

<a id="ch13"></a>
## 13. RDMA 切片与完成收割

切片发生在 `RdmaTransport::submitTransferTask`：

```1880:1893:mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp
    const size_t kBlockSize = globalConfig().slice_size;
    const int kMaxRetryCount = globalConfig().retry_cnt;
    const size_t kFragmentSize = globalConfig().fragment_limit;
    const size_t kSubmitWatermark =
        globalConfig().max_wr * globalConfig().num_qp_per_ep;
    size_t pending_slice_count = 0;
    auto flush_pending_slices = [&]() {
        for (auto &entry : slices_to_post) {
            if (entry.second.empty()) continue;
            entry.first->submitPostSend(entry.second);
            entry.second.clear();
        }
```

```2037:2168:mooncake-transfer-engine/src/transport/rdma_transport/rdma_transport.cpp
        for (uint64_t offset = 0; offset < request.length;) {
            size_t slice_length = slice_calc.calculate(offset);

            Slice *slice = getSliceCache().allocate();
            ...
            slice->source_addr = (char *)request.source + offset;
            slice->length = slice_length;
            ...
            task.slice_list.push_back(slice);
            ...
                slices_to_post[context].push_back(slice);
                task.total_bytes += slice->length;
                __sync_fetch_and_add(&task.slice_count, 1);
            ...
            if (++pending_slice_count >= kSubmitWatermark)
                flush_pending_slices();

            offset += slice->length;
        }
```

几个关键量（`mooncake-transfer-engine/include/config.h`）：

| 参数 | 默认值 | 环境变量 |
|------|------|---------|
| `slice_size` | 65536 (64KB) | `MC_SLICE_SIZE` |
| `max_wr` | 256 | `MC_MAX_WR` |
| `num_qp_per_ep` | 2 | — |
| `max_cqe` | 4096 | — |
| `workers_per_ctx` | 2 | — |
| `retry_cnt` | 9 | — |
| `fragment_limit` | 16384 | — |

所以 `kSubmitWatermark = 256 × 2 = 512`：攒够 512 个未 post 的 slice 就 flush 一次，让 post 与后续 slice 准备重叠。切片长度取 `min(slice_size, 源 MR 剩余, 目标 MR 剩余)`，即**一个 request 会跨 MR 边界继续切**。每个 request 只选一次本地 RNIC（`rdma_transport.cpp:1987-1989` 的注释 "Select once per request so all of its slices normally use the same local RNIC"），同 RNIC 的 slice 进同一个 `slices_to_post[context]` 桶。

完成收割有两条路：

- **轮询**：`MultiTransport::getTransferStatus`（`multi_transport.cpp:815-891`），加 slice 超时检查。
- **事件（RFC #5164）**：counter 模式 eventfd，`enableBatchCompletionNotification` 装 `terminal_notify`，CQ 回调经 `enqueueTerminal → pushCompletion` 写 eventfd，`drainCompletions` 一次读空队列（`multi_transport.cpp:104-110, 330-426`）。

但注意，**RDMA worker 侧本身是忙轮询 CQ，不是靠 eventfd 唤醒**：

```2038:2044:mooncake-transfer-engine/src/transport/rdma_transport/worker_pool.cpp
void WorkerPool::transferWorker(int thread_id) {
    bindToSocket(numa_socket_id_);
    // Busy-poll this long after the pool goes idle before parking
    // (MC_RDMA_WORKER_IDLE_SPIN_US, 100 ms by default).
    const uint64_t idle_spin_ns =
        globalConfig().rdma_worker_idle_spin_us * 1000;
```

CQE 的 `wr_id` 就是 `Slice*`，成功 `markSuccess`，失败按 rail breaker / 本地切换 / 重试上限决定 redispatch 或 `markFailed`（`worker_pool.cpp:1570-1819`）。最后一个 slice 落地时 `finishIfComplete`（`transport.h:383-456`）发布批完成。

Metadata 交换支持 `etcd://` / `redis://` / `http(s)://`，无前缀默认 etcd。连接串为 `P2PHANDSHAKE` 时进入无集中存储的 P2P 模式（`transfer_metadata.cpp:314-351`），直接与对端换 `SegmentDesc`；RDMA QP 握手建立在它之上，交换 gid/lid/qp_num 后 QP 进 RTR/RTS。缓存策略上 `GetResult{kFound, kNotFound, kUnavailable}` 把「键不存在」与「后端抖动」区分开，避免后端故障清掉活缓存。

---

<a id="ch14"></a>
## 14. Store 的 Put：PutStart → 传输 → PutEnd

Store 是独立的另一条路径（引擎主动 put/get KV 对象），不在 PD 直写链路上。但它是 Mooncake 作为「KV cache 池」的主体，值得单独拆。

客户端 API（`mooncake-store/include/client_service.h`）：

```324:347:mooncake-store/include/client_service.h
    tl::expected<void, ErrorCode> Put(const ObjectKey& key,
                                      std::vector<Slice>& slices,
                                      const ReplicateConfig& config);

    /**
     * @brief Batch put data with replication
     * @param keys Object keys
     * @param batched_slices Vector of vectors of data slices to store (indexed
     * to match keys)
     * @param config Replication configuration
     * @param group_by_target Write every memory replica on the same segment
     * with one transfer submission. A failed submission or transfer then
     * fails that replica for every key in the group. Defaults to false.
     * prefer_alloc_in_same_node also groups through this path.
     */
    std::vector<tl::expected<void, ErrorCode>> BatchPut(
        const std::vector<ObjectKey>& keys,
        std::vector<std::vector<Slice>>& batched_slices,
        const ReplicateConfig& config);
```

`Slice` 就是 `{ptr, size}`，一个 slice 是一个传输单元：

```481:488:mooncake-store/include/types.h
struct Slice {
    void* ptr{nullptr};
    size_t size{0};
};

const static uint64_t kMinSliceSize = facebook::cachelib::Slab::kMinAllocSize;
const static uint64_t kMaxSliceSize =
    facebook::cachelib::Slab::kSize - 16;  // should be lower than limit
```

`Slab::kSize = 1 << 24 = 16MiB`，`kMinAllocSize = 64`，所以 **slice 上限是 16MiB − 16 = 16777200 字节**（注意这是上限，不是默认值）。切分实现：

```208:225:mooncake-store/src/client_buffer.cpp
std::vector<Slice> split_into_slices(BufferHandle& handle) {
    auto base = static_cast<uint8_t*>(handle.ptr());
    auto length = handle.size();
    return split_into_slices(base, length);
}

std::vector<Slice> split_into_slices(void* buffer, size_t length) {
    std::vector<Slice> slices;
    auto base = static_cast<uint8_t*>(buffer);
    size_t offset = 0;

    while (offset < length) {
        size_t chunk_size = std::min(length - offset, kMaxSliceSize);
        slices.push_back({base + offset, chunk_size});
        offset += chunk_size;
    }
    return slices;
}
```

一次 `Client::Put` 的完整路径（`client_service.cpp:2201-2375`）：

```2201:2251:mooncake-store/src/client_service.cpp
tl::expected<void, ErrorCode> Client::Put(const ObjectKey& key,
                                          std::vector<Slice>& slices,
                                          const ReplicateConfig& config) {
    std::optional<uint64_t> object_checksum;
    if (object_checksum_enabled_) {
        auto checksum_result = ComputeObjectChecksumForSlices(
            key, slices, CalculateSliceSize(slices));
        ...
        object_checksum = *checksum_result;
    }

    // Prepare slice lengths
    std::vector<size_t> slice_lengths;
    for (size_t i = 0; i < slices.size(); ++i) {
        slice_lengths.emplace_back(slices[i].size);
    }

    ReplicateConfig client_cfg = AttachHostId(config);
    AttachHcaAffinity(client_cfg, slices);
    if (protocol_ == "cxl") {
        client_cfg.preferred_segment = local_hostname_;
    }

    if (hot_cache_) {
        hot_cache_->RemoveHotKey(key);
    }

    // Start put operation
    auto start_result = master_client_.PutStart(key, slice_lengths, client_cfg);
    ...
```

后续步骤：

1. **磁盘副本优先**：`PutToLocalFile`。
2. **内存 / NoF 副本**：先全部提交再统一等待，让写重叠。

```5529:5550:mooncake-store/src/client_service.cpp
    std::vector<Slice>& slices) {
    // Submit all before waiting, as BatchPut does, so the writes overlap.
    std::vector<std::pair<ReplicaType, tl::expected<TransferFuture, ErrorCode>>>
        pending;
    pending.reserve(replicas.size());
    std::vector<std::pair<ReplicaType, ErrorCode>> results;
    results.reserve(replicas.size());
    for (const auto& replica : replicas) {
        if (replica.is_memory_replica() || replica.is_nof_replica()) {
            pending.emplace_back(
                replica.is_memory_replica() ? ReplicaType::MEMORY
                                            : ReplicaType::NOF_SSD,
                SubmitSingleTransfer(replica, slices, TransferRequest::WRITE));
        }
    }
    for (auto& [replica_type, future] : pending) {
        results.emplace_back(replica_type,
                             future ? future->get() : future.error());
    }
    return results;
}
```

3. **Shared NVMe KV** → 4. **DFS**（仅当非 DFS 传输全部成功才写，否则记 `RecordSkippedWrites`）→ 5. **`DetermineFinalizeDecision` → `PutEnd` / `PutRevoke`**。

Master 侧的记账链是 `PutStart` → `PrepareWriteStart` → `AllocateAndInsertMetadata` → `AllocateReplicas` + `InsertMetadata`：

```5232:5247:mooncake-store/src/master_service.cpp
    accessor.Publish(client_id, now, value_length, std::move(replicas),
                     std::move(committed_soft_pin_timeout),
                     config.with_hard_pin, config.data_type, group_id,
                     residency_affinity_id, config.KVCacheKindForKey(0));
    auto& metadata = accessor.Get();
    metadata.shared_kv_allocation_id = shared_allocation_id;
    metadata.BeginSessionTag(config.SessionId(), eligible_replica_ids);
    metadata.BeginSoftPinAction(soft_pin_request,
                                std::move(eligible_replica_ids));
    if (deadline_to_index) {
        soft_pin_deadline_index_.Upsert(tenant_id.MakeScopedKey(key),
                                        *deadline_to_index);
    }
    accessor.GetState().is_processing = true;
```

`PutEnd`（`master_service.cpp:5536-5655`）做四件校验：client 身份、shared KV 分配的 fence、幂等重试（目标副本全 COMPLETE 直接返回 OK）、`mark_complete` + `CommitSessionTag`。

**两阶段（PutStart / PutEnd）的意义**：对象在 `is_processing` 期间对读不可见，进程崩溃时由 `DiscardExpiredProcessingReplicas`（超时 `DEFAULT_PUT_START_RELEASE_TIMEOUT = 600` 秒）回收，不会留下半写对象。

<a id="ch15"></a>
## 15. 副本、分配策略与 slice 上限

`ReplicateConfig` 决定副本形态：

```112:135:mooncake-store/include/replica.h
struct ReplicateConfig {
    size_t replica_num{1};
    size_t nof_replica_num{0};
    size_t dfs_replica_num{0};
    size_t shared_nvme_kv_replica_num{0};
    SoftPinAction soft_pin_action{SoftPinAction::PRESERVE};
    // Optional request-level override. When omitted, ENABLE uses the
    // master's default soft-pin TTL.
    std::optional<uint64_t> soft_pin_ttl_ms{};
    bool with_hard_pin{false};  // Hard pin: object cannot be evicted
    std::vector<std::string>
        preferred_segments{};         // Preferred segments for allocation
    ...
    bool prefer_alloc_in_same_node{false};
    ObjectDataType data_type{ObjectDataType::UNKNOWN};
    std::string host_id{};
```

副本类型有内存、NoF SSD、DFS、Shared NVMe KV 四种，分配失败时会触发驱逐：

```5020:5029:mooncake-store/src/master_service.cpp
            if (write_mode != ReplicaWriteMode::FLEXIBLE_DUAL_REPLICA) {
                MasterMetricManager::instance().inc_put_start_alloc_failures();
                if (has_enough_memory_segments) {
                    need_mem_eviction_ = true;
                    if (eviction_ratio_ > 0.0) {
                        memory_eviction_->coordinator
                            .NotifyMemoryAllocFailure();
                    }
                }
                return tl::make_unexpected(ErrorCode::NO_AVAILABLE_HANDLE);
            }
```

分配策略是一族可替换实现（`mooncake-store/include/allocation_strategy.h`）：

| 策略 | 位置 | 行为 |
|------|------|------|
| `RandomAllocationStrategy` | `:410` | 随机起点 + 首选 segment 优先，最多 `kMaxRetryLimit=100` 次 |
| `RankedAllocationStrategy` | `:603` | 采样后打分排序，`kCandidateMultiplier=6` |
| `FreeRatioFirstAllocationStrategy` | `:722` | 按 free_ratio 排序 |
| `SsdFreeRatioFirstAllocationStrategy` | `:771` | SSD 版 |
| `CxlAllocationStrategy` | `:800` | CXL 内存 |

底层是 `SegmentManager`（持有 `AllocatorManager` 与 `mounted_segments_`，通过 RAII `ScopedSegmentAccess` / `ScopedAllocatorAccess` 加锁）+ `BufferAllocator`（Cachelib slab / Offset bin 两种实现）。

<a id="ch16"></a>
## 16. 淘汰：lease 分桶而非 LRU

这是 Store 最容易被误解的地方。排序索引按 **lease 到期时间**分桶，不是访问频次：

```3:12:mooncake-store/include/metadata/lease_eviction_index.h
// LeaseEvictionIndex: a sharded time-bucket EvictionIndex that ranks keys by
// when their object's lease runs out, so eviction visits the oldest expired
// buckets first without scanning the entire keyspace.
//
// A key is filed while it holds an object that is not hard pinned and has a
// completed memory replica. Only writes move a key: a read that extends a
// lease leaves it where it was, so a key is never filed later than its lease
// runs out, only earlier, and the index does not observe reads. A cursor tells
// such a key apart by its real deadline under the key's write lock, and
// releasing that lock refiles it at its real bucket.
```

注释说得很清楚：**只有写会移动 key，读延长 lease 不改桶位**。这样索引不需要观察读，代价是它只能「不晚于」真实 deadline，cursor 需要在 key 的写锁下重新核对并 refile。

`Lease` 是无锁共享 deadline，group 内成员共享同一个 `Lease`（CAS monotonic-max），所以读任意成员都会延长整个 group 的 TTL。

`Evictor` 强制「hard-pin 或 lease 未到期的对象一律不动」，策略通过 `SkipReason` 报告为什么跳过：

```53:69:mooncake-store/include/eviction/policy.h
enum class SkipReason : uint8_t {
    // The index filed the key ahead of its real rank.
    kMoved,
    kHardPinned,
    kLeaseActive,
    // The policy takes it only to make up the minimum; see
    // Candidate::fallback.
    kDeferred,
    // The policy never takes it while soft pinned.
    kSoftPinned,
    // The object's KV cache kind is configured PROTECT.
    kKindProtected,
    // Another component evicts it, such as a managed weight's lifecycle.
    kExternalEvict,
    // No replica the policy would release.
    kNothingToRelease,
};
```

水位常量（`mooncake-store/include/types.h:95-116`）：

| 常量 | 默认值 |
|------|------|
| `DEFAULT_EVICTION_RATIO` | 0.05 |
| `DEFAULT_EVICTION_HIGH_WATERMARK_RATIO` | 0.90 |
| `DEFAULT_TENANT_EVICTION_HIGH_WATERMARK_RATIO` | 0.90 |
| `DEFAULT_NOF_EVICTION_HIGH_WATERMARK_RATIO` | 0.90 |
| `DEFAULT_DEFAULT_KV_LEASE_TTL` | 10000 ms |
| `DEFAULT_KV_SOFT_PIN_TTL_MS` | 30 min |
| `DEFAULT_MAX_KV_SOFT_PIN_TTL_MS` | 7 天 |

驱逐线程按「超过高水位就砍到 `max(eviction_ratio, used - hwm + eviction_ratio)`」计算目标量（`master_service.cpp:9752-9777`），另有分配失败触发、NoF 独立水位、租户级驱逐三条路径。

<a id="ch17"></a>
## 17. HA：Redis profile、WAIT/WAITAOF、OpLog 快照

`RedisDurabilityProfile` 不是「持久化 vs 不持久化存储后端」，而是**写确认强度**：

```11:23:mooncake-store/src/config/redis_connection_config.h
enum class RedisDurabilityProfile { kMemory, kPersistent };

struct RedisConnectionConfig {
    int db_index = 0;
    bool cluster_enabled = false;
    int connect_timeout_ms = 3000;
    int command_timeout_ms = 3000;
    int topology_refresh_ms = 1000;
    int max_redirects = 5;
    // Explicit compatibility default for existing standalone deployments.
    RedisDurabilityProfile durability_profile = RedisDurabilityProfile::kMemory;
    int replication_ack_timeout_ms = 1000;
    int aof_ack_timeout_ms = 1000;
```

- `memory`：仅 `WAIT N`（等副本收到）
- `persistent`：`WAIT N` + `WAITAOF`（本地 AOF + 副本 AOF 都落盘）

确认逻辑：

```47:79:mooncake-store/include/ha/kv/redis_write_ack.h
    auto result = execute();
    result.replicas_required = policy.replicas_required;
    if (result.status != KvWriteStatus::kCommitted) {
        return result;
    }
    const auto ack =
        wait_for_replicas(policy.replicas_required, policy.replica_ack_timeout);
    if (ack) {
        result.replicas_acked = *ack;
        // N is the configured total replica membership, not a quorum. An
        // excess count is a valid WAIT reply, but mismatches this policy.
        // Count equality alone does not validate the deployment's membership.
        if (*ack == policy.replicas_required) {
            if (!policy.require_local_aof) return result;
            if constexpr (!std::is_same_v<std::decay_t<WaitAof>,
                                          std::nullptr_t>) {
                const auto aof = wait_for_aof(policy.replica_aof_required,
                                              policy.replica_aof_ack_timeout);
                if (aof) {
                    result.local_aof_acked = aof->first == 1;
                    result.replica_aof_acked = aof->second;
                    if (result.local_aof_acked &&
                        aof->second == policy.replica_aof_required) {
                        return result;
                    }
                }
            }
        }
    }
    result.status = KvWriteStatus::kOutcomeUnknown;
    result.error = ErrorCode::ETCD_OPERATION_ERROR;
    return result;
```

注意 `*ack == policy.replicas_required` 是**严格相等**：WAIT 返回超额副本数是合法回复，但与策略不匹配，会被判失败。`kOutcomeUnknown` 状态**不可自动重放**（`ha_kv_backend.h:107-113`）——这正是分布式写入最难处理的那类情况，代码选择保守拒绝而不是猜。

策略在构造时固定，连接时不得被弱化：

```339:349:mooncake-store/src/ha/kv/redis_ha_kv_backend.cpp
    // The policy is fixed at construction. A persistent profile may require a
    // stronger policy, but connecting must not silently rewrite it; reject the
    // conflict instead. Enforce the invariant here too: a backend retained
    // after Connect() failed must not reconnect through a lazy path and then
    // confirm writes with WAIT alone.
    if (config->durability_profile == RedisDurabilityProfile::kPersistent &&
        !write_policy_.require_local_aof) {
        LOG(ERROR) << "Redis persistent profile requires a write policy with "
                      "require_local_aof enabled";
        return ErrorCode::INVALID_PARAMS;
    }
```

Leader 侧还有一条时序约束：ack 预算必须小于 leader lease TTL 的一半（`redis_leader_coordinator.cpp:688-701`），否则 leader 可能在确认完成前就丢租约。

**Batch OpLog 快照**是 opt-in 的：默认 `kDefaultBatchOpLogSnapshotIntervalSeconds = 600`，`chunk_object_count = 1000000`，构造本身不启动 worker、不改变 HotStandbyService 行为。`OrderedOpLogWriter` 的 `CommitBatch` 把一组 entry 封成不可分割的 batch record：

```90:98:mooncake-store/include/ha/oplog/ordered_oplog_writer.h
    // Commit all entries as one indivisible group: they are sealed into a
    // single batch record, so the durable prefix either covers every entry
    // or none of them. Splitting a repair-like set across records would let
    // a durable prefix capture a proper subset. The callback fires once per
    // entry, same as committing each entry on its own. The reservation must
    // come from ReserveBatch with a matching entry_count.
    virtual tl::expected<std::vector<PendingHandle>, ErrorCode> CommitBatch(
        Reservation&& reservation, std::vector<OpLogEntry> entries,
        DurableCallback callback);
```

「要么全进要么全不进」是为了避免修复类操作被截成半个 durable prefix。

---

<a id="ch18"></a>
## 18. KV 事件：谁发、什么线格式、Conductor 怎么收

**先说一个反直觉的事实：这条 PD 链路上的 Python connector 不发任何 KV 事件。**

- `mooncake_connector_v1.py` 全文只有 `zmq.ROUTER` 与 `zmq.REQ` 两种 socket，**没有 `zmq.PUB`**。
- `vllm_v1_proxy_server.py` 连 zmq 都不 import。

真正发事件的是两方：

| 发布者 | 实现 | 端口来源 | 事件类型 |
|------|------|------|------|
| vLLM 引擎 | vLLM 自己的 `--kv-events-config`（不在本仓库） | vLLM 侧配置，Conductor `POST /register` 的 `endpoint` | `BlockStored` / `BlockRemoved` / `AllBlocksCleared` |
| Store master | `mooncake-store/src/kv_event/kv_event_publisher.cpp` | `--kv_events_bind_endpoint` | `stored` / `removed` / `cleared` |

Store 侧的 PUB 绑定：

```100:133:mooncake-store/src/kv_event/kv_event_publisher.cpp
    zmq_context_ = zmq_ctx_new();
    ...
    zmq_socket_ = zmq_socket(zmq_context_, ZMQ_PUB);
    ...
    int hwm = kZmqSendHwm;
    zmq_setsockopt(zmq_socket_, ZMQ_SNDHWM, &hwm, sizeof(hwm));
    int linger_ms = 0;
    zmq_setsockopt(zmq_socket_, ZMQ_LINGER, &linger_ms, sizeof(linger_ms));

    if (zmq_bind(zmq_socket_, config_.bind_endpoint.c_str()) != 0) {
        ...
    }

    worker_ = std::thread(&KvEventPublisher::WorkerLoop, this);
```

Conductor 侧严格收 3 帧：

```256:286:mooncake-conductor/src/zmq/zmq_client.cpp
    // Once the first frame is readable, the complete multipart message is
    // available. Consume it through the final frame so malformed frame counts
    // cannot block shutdown or leak a tail into the next message.
    std::vector<detail::Message> frames;
    try {
        const auto frame_count = detail::ReceiveMultipart(*socket, frames);
        if (!frame_count) {
            return "failed to receive multipart message";
        }
    } catch (const detail::Error& e) {
        return std::string("recv error: ") + e.what();
    }

    if (frames.size() != 3) {
        return "invalid multipart frame count: expected 3, got " +
               std::to_string(frames.size());
    }

    auto& topic_msg = frames[0];
    auto& seq_msg = frames[1];
    auto& payload_msg = frames[2];

    if (seq_msg.size() != 8) {
        return "invalid sequence length";
    }
    const uint64_t raw_seq =
        BigEndianToU64(static_cast<const unsigned char*>(seq_msg.data()));
```

线格式：

```text
[ topic ] [ 8 字节大端 sequence ] [ msgpack payload ]

payload = [ timestamp, [event_map, ...], dp_rank ]
```

payload 按 publisher kind 三选一解码（`zmq_client.cpp:396-417`）：vLLM / SGLang / Mooncake。

**丢事件检测与 replay**：序列号出现缺口（`seq > last_live_seq + 1`）就记 `dropped_events_`，无 replay endpoint 时 `MarkStale`。Replay 只对 vLLM / SGLang 支持：

```33:37:mooncake-conductor/src/zmq/zmq_client.cpp
bool ReplayEnabled(const ZMQClientConfig& config) {
    return (config.publisher_kind == common::PublisherKind::kVllm ||
            config.publisher_kind == common::PublisherKind::kSglang) &&
           !config.replay_endpoint.empty();
}
```

Replay 请求是 DEALER 手动补空分隔符的 2 帧，响应 3 或 4 帧（`zmq_client.cpp:666-721`）——新 vLLM 会在空帧后多带一个 topic，包括 end marker 里的空 topic。

<a id="ch19"></a>
## 19. Conductor 的索引与查询入口

Conductor 启动顺序（`mooncake-conductor/src/main.cpp:41-80`）：解析配置 → 探测引擎版本 → 建 `EventManager` → 起 HTTP（默认 13333）→ 起 RPC（默认 13334）→ 订阅 ZMQ。

对外是 **HTTP 与 coro_rpc 双通道，共享同一个 `ConductorService`**，且 HTTP 只说 msgpack：

```30:32:mooncake-conductor/src/kvevent/event_manager.cpp
// Every endpoint speaks msgpack only: request bodies, success responses, and
// error envelopes are all msgpack maps. There is no JSON wire path.
constexpr const char* kApplicationMsgpack = "application/msgpack";
```

| 路径 | 方法 | 用途 |
|------|------|------|
| `/query` | POST | 前缀命中查询 |
| `/register` | POST | 动态注册服务 |
| `/unregister` | POST | 动态注销 |
| `/global_view` | GET | context 数、prefix 数、hash profile、instance ranks |
| `/services` | GET | 已注册服务列表 |

两条通道都汇聚到唯一调用点：

```68:89:mooncake-conductor/src/kvevent/conductor_service.cpp
tl::expected<QueryResult, ErrorCode> ConductorService::Query(
    const QueryRequest& request) {
    if (manager_.IsStopped()) {
        return tl::make_unexpected(ErrorCode::CONDUCTOR_UNAVAILABLE);
    }
    // RPC bypasses the HTTP parser, but must enforce the same value contract.
    if (request.context.model_name.empty() || request.context.block_size <= 0) {
        return tl::make_unexpected(ErrorCode::INVALID_PARAMS);
    }
    // Only copy the context when normalization is needed; token_ids and the
    // usual explicit-tenant context remain borrowed from the request.
    std::optional<prefixindex::ContextKey> normalized_context;
    if (request.context.tenant_id.empty()) {
        normalized_context = request.context;
        normalized_context->tenant_id = "default";
    }
    QueryResult result;
    result.instances = manager_.indexer_.Query(
        normalized_context ? *normalized_context : request.context,
        request.token_ids, request.cache_salt, request.instance_filter);
    return result;
}
```

查询侧最关键的一点：**必须逐位复现引擎的 block hash 算法**。vLLM v1 的 `sha256` 在 C++ 里逐字节复刻了 CPython Pickle protocol-5（含 64KiB framing 与 MEMOIZE opcode），投影口径是 `low64_be`；SGLang 是 `first64_be`。事件侧与查询侧投影口径差一位，索引就全废。正确性靠 `tests/fixtures/hash_golden_vectors.json` + `verify_fixture_against_vllm.py` 与真实 Python 端逐位比对。

索引侧的四层 tier（`device` / `cpu_local` / `cpu_share` / `disk`）与单/多候选两套匹配实现，另有一篇专门拆过，这里不重复。

<a id="ch20"></a>
## 20. 失败模式清单

把这条链路上真实存在的失败行为列出来（都是代码事实，不是推测）：

| # | 位置 | 行为 | 后果 |
|---|------|------|------|
| 1 | `mooncake_connector_v1.py:590-592` | P 侧 `send_meta is None` 时直接 `return` 而非 `raise` | 外层仍回 `TRANS_DONE`，D 以为 KV 已到位但**数据没传** |
| 2 | `mooncake_connector_v1.py:846-858` | D 侧收到 `TRANS_ERROR` 或 ZMQ 异常只 log + `return` | `finished_recving_reqs` 不更新，`get_finished()` 永不返回该请求，**无重试** |
| 3 | `mooncake_connector_v1.py:762-784` | P 侧 120s 超时释放 block | 兜底，避免 block 永久挂在 P 上（但 D 侧请求已失败） |
| 4 | `mooncake_connector_v1.py:839-845` | D 侧 `RCVTIMEO=60000` | 60s 后超时，走 #2 |
| 5 | `mooncake_connector_v1.py:953-959` | 端口 = `6557 + dp*tp + rank` | 端口算错会连到别的 rank 的通道，静默写错地方 |
| 6 | `mooncake_connector_v1.py:616-672` | `zip(local_base_addr, remote_base_addr)` 无校验 | P/D 层数或 K/V 拆分方式不一致时**地址错配**，无运行时检查 |
| 7 | `mooncake_connector_v1.py:917-933` | `zmq_ctx` 辅助函数全文件无调用点 | 死代码 |

第 1 条是最值得记的：**「请求找不到」被当成成功**。这类 bug 不会让请求报错，只会让 Decode 用错的 KV 继续跑。

<a id="ch21"></a>
## 21. 新模块：TENT、store-rs、reshard

### 21.1 TENT

TE 的下一代运行时，与经典 TE 并存，靠环境变量切换：

```628:640:mooncake-transfer-engine/src/transfer_engine.cpp
TransferEngine::TransferEngine(bool auto_discover,
                               const std::vector<std::string>& filter) {
    if (isTransferEngineEnvEnabled("MC_USE_TENT") ||
        isTransferEngineEnvEnabled("MC_USE_TEV1")) {
        use_tent_ = true;
    }
    if (use_tent_) {
        tent_device_filter_ = filter;
    } else {
        impl_ = std::make_shared<TransferEngineImpl>(auto_discover, filter);
```

差异：

| 维度 | 经典 TE | TENT |
|------|------|------|
| 完成结构 | `BatchDesc` / `Slice` 计数 | `Batch` / `TaskInfo` |
| 完成驱动 | 轮询 `getTransferStatus` / eventfd | `ProgressWorker` 后台 + `progressBatch` / `waitTransfer` |
| 提交 | 直接 `submitTransferTask` | 先进 admission queue，`refillDispatchWindow` 控制并发 |
| transport 选择 | 硬编码优先级 lambda | 配置驱动（默认 File: `GDS → IOURING → RDMA`） |
| 取消 | 无 | `cancelTransfer` |

经典 API 通过 `TentCompatibilityTransport` shim 保持兼容（`installTransport` 在 TENT 下是 no-op）。

### 21.2 mooncake-store-rs

Rust 原生重写，不是绑定。设计目标写在架构文档里：

```text
- Keep the public store programming model close to Mooncake
- Reuse Mooncake TE/TENT for the data path
- Avoid a dedicated master on the route hot path
- Keep metadata backends responsible for leases, segments, route policy, handoff, and `MetadataOnly` route persistence
```

不变式是「**稳态请求热路径不得依赖后端往返**」。淘汰策略用 **CLOCK**，与 C++ 侧的 lease-age-band 不同。Python 侧靠 `MOONCAKE_STORE_BACKEND=cpp|rs` 选择后端（`python/mooncake/store/__init__.py:103-129`）。

### 21.3 mooncake-reshard

框架无关的权重/KV-cache 重分片规划库。核心是把重分片从「GPU 地址搬运问题」变成「纯逻辑 N-D 盒覆盖计算问题」：

```text
The plan contains compact N-D overlap regions but no runtime addresses, endpoints,
allocation bounds, leases, or backend request.
```

逻辑规划器不消费 GPU 地址或分配元数据；运行期 `bind_logical_transfer_plan` 再复核 placement identity/digest、几何、地址/分配边界、generation、lease、alias scope，产出真正的 `TransferPlan`。副本选择上：DP 选一个完整 source replica，TP/EP 做 N-D logical-box split/merge，PP 走框架提供的 ownership。

---

## 附：结论与代码位置的对照

### 入口与编排

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| Proxy 请求入口 | `mooncake-wheel/mooncake/vllm_v1_proxy_server.py:258-265` | — |
| 先 P 后 D 的主流程 | `.../vllm_v1_proxy_server.py:213-255` | — |
| 选址纯 round-robin（未接 Conductor） | `.../vllm_v1_proxy_server.py:67-69, 135-153` | `itertools.cycle` |
| 发往 P 的请求改写 | `.../vllm_v1_proxy_server.py:162-191` | `max_tokens=1` |
| Proxy 源自 vLLM toy proxy | `.../vllm_v1_proxy_server.py:1-4` | — |

### Connector 与握手

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| scheduler / worker 按 role 二选一 | `.../mooncake_connector_v1.py:128-141` | — |
| `MooncakeAgentMetadata` 五字段 | `.../mooncake_connector_v1.py:73-82` | — |
| D 声明异步拉取 `(count, True)` | `.../mooncake_connector_v1.py:251-282` | — |
| P 回传 `remote_host/port` + 延迟释放 block | `.../mooncake_connector_v1.py:373-391` | — |
| side channel 端口公式 | `.../mooncake_connector_v1.py:953-959` | `6557 + dp*tp + rank` |
| P 侧 ROUTER / D 侧 REQ | `.../mooncake_connector_v1.py:541-542, 839-842` | `RCVTIMEO=60000` |
| 握手响应 `TRANS_DONE` / `TRANS_ERROR` | `.../mooncake_connector_v1.py:63-64, 568-584` | — |
| 显存注册（TE `batch_register_memory`） | `.../mooncake_connector_v1.py:693-742` | `block_len = nbytes // num_blocks` |
| 三个 layer 钩子全 no-op（非 layer-wise） | `.../mooncake_connector_v1.py:218-228` | — |
| src/dst/lengths 拼装 | `.../mooncake_connector_v1.py:616-672` | — |
| 连续 block 分组（numpy） | `.../mooncake_connector_v1.py:936-951` | — |
| `batch_transfer_sync_write` 调用点 | `.../mooncake_connector_v1.py:674-691` | — |
| P 侧 120s 超时释放 block | `.../mooncake_connector_v1.py:762-784` | `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=120` |
| D 侧失败无重试 | `.../mooncake_connector_v1.py:846-858` | — |

### Transfer Engine

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| `init` / `submitTransfer` / `allocateBatchID` 声明 | `mooncake-transfer-engine/include/transfer_engine.h:124-132, 210-211, 313-317` | — |
| BatchID = `BatchDesc*` 裸指针 | `include/transport/transport.h:178-180` | — |
| `BatchDesc` / `TransferTask` / `Slice` 完成结构 | `include/transport/transport.h:644-763, 549-613, 310-346, 383-456` | — |
| 按 transport 分桶提交 + grouped scatter | `src/multi_transport.cpp:606-723` | — |
| 多协议优先级表 | `src/multi_transport.cpp:1335-1349` | `hylink 5 > hip/maca/musa/shm 4 > cxl 3 > rdma 2 > tcp 1` |
| GPU-IPC 同机门控 | `src/multi_transport.cpp:1350-1373` | `isLocalIpcReachableTarget` |
| transport 安装全表 | `src/multi_transport.cpp:1100-1272` | 20 种 |
| RDMA 切片与 watermark flush | `src/transport/rdma_transport/rdma_transport.cpp:1880-1893, 2037-2169` | `slice_size=65536`、`kSubmitWatermark=512` |
| 切片长度 = min(block, 源/目标 MR 剩余) | `.../rdma_transport.cpp:175-192` | — |
| worker 忙轮询 CQ | `src/transport/rdma_transport/worker_pool.cpp:2038-2044` | `rdma_worker_idle_spin_us` |
| 失败 slice redispatch | `.../worker_pool.cpp:1570-1819` | `retry_cnt=9` |
| eventfd 批完成通知 | `src/multi_transport.cpp:104-110, 330-426` | RFC #5164 |
| 全局参数表 | `include/config.h:53-93, 164` | `max_wr=256`、`num_qp_per_ep=2`、`max_cqe=4096` |
| metadata 插件（etcd/redis/http） | `src/transfer_metadata_plugin.cpp:787-858` | — |
| P2P handshake 模式 | `src/transfer_metadata.cpp:314-351, 1371-1395` | `P2PHANDSHAKE` |
| `GetResult` 区分 kNotFound / kUnavailable | `include/transfer_metadata.h:45-55` | — |
| TENT 切换 | `src/transfer_engine.cpp:628-640, 816-827` | `MC_USE_TENT` / `MC_USE_TEV1` |
| TENT admission queue | `tent/src/runtime/transfer_engine_impl.cpp:3522-3579` | — |
| TENT transport selector | `tent/include/tent/runtime/transport_selector.h:15-49` | `GDS → IOURING → RDMA` |

### Store

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| `Put` / `BatchPut` / `Get` / `BatchGet` 签名 | `mooncake-store/include/client_service.h:324-347, 169-179` | — |
| `Slice` 与上下限 | `mooncake-store/include/types.h:481-488` | `kMinSliceSize=64`、`kMaxSliceSize=16MiB-16` |
| `split_into_slices` | `mooncake-store/src/client_buffer.cpp:208-225` | — |
| `ReplicateConfig` | `mooncake-store/include/replica.h:112-135` | — |
| `Client::Put` 路径 | `mooncake-store/src/client_service.cpp:2201-2375` | — |
| 副本写「先全提交再统一等」 | `mooncake-store/src/client_service.cpp:5529-5550` | — |
| `PutStart` → `AllocateAndInsertMetadata` → `InsertMetadata` | `mooncake-store/src/master_service.cpp:5451-5534, 5250-5279, 5180-5248` | — |
| 分配失败触发驱逐 | `mooncake-store/src/master_service.cpp:5020-5029` | `NO_AVAILABLE_HANDLE` |
| `PutEnd` 四项校验 | `mooncake-store/src/master_service.cpp:5536-5655` | — |
| 分配策略族 | `mooncake-store/include/allocation_strategy.h:410, 603, 722, 771, 800` | `kMaxRetryLimit=100`、`kCandidateMultiplier=6` |
| Lease 分桶淘汰索引 | `mooncake-store/include/metadata/lease_eviction_index.h:3-12` | 读不改桶位 |
| `SkipReason` 枚举 | `mooncake-store/include/eviction/policy.h:53-69` | — |
| 淘汰水位与 TTL | `mooncake-store/include/types.h:95-116` | `hwm=0.90`、`ratio=0.05`、lease 10s、soft pin 30min |
| 驱逐主循环 | `mooncake-store/src/master_service.cpp:9727-9830` | — |
| `RedisDurabilityProfile` | `mooncake-store/src/config/redis_connection_config.h:11-23` | `MC_REDIS_DURABILITY_PROFILE` |
| WAIT + WAITAOF 确认 | `mooncake-store/include/ha/kv/redis_write_ack.h:47-79` | 严格相等才通过 |
| persistent 策略不得弱化 | `mooncake-store/src/ha/kv/redis_ha_kv_backend.cpp:339-349` | — |
| leader ack 预算 < TTL/2 | `.../redis_leader_coordinator.cpp:688-701` | — |
| Batch OpLog 快照（opt-in） | `mooncake-store/include/ha/snapshot/batch_oplog/batch_oplog_snapshot_coordinator.h:19-44` | `600s`、`1000000` 对象/chunk |
| `CommitBatch` 原子封组 | `mooncake-store/include/ha/oplog/ordered_oplog_writer.h:90-98` | `max_entries_per_batch=1024` |

### Conductor

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| 启动流程 | `mooncake-conductor/src/main.cpp:41-80` | HTTP 13333、RPC 13334 |
| ZMQ live 严格 3 帧 | `mooncake-conductor/src/zmq/zmq_client.cpp:256-286` | seq = 8 字节大端 |
| replay 请求 2 帧 / 响应 3-4 帧 | `mooncake-conductor/src/zmq/zmq_client.cpp:666-721` | — |
| payload 三种解码 | `mooncake-conductor/src/zmq/zmq_client.cpp:396-417` | vLLM / SGLang / Mooncake |
| 序列缺口检测与 `MarkStale` | `mooncake-conductor/src/zmq/zmq_client.cpp:304-325, 615-640` | — |
| HTTP 只说 msgpack | `mooncake-conductor/src/kvevent/event_manager.cpp:30-32` | — |
| 5 个 HTTP 端点 | `mooncake-conductor/src/kvevent/event_manager.cpp:1111-1355` | — |
| RPC 与 HTTP 共享 service | `mooncake-conductor/src/kvevent/rpc_service.cpp:7-14` | — |
| `PrefixCacheTable::Query` 唯一生产调用点 | `mooncake-conductor/src/kvevent/conductor_service.cpp:68-89` | — |
| Store master 的 KV 事件 PUB | `mooncake-store/src/kv_event/kv_event_publisher.cpp:100-133, 428-442` | `--kv_events_bind_endpoint` |
| hash 黄金向量测试 | `mooncake-conductor/tests/fixtures/hash_golden_vectors.json` | `verify_fixture_against_vllm.py` |

### 新模块

| 结论 | 代码位置 |
|------|------|
| store-rs 定位与热路径不变式 | `mooncake-store-rs/README.md:1-10`、`docs/source/design/store/store-rs/architecture.md:5-33` |
| Python 后端选择 | `python/mooncake/store/__init__.py:103-129` |
| reshard 无地址 N-D 规划 | `mooncake-reshard/README.md:1-22, 123-145` |
| reshard 运行期绑定 | `mooncake-reshard/README.md:223-245` |

`LLM Infra` · `Mooncake` · `PD Disaggregation` · `KV Cache`
