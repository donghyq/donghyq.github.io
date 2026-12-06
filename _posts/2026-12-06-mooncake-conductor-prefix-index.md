---
layout: post
title: "Mooncake Conductor 前缀索引拆解：从一次 query 看 KV 感知路由"
date: 2026-12-06 10:00:00 +0800
categories: [LLM Infra, Mooncake]
tags: [mooncake, conductor, kv-cache, prefix-cache, pd-disaggregation, routing]
description: "照着 mooncake-conductor 的 C++ 源码拆一遍全局前缀索引：四层 tier 怎么表达归属、hash 链为什么必须逐位复现引擎、单候选的嵌套游标和多候选的 4-bit 掩码为什么是两套实现，以及分块探测与惰性 hash 链在长 context 下省掉了什么。"
toc: true
---

## 太长不看（TL;DR）

Conductor 是 Mooncake 的全局前缀索引服务，订阅各引擎与 Store 的 KV 事件，回答「这段 prompt 的 KV 在谁的哪一层」。下面按源码拆四部分：索引长什么样，一次 query 怎么算，hash 链为什么是整个系统最脆弱的一环，以及几个容易读错的边界。仓库口径给代码位置（文末有对照表）。

1. **归属是四层 tier 的集合，不是布尔值**。同一个 block hash 下挂着 `device` / `cpu_local` / `cpu_share` / `disk` 四组 owner，前两层是引擎私有，后两层是 Store 共享；`TierOwner` 用 `variant` 表达「存储介质不蕴含其他引擎可访问」。
2. **hash 链必须逐位复现引擎**。vLLM v1 的 `sha256` 算法在 C++ 里逐字节复刻了 CPython Pickle protocol-5（含 64KiB framing 与 MEMOIZE opcode），投影口径是 `low64_be`；SGLang 是 `first64_be`。事件侧和查询侧的投影口径只要差一位，索引就全废。
3. **单候选和多候选是两套独立实现**。单候选用一个单调游标走四层嵌套谓词（`device ⊂ cpu_local ⊂ cpu_share ⊂ disk`），多候选用 4-bit 掩码加四个深度游标。两者语义等价，但代码不共享，这是维护上的隐患。
4. **长 context 的开销主要靠「不算」省掉**。分块探测从 8 块指数增长到 512 块，一旦某块未命中就 stall，尾部 block 永不哈希；hash 在锁外算，锁内只做 `contains()` 查表。
5. **查询全程只拿读锁**。`write_order` 这条 LRU 链只在写入时 `TouchOrder`，查询不更新顺序，所以路由这种读多写少的场景可以并发跑。

---

**Part I — 索引长什么样**

1. [Conductor 在 Mooncake 里的位置](#ch1)
2. [四层 tier 与三种 owner](#ch2)
3. [ContextState：一个 context 的全部状态](#ch3)

**Part II — 一次 query 的完整路径**

4. [Query 的十个步骤](#ch4)
5. [分块探测：8 → 512 的指数增长](#ch5)
6. [单候选：一个游标走四层](#ch6)
7. [多候选：4-bit 掩码与深度游标](#ch7)

**Part III — hash 链与投影口径**

8. [为什么必须逐位复现](#ch8)
9. [惰性 hash 链省了什么](#ch9)

**Part IV — 边界与代价**

10. [几个容易读错的地方](#ch10)
11. [容量淘汰与并发模型](#ch11)

---

<a id="ch1"></a>
## 1. Conductor 在 Mooncake 里的位置

Mooncake 有两个互不阻塞的平面。**数据面**是 Transfer Engine 真的搬 KV 字节（RDMA），**控制面**是 Conductor 告诉路由方「这段 prefix 在谁那里命中最多」。

```text
                          ┌──────────── 控制面（异步旁路）────────────┐
   引擎 / Store ──KV event──▶  Conductor  ──query──▶  路由器
   (ZMQ PUB)                │  前缀索引                  (选实例)      │
                          └──────────────────────────────────────────┘
                                                    │
   客户端 ──▶ Proxy ──▶ Prefill ──KV──▶ Decode ──▶ 客户端
                          │                    │
                          └──── 数据面（同步）────┘
                               Transfer Engine
```

Conductor 自身不存任何 KV 字节，只存「`block hash → 谁持有哪一层`」的映射。它的输入是 ZMQ 事件流，输出是每个实例每个 dp rank 在四个 tier 上的可复用 token 数。

值得先说清一个现状：仓库里的示例代理 `mooncake-wheel/mooncake/vllm_v1_proxy_server.py` 是从 vLLM 的 `toy_proxy_server.py` 拷来的，用的是 round-robin，**并没有接 Conductor**。Conductor 服务本身是完整的（有 HTTP 与 coro_rpc 双通道、C++/C/Go/Rust 四套客户端），但路由接入要自己接。

<a id="ch2"></a>
## 2. 四层 tier 与三种 owner

### 2.1 四层 tier

```cpp
// mooncake-conductor/include/conductor/prefixindex/types.h:36
// Device memory is platform-independent: GPU, NPU, or another accelerator.
enum class StorageTier { kDevice, kCpuLocal, kCpuShare, kDisk };
```

| tier | 物理含义 | 谁能读 | 事件来源的 medium |
|------|------|------|------|
| `kDevice` | GPU/NPU 显存 | 只有该实例自己 | `gpu` |
| `kCpuLocal` | 引擎本地 CPU offload 层 | 只有该实例自己 | `cpu` / `cpu_pinned` |
| `kCpuShare` | Mooncake Store 共享层 | **所有实例** | Store 事件 |
| `kDisk` | 磁盘 | 视 owner 类型而定 | `disk` |

前两层是引擎私有，后两层是共享。这个区分是路由决策的基础：`device` 命中意味着可以直接跳过 prefill，`cpu_share` 命中意味着需要预热。

### 2.2 三种 owner

```cpp
// types.h:38-56
struct EngineOwner {
    std::string source_stream;
    std::string instance_id;
    int64_t dp_rank = 0;
    auto operator<=>(const EngineOwner&) const = default;
};

struct SharedObjectOwner {
    std::string source_stream;
    std::string backend_id;
    std::string object_id;
    auto operator<=>(const SharedObjectOwner&) const = default;
};

// A storage medium does not imply that another engine can access it.
using TierOwner = std::variant<EngineOwner, SharedObjectOwner>;
```

那句注释是整个设计的要点：**同样是 disk，引擎私有的和 Store 共享的是两种 owner**。`disk_owners` 用 `variant` 而不是单一类型，就是为了在查询时能区分「这台机器的磁盘」和「大家都读得到的磁盘」。

### 2.3 BlockPresence：一个 hash 的归属集合

```cpp
// include/conductor/prefixindex/prefix_indexer.h:30
struct BlockPresence {
    std::set<EngineOwner> device_owners;
    std::set<EngineOwner> cpu_local_owners;
    // vLLM CPU-tier store announcements per owner. vLLM's offloading
    // connector re-announces a hash once per chunk that contains it and fans a
    // chunk eviction out to all of the chunk's hashes, so an owner leaves
    // cpu_local_owners only when its last announcement is removed.
    std::map<EngineOwner, uint32_t> cpu_local_refs;
    std::set<SharedObjectOwner> cpu_share_owners;
    std::set<TierOwner> disk_owners;

    bool Empty() const { /* 四组全空 */ }
};
```

`cpu_local_refs` 这个引用计数是应对 vLLM offloading connector 的：它按 chunk 重复 announce 同一个 hash，淘汰时又按 chunk 扇出删除。如果不计数，一个 chunk 被淘汰就把整个 owner 摘掉，会丢命中。

<a id="ch3"></a>
## 3. ContextState：一个 context 的全部状态

```cpp
// include/conductor/prefixindex/prefix_indexer.h:53
struct ContextState {
    explicit ContextState(HashProfile registered_profile,
                          size_t block_limit = kDefaultMaxBlocks)
        : profile(std::move(registered_profile)), max_blocks(block_limit) {}

    // Lock order is global context-map mutex, then this mutex. Code holding
    // this mutex must never reacquire the global mutex.
    mutable std::shared_mutex mutex;
    const HashProfile profile;
    std::map<std::string, std::set<int64_t>> instance_ranks;
    std::map<std::string, std::map<int64_t, common::PublisherKind>>
        instance_publishers;
    std::unordered_map<ProjectedPrefix, BlockPresence> blocks;

    // Store order: newest prefix at the front, oldest at the back. Query does
    // not update this order, so read-only queries can keep a shared lock.
    std::list<ProjectedPrefix> write_order;
    std::unordered_map<ProjectedPrefix, std::list<ProjectedPrefix>::iterator>
        order_pos;
    const size_t max_blocks;
    int64_t evicted_by_capacity = 0;
    // Allocated only for contexts requiring grouped KV matching.
    std::shared_ptr<HybridIndex> hybrid;
};
```

几个设计点：

- **`ContextKey` 是 `tenant_id + model_name + lora_name + block_size`**，所以多租户、多 LoRA、不同 block_size 的配置天然隔离在不同 `ContextState` 里。
- **`profile` 是 `const`**。注册后不可变，所以查询时可以放心在锁外用它建 hash 策略。
- **`write_order` 是侵入式 LRU**：`list` + `unordered_map<prefix, iterator>`，移动到头部用 `splice`，O(1) 且不分配。查询不碰它，这是读锁可行的前提。
- **`hybrid` 只在需要 grouped KV 时才分配**。普通稠密 context 完全不建它，走平面 `blocks` map，零额外开销。

`kDefaultMaxBlocks = 200000`，即每 context 默认 20 万个 block。

---

<a id="ch4"></a>
## 4. Query 的十个步骤

`PrefixCacheTable::Query`（`src/prefixindex/prefix_indexer.cpp:933`）输入是 `ContextKey` + `token_ids` + 可选 `cache_salt` / `instance_filter`，输出是 `map<instance_id, CacheHitResult>`。

```text
① LoadContextState          shared_lock(context_map_mutex_)
② hybrid 分流                有 HybridIndex 则整段转交
③ CreateHashStrategy        锁外，用 const profile
④ CreateChain               锁外，建惰性 hash 链
⑤ queried_tokens            sglang_bigram 时取 size-1
⑥ 解析 instance_filter       持锁拷贝 selected_instances
⑦ 分块探测 8→512             哈希锁外、contains 锁内
⑧ 持 state->mutex 读锁
⑨ 候选数分流                >1 走多候选，否则单候选
⑩ MatchedTokens 截断        SGLang 尾部 partial block
```

第 ⑤ 步容易被忽略：

```cpp
// prefix_indexer.cpp:966
// Reusable logical KV positions carried by this query. The bigram chains
// hash token pairs, so n raw tokens cover n - 1 positions and the chain is
// built over that length. Capping at the raw count there would still let a
// full match report one position no indexed block holds.
const size_t queried_tokens =
    (state->profile.strategy == "sglang_bigram" && !token_ids.empty())
        ? token_ids.size() - 1
        : token_ids.size();
```

bigram 链哈希的是 token 对，所以 n 个原始 token 只覆盖 n−1 个逻辑位置。

第 ⑥ 步先持锁把 rank 集合**拷贝**出来再探测，注释说明了原因：探测过程会反复释放和重获 `state->mutex`，直接引用会悬空。

<a id="ch5"></a>
## 5. 分块探测：8 → 512 的指数增长

```cpp
// prefix_indexer.cpp:994
// Probe indexed block presence in chunks. Hashing runs outside the lock;
// each chunk holds a shared lock only for table lookups.
constexpr size_t kProbeChunkMin = 8;
constexpr size_t kProbeChunkMax = 512;
size_t chunk = kProbeChunkMin;
size_t probe_depth = 0;
bool probe_stalled = false;
while (!probe_stalled && probe_depth < block_count) {
    const size_t chunk_end = std::min(probe_depth + chunk, block_count);
    chunk = std::min(chunk * 2, kProbeChunkMax);
    // Compute hashes without holding state.mutex; retain any error for the
    // final check below.
    for (size_t i = probe_depth; i < chunk_end; ++i) {
        if (chain->At(i, &chain_error) == nullptr) {
            probe_stalled = true;
            break;
        }
    }
    std::shared_lock probe_lock(state->mutex);
    while (probe_depth < chunk_end) {
        const HashBlock* hashed = chain->At(probe_depth, &chain_error);
        if (hashed == nullptr ||
            !state->blocks.contains(hashed->projected)) {
            probe_stalled = true;
            break;
        }
        ++probe_depth;
    }
}
```

三件事：

1. **哈希在锁外算**（`:1006-1011`）。SHA-256 很贵，绝不能持锁算。锁内只做 `contains()` 查表。
2. **chunk 从 8 指数增长到 512**。命中短 prefix 时算 8 个 hash 就 stall；命中长 prefix 时摊销掉加解锁开销。
3. **探测只判存在性，不判 tier**。`contains()` 返回 true 只说明「这个 block 在索引里」，至于是 device 还是 disk 留给后面判。

探测的结果 `probe_depth` 是「索引里连续存在的最长前缀深度」，它是后续游标的上界。

<a id="ch6"></a>
## 6. 单候选：一个游标走四层

候选数恰好为 1（一个 instance 的一个 dp rank）时走这条路径。

```cpp
// prefix_indexer.cpp:1041
// Hashes needed by the probe are memoized, so the final read-locked walk
// performs only vector access and indexed lookups.
auto advance_cursor = [&](size_t& cursor, const auto& present) {
    while (cursor < block_count) {
        const HashBlock* hashed = chain->At(cursor, &chain_error);
        if (hashed == nullptr) {
            cursor = block_count;  // stall every remaining walk
            return;
        }
        auto block = state->blocks.find(hashed->projected);
        if (block == state->blocks.end() || !present(block->second)) {
            break;
        }
        ++cursor;
    }
};
```

四层谓词是**嵌套**的：

```cpp
// prefix_indexer.cpp:1070-1108（节选）
auto device_present = [&](const BlockPresence& block) {
    return engine_present(block.device_owners);
};
auto local_present = [&](const BlockPresence& block) {
    return device_present(block) || engine_present(block.cpu_local_owners);
};
auto shared_present = [&](const BlockPresence& block) {
    return !block.cpu_share_owners.empty() || local_present(block);
};
// 第四层：shared_present || accessible(disk_owners)
```

```text
device ⊂ cpu_local ⊂ cpu_share ⊂ disk
   │          │           │          │
   └──────────┴───────────┴──────────┘
      同一个 cursor 单调前进，永不回退
      → 四层各扫一次前缀，而不是四次
```

因为 `local_present` 的定义里已经包含 `device_present`，所以游标不回退是安全的：**device 命中的块自动满足 cpu_local**。这比「四层各扫一遍」省 4 倍遍历。

第四层的 `accessible` 处理 `variant`：

```cpp
// prefix_indexer.cpp:1081
auto accessible = [&](const std::set<TierOwner>& owners) {
    return std::any_of(
        owners.begin(), owners.end(), [&](const TierOwner& owner) {
            const auto* engine = std::get_if<EngineOwner>(&owner);
            return !engine || (engine->instance_id == instance_id &&
                               engine->dp_rank == rank);
        });
};
```

`!engine` 表示这是 `SharedObjectOwner`，**所有实例都能读**；是 `EngineOwner` 则必须 instance + rank 都匹配。

最后每层用 `MatchedTokens` 换算 token 数：

```cpp
// prefix_indexer.cpp:213
// Tokens reusable from a matched run of blocks. The SGLang chains end in a
// partial block, so a run that reaches the last block covers only the tokens
// the query actually carries. Reporting a whole block there would hand the
// router reusable tokens that no indexed block holds, and the engine would
// then skip recomputing slots whose KV belongs to some other request.
int64_t MatchedTokens(size_t block_count, int64_t block_size,
                      size_t queried_tokens) {
    const int64_t queried = /* 饱和到 int64 */;
    return std::min(TokensForBlocks(block_count, block_size), queried);
}
```

`min` 是为了修 SGLang 尾部 partial block：按整块上报会让路由器拿到索引里其实没有的可复用 token，引擎就会跳过重算那些槽位，导致 KV 错配到别的请求。

<a id="ch7"></a>
## 7. 多候选：4-bit 掩码与深度游标

候选数 > 1 时走 `MatchMultipleCandidates`（`prefix_indexer.cpp:231`）。这是完全独立的另一套实现。

### 7.1 首块缺失快速返回

```cpp
// prefix_indexer.cpp:237
// No tier can extend a prefix whose first block is absent. Preserve
// registered zero-hit ranks without allocating the owner projection.
const HashBlock* first =
    block_count == 0 ? nullptr : chain.At(0, chain_error);
if (first == nullptr || !state.blocks.contains(first->projected)) {
    // 填零后直接返回，不建任何索引
}
```

首块不在索引里，任何 tier 都不可能延伸。**注意它仍然把注册过的 rank 填零返回**，而不是返回空 map——调用方能区分「没注册」和「注册了但零命中」。

### 7.2 候选结构与掩码语义

```cpp
// prefix_indexer.cpp:255
struct Candidate {
    const std::string* instance_id;
    int64_t rank;
    uint8_t active = 0xf;
    std::array<size_t, 4> depths{};
};
```

`active` 的四个 bit 对应四个 tier，`depths[tier]` 是该 tier 的深度游标。掩码取值：

| 掩码 | 二进制 | 含义 | 何时打上 |
|------|------|------|------|
| `0xf` | `1111` | device + local + share + disk 全推进 | 命中 `device_owners` |
| `0xe` | `1110` | local + share + disk | 命中 `cpu_local_owners` |
| `0xc` | `1100` | share + disk | 存在 `cpu_share_owners` |
| `0x8` | `1000` | 仅 disk | 命中 `disk_owners` |

**掩码就是第 6 节嵌套语义的位展开**。`0xf` 覆盖全部四层，因为 device 命中蕴含下层全命中。

### 7.3 逐深度推进与 gap 不可续

```cpp
// prefix_indexer.cpp:384
for (size_t offset = 0; offset < active_candidates.size();) {
    const size_t i = active_candidates[offset];
    auto& candidate = candidates[i];
    // A tier cannot resume matching after a gap. Each bit denotes
    // the cumulative prefix available at that tier or above.
    candidate.active &= presence[i];
    if (candidate.active == 0) {
        active_candidates[offset] = active_candidates.back();
        active_candidates.pop_back();
        continue;
    }
    for (size_t tier = 0; tier < candidate.depths.size(); ++tier) {
        if (candidate.active & (1 << tier)) {
            candidate.depths[tier] = depth + 1;
        }
    }
    ++offset;
}
```

`active &= presence` 是关键：**某层一旦出现空洞，该层永不复位**。一个 block 在 disk 上有但在 share 上没有，share 那一层就永久停住，后面即使又有 share 也不能续上——因为前缀必须连续。

`active == 0` 的候选用 swap-and-pop 移出活跃集，O(1)。

### 7.4 自适应的 owner 查找策略

```cpp
// prefix_indexer.cpp:269
// Skip the hash-map projection index when a single instance or a small
// candidate set is selected, or when the first block holds too few engine
// owners to amortize building the map: direct checks avoid map allocation
// and hashing overhead while still scanning each block's owners at most
// once and stopping as soon as every active candidate hits device.
constexpr size_t kDirectCandidateThreshold = 4;
const bool single_instance = selected_instances.size() == 1;
const auto& first_owners = state.blocks.at(first->projected);
const size_t first_engine_owners = first_owners.device_owners.size() +
                                   first_owners.cpu_local_owners.size() +
                                   first_owners.disk_owners.size();
const bool use_hash_index = !single_instance &&
                            candidate_count > kDirectCandidateThreshold &&
                            first_engine_owners > kDirectCandidateThreshold;
```

三个条件同时满足才建 `unordered_map<instance_id, unordered_map<rank, idx>>` 投影索引，否则直接线性扫。阈值是 4——小场景下建 map 的开销超过收益。

### 7.5 一个容易读错的提前退出

```cpp
// prefix_indexer.cpp:319
auto scan_owners = [&](auto&& lookup) {
    for (const auto& owner : owners.device_owners) {
        const size_t idx = lookup(owner);
        if (idx != candidate_count) {
            mark_candidate(idx, 0xf);
            if (remaining_device == 0) return;   // ← 整个 scan_owners 返回
        }
    }
    for (const auto& owner : owners.cpu_local_owners) { /* 0xe */ }
    // ... disk
};
```

一旦所有活跃候选都在 device 上命中，`scan_owners` 直接返回，**跳过了 cpu_local 和 disk 的扫描**。这是正确的：device 命中打的是 `0xf`，已经覆盖全部四层，再扫下层不会改变任何 bit。但读代码时很容易以为这是 bug。

---

<a id="ch8"></a>
## 8. 为什么必须逐位复现

Conductor 索引的 key 是 block hash，而 hash 是引擎算的。**查询侧必须逐位复现引擎的算法**，否则索引永远命中不了。这是 `hash_strategy.cpp`（1257 行）全部的意义。

### 8.1 vLLM v1 的链式结构

```text
root_digest = SHA256(codec(python_hash_seed))
                    │
   ┌────────────────┴────────────────┐
   │  block 0                        │
   │  bytes = codec(parent=root,     │
   │                tokens[0:16],    │
   │                lora?, salt?)    │  ← salt 只作用于 block 0
   │  digest₀ = SHA256(bytes)        │
   │  projected₀ = low64_be(digest₀) │
   └────────────────┬────────────────┘
                    │ parent = digest₀（32 字节全量）
   ┌────────────────▼────────────────┐
   │  block 1 ... block N           │
   └─────────────────────────────────┘
```

注意 `parent` 传的是**完整 32 字节 digest**，而索引 key 用的是投影后的 64 位。

### 8.2 两种 value codec

```cpp
// hash_strategy.cpp:441
const VllmValueCodec* CodecForAlgorithm(std::string_view algorithm) {
    static const CborVllmCodec kCborCodec;
    static const PickleVllmCodec kPickleCodec;
    if (algorithm == "sha256_cbor") return &kCborCodec;
    if (algorithm == "sha256") return &kPickleCodec;
    return nullptr;
}
```

- `sha256_cbor`：Canonical CBOR 编码 `[parent, [tokens], extras]`
- `sha256`：**逐字节复刻 CPython Pickle protocol-5**

第二种是整个项目最脆弱的地方。Pickle 编码器要处理 64KiB framing、`MEMOIZE` opcode、`STOP`、以及 `Checkpoint()` 镜像 `Pickler.save()` 的每个入口：

```cpp
// hash_strategy.cpp:417
void EncodeBlock(const VllmBlockValues& values,
                 std::vector<uint8_t>* out) const override {
    PickleStream stream;
    stream.WriteRaw(kPickleProto);
    stream.WriteRaw(kPickleProtocol5);

    // Outer (parent, tokens, extras) tuple: TUPLE3.  Each Checkpoint()
    // mirrors Pickler.save() entry for the corresponding value.
    stream.Checkpoint();  // save((parent, tokens, extras))
    stream.Checkpoint();  // save(parent bytes)
    PickleEncodeBytes(values.parent_digest, &stream);
    stream.Checkpoint();  // save(token tuple)
    PickleEncodeTokenTuple(values.token_ids, &stream);
    stream.Checkpoint();  // save(extras)
    PickleEncodeExtras(values, &stream);
    stream.Write(kPickleTuple3);
    stream.Write(kPickleMemoize);

    stream.Write(kPickleStop);
    stream.Finish();
    *out = stream.bytes();
}
```

正确性靠黄金向量测试保障：`tests/fixtures/hash_golden_vectors.json` 配 `verify_fixture_against_vllm.py`，C++ 与真实 Python 端逐位比对。

### 8.3 投影口径必须两边一致

查询侧（`hash_strategy.cpp:674`）：

```cpp
ProjectedPrefix ProjectDigest(
    const std::array<uint8_t, kSha256DigestSize>& digest) {
    uint64_t value = 0;
    for (size_t index = digest.size() - sizeof(value); index < digest.size();
         ++index) {
        value = (value << 8) | digest[index];
    }
    return ProjectedPrefix{value};
}
```

事件侧（`event_handler.cpp:107`）：

```cpp
std::string NormalizeExternalHash(const zmq::ExternalHash& external_hash,
                                  prefixindex::ProjectedPrefix* output) {
    if (const auto* integer = std::get_if<uint64_t>(&external_hash)) {
        output->value = *integer;
        return "";
    }
    const auto& bytes = std::get<std::vector<uint8_t>>(external_hash);
    if (bytes.size() < 8) {
        return "binary hash must contain at least eight bytes";
    }
    uint64_t projected = 0;
    for (size_t index = bytes.size() - 8; index < bytes.size(); ++index) {
        projected = (projected << 8) | bytes[index];
    }
    output->value = projected;
    return "";
}
```

两边都是**末 8 字节大端**（`low64_be`）。SGLang 走的是 `first64_be`（首 8 字节），两条链的投影方向不同，不能混用。

<a id="ch9"></a>
## 9. 惰性 hash 链省了什么

```cpp
// include/conductor/prefixindex/hash_strategy.h:25
// A lazily-evaluated block-hash chain. Blocks are hashed on demand: asking
// for block i hashes (and caches) every block up to i, so a caller that
// stops early — e.g. a prefix-index walk whose cursors have all stalled —
// never pays for the untouched tail.
class HashChain {
   public:
    virtual ~HashChain() = default;
    virtual size_t BlockCount() const = 0;
    virtual size_t ComputedCount() const = 0;
    virtual const HashBlock* At(size_t index, std::string* error) = 0;
};
```

实现是「求到哪算到哪」：

```cpp
// hash_strategy.cpp:748（VllmV1HashChain::At）
while (computed_.size() <= index) {
    const size_t block_index = computed_.size();
    const bool has_salt = block_index == 0 && cache_salt_.has_value() &&
                          !cache_salt_->empty();
    const VllmBlockValues values{
        .parent_digest = parent_,
        .token_ids = token_ids_.subspan(block_index * block_size_, block_size_),
        .lora_name = has_lora ? &lora_name_ : nullptr,
        .cache_salt = has_salt ? &*cache_salt_ : nullptr,
    };
    codec_->EncodeBlock(values, &encoded_);
    // SHA-256 → ProjectDigest → parent_ = digest → push_back
}
return &computed_[index];
```

**收益量化**：128K token、`block_size=16` 是 8000 个 block。全量哈希是 8000 次 SHA-256 + 编码。如果 prefix 只在前 100 块命中，探测阶段在第 8 块（第一个 chunk）就 stall，实际只算 8 次。差 1000 倍。

两个细节：

- `cache_salt` **只作用于 block 0**（`block_index == 0`），`lora_name` 作用于每一块。
- `encoded_` 缓冲在构造时 `reserve(64 + block_size_ * 9)` 一次，跨 block 复用，避免每块一次分配。

---

<a id="ch10"></a>
## 10. 几个容易读错的地方

### 10.1 探测阶段不判 tier

`state->blocks.contains(hashed->projected)` 只判存在性。所以探测出来的 `probe_depth` 是「四层里最深的那个 tier 连续存在的深度」，**不代表 device 命中了这么深**。tier 细判在第 6/7 节单独做。

### 10.2 单候选与多候选不共享代码

两套实现的语义完全等价（嵌套谓词 ≡ 掩码位展开），但不共享任何代码。改一边的谓词逻辑忘了改另一边，就是隐蔽的语义分叉。测试覆盖要靠 `tests/prefix_indexer_test.cpp`（1893 行）里的对拍用例。

### 10.3 `candidate_count > 1` 的含义

不是「实例数 > 1」，而是「所有实例的 dp_rank 总数 > 1」。一个实例配 4 个 dp rank 也会走多候选路径。

### 10.4 `longest_match_tokens` 就是 `disk`

```cpp
// prefix_indexer.cpp:1119
result.longest_match_tokens = result.disk;
```

disk 是最深的 tier，所以它的值恒等于各层最大值。这个字段不是独立算出来的。

### 10.5 `use_hash_index` 的 `first_engine_owners` 统计口径

```cpp
const size_t first_engine_owners = first_owners.device_owners.size() +
                                   first_owners.cpu_local_owners.size() +
                                   first_owners.disk_owners.size();
```

`disk_owners` 是 `set<TierOwner>`，里面可能混着 `SharedObjectOwner`，但这个启发式只关心「owner 数量够不够多」，不关心类型，所以不影响正确性。

<a id="ch11"></a>
## 11. 容量淘汰与并发模型

### 11.1 批量淘汰到 0.9 水位

```cpp
// prefix_indexer.cpp:184
void EvictIfOverCapacity(ContextState& state) {
    if (state.max_blocks == 0 || state.blocks.size() <= state.max_blocks) {
        return;
    }
    const size_t target =
        static_cast<size_t>(state.max_blocks * kEvictTargetRatio);
    while (state.blocks.size() > target && !state.write_order.empty()) {
        const ProjectedPrefix oldest = state.write_order.back();
        state.write_order.pop_back();
        state.order_pos.erase(oldest);
        state.blocks.erase(oldest);
        ++state.evicted_by_capacity;
    }
    LOG_EVERY_N(WARNING, 100) << "...";
}
```

一次砍到 90% 而不是砍到刚好不超，避免每次写都触发淘汰的抖动。日志用 `LOG_EVERY_N` 限流，并明确写了「capacity eviction can reduce reported cache coverage」——**容量淘汰会降低上报的命中率**，这个副作用是显式承认的。

### 11.2 两级锁与锁序

```text
context_map_mutex_ (PrefixCacheTable 级，shared_mutex)
        ↓ 锁序固定：先 map，后 state
state->mutex      (ContextState 级，shared_mutex)
```

`ContextState` 的注释写得很硬：

> Lock order is global context-map mutex, then this mutex. Code holding this mutex must never reacquire the global mutex.

查询路径的加锁序列是：`shared_lock(map)` 取 `shared_ptr<ContextState>` → **释放** → 锁外建 hash 链 → `shared_lock(state)` 拷贝 `selected_instances` → **释放** → 分块探测（每 chunk 加放一次 `shared_lock(state)`）→ 最后 `shared_lock(state)` 走完游标。

`shared_ptr` 保证 `ContextState` 在整个查询期间存活，即使期间被 `Unregister` 掉也不会悬空。

### 11.3 查询不更新 LRU

`write_order` 只在 `StoreEngine` / `StoreShared` 里 `TouchOrder`。查询全程不碰，所以路由这种「读多写少」的场景可以高并发跑读锁。这是 `ContextState` 注释里那句「Query does not update this order」的全部意义。

代价是淘汰策略不是真 LRU，而是**写入序 FIFO**——一个 block 被查询命中一万次也不会提升它的存活优先级。

---

## 附：结论与代码位置的对照

| 结论 | 代码位置 | 关键常量 |
|------|------|------|
| 四层 tier 与三种 owner | `include/conductor/prefixindex/types.h:36-56` | `kDevice`/`kCpuLocal`/`kCpuShare`/`kDisk` |
| `cpu_local_refs` 引用计数 | `include/conductor/prefixindex/prefix_indexer.h:30` | `map<EngineOwner, uint32_t>` |
| ContextState 与两级锁序 | `include/conductor/prefixindex/prefix_indexer.h:53` | `kDefaultMaxBlocks = 200000` |
| hybrid 分流 | `src/prefixindex/prefix_indexer.cpp:943` | `state->hybrid` |
| bigram 的 `queried_tokens` 修正 | `src/prefixindex/prefix_indexer.cpp:966` | `token_ids.size() - 1` |
| 分块探测与锁外哈希 | `src/prefixindex/prefix_indexer.cpp:994` | `kProbeChunkMin = 8`、`kProbeChunkMax = 512` |
| 单候选嵌套游标 | `src/prefixindex/prefix_indexer.cpp:1043`、`:1058` | `device ⊂ local ⊂ share ⊂ disk` |
| 多候选首块缺失快速返回 | `src/prefixindex/prefix_indexer.cpp:237` | — |
| 4-bit 掩码与深度游标 | `src/prefixindex/prefix_indexer.cpp:255`、`:384` | `0xf`/`0xe`/`0xc`/`0x8` |
| owner 查找的哈希索引启发式 | `src/prefixindex/prefix_indexer.cpp:269` | `kDirectCandidateThreshold = 4` |
| `remaining_device` 提前退出 | `src/prefixindex/prefix_indexer.cpp:319` | — |
| 尾部 partial block 截断 | `src/prefixindex/prefix_indexer.cpp:213` | `min(blocks × block_size, queried)` |
| 批量淘汰到 0.9 水位 | `src/prefixindex/prefix_indexer.cpp:184` | `kEvictTargetRatio = 0.9` |
| 写入序 LRU（查询不更新） | `src/prefixindex/prefix_indexer.cpp:171` | `splice` O(1) |
| 事件侧 hash 归一 | `src/kvevent/event_handler.cpp:107` | `low64_be` |
| 查询侧 hash 投影 | `src/prefixindex/hash_strategy.cpp:674` | `low64_be` |
| Pickle protocol-5 复刻 | `src/prefixindex/hash_strategy.cpp:417` | `kPickleProtocol5` |
| 惰性 hash 链 | `src/prefixindex/hash_strategy.cpp:748` | `computed_` 缓存 |
| hash 黄金向量测试 | `tests/fixtures/hash_golden_vectors.json` | `verify_fixture_against_vllm.py` |

`LLM Infra` · `Mooncake` · `KV Cache`
