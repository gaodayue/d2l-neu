"""
第 12 章随书代码：生产级 LLM Serving 迷你引擎 (Mini-vLLM)
包含：PhysicalBlockAllocator、PageTable (支持 Copy-on-Write)、PrefixCache (引用计数)
      以及 Static Batching vs Iteration-Level Continuous Batching 离散事件对比模拟
运行方式：uv run --no-project --python 3.12 --with torch python llm-book/code/ch12_serving_engine.py
"""

from collections import deque
from dataclasses import dataclass, field
import torch

torch.manual_seed(42)


# ============================================================================
# 1. OS 风格物理显存块池 + 引用计数 (PagedAttention 核心数据结构)
# ============================================================================
class PhysicalBlockAllocator:
    """管理 GPU HBM 上的固定大小物理 KV 块池（等价于 OS 物理页帧分配器）"""

    def __init__(self, num_blocks: int, block_size: int = 16, d_head: int = 32):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks = deque(range(num_blocks))
        self.ref_counts = [0] * num_blocks
        # 真实 PyTorch HBM 物理块张量：[num_blocks, block_size, d_head]
        self.k_pool = torch.zeros(num_blocks, block_size, d_head)
        self.v_pool = torch.zeros(num_blocks, block_size, d_head)

    def alloc(self) -> int:
        if not self.free_blocks:
            raise RuntimeError("GPU KV Block Pool OOM!")
        bid = self.free_blocks.popleft()
        self.ref_counts[bid] = 1
        return bid

    def inc_ref(self, bid: int) -> None:
        assert self.ref_counts[bid] > 0, f"Cannot inc_ref free block {bid}"
        self.ref_counts[bid] += 1

    def free(self, bid: int) -> None:
        assert self.ref_counts[bid] > 0, f"Double free block {bid}"
        self.ref_counts[bid] -= 1
        if self.ref_counts[bid] == 0:
            # LIFO 归还至栈顶（与 OS 物理页帧分配器一致，提高缓存局部性）
            self.free_blocks.appendleft(bid)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self.free_blocks)

    def assert_invariants(self) -> None:
        free_set = set(self.free_blocks)
        assert len(free_set) == len(self.free_blocks)
        for bid, rc in enumerate(self.ref_counts):
            assert (bid in free_set) == (rc == 0)


# ============================================================================
# 2. 基于链式哈希的前缀缓存 (Automatic Prefix Caching) 与 Copy-on-Write 页表
# ============================================================================
class PrefixCache:
    """按整页链式哈希缓存共享 System Prompt 的物理 KV 块，支持引用计数与零拷贝复用"""

    def __init__(self, allocator: PhysicalBlockAllocator):
        self.alloc = allocator
        self.block_size = allocator.block_size
        self.hash_to_bid: dict[tuple, int] = {}
        self.hits = 0
        self.misses = 0

    def match_or_allocate_prefix(self, tokens: list[int]) -> tuple[list[int], int]:
        """返回 (page_table, cached_token_count)：完整块命中时直接 inc_ref 复用"""
        page_table = []
        cached_tokens = 0
        parent_hash = 0
        n_full_blocks = len(tokens) // self.block_size

        for blk_idx in range(n_full_blocks):
            chunk = tuple(tokens[blk_idx * self.block_size : (blk_idx + 1) * self.block_size])
            key = (parent_hash, chunk)
            if key in self.hash_to_bid:
                bid = self.hash_to_bid[key]
                self.alloc.inc_ref(bid)
                self.hits += 1
                cached_tokens += self.block_size
            else:
                bid = self.alloc.alloc()
                # 模拟写入该前缀块的 KV 向量（确定性按 chunk 生成）
                gen = torch.Generator().manual_seed(abs(hash(key)) % (2**31))
                self.alloc.k_pool[bid].normal_(generator=gen)
                self.alloc.v_pool[bid].normal_(generator=gen)
                # 缓存持有一份引用，请求本身持有一份引用
                self.hash_to_bid[key] = bid
                self.alloc.inc_ref(bid)
                self.misses += 1
            page_table.append(bid)
            parent_hash = hash(key)

        # 剩余不足一整页的尾块（私有分配，不进入共享缓存）
        if len(tokens) % self.block_size != 0:
            bid = self.alloc.alloc()
            page_table.append(bid)
        return page_table, cached_tokens

    def release_all_cached(self) -> None:
        for bid in self.hash_to_bid.values():
            self.alloc.free(bid)
        self.hash_to_bid.clear()


@dataclass
class Request:
    req_id: int
    arrival_step: int
    prompt_tokens: list[int]
    output_len: int
    generated: int = 0
    prefill_done_step: int = -1
    finish_step: int = -1
    cached_prefix_tokens: int = 0
    page_table: list[int] = field(default_factory=list)

    @property
    def current_len(self) -> int:
        return len(self.prompt_tokens) + self.generated


def append_token_cow(req: Request, alloc: PhysicalBlockAllocator) -> bool:
    """为解码出的新 token 分配槽位；若尾块被共享 (ref > 1) 则触发 Copy-on-Write"""
    pos = req.current_len  # 新 token 写入位置
    blk_idx = pos // alloc.block_size
    offset = pos % alloc.block_size
    cow_triggered = False

    if blk_idx >= len(req.page_table):
        req.page_table.append(alloc.alloc())
    else:
        bid = req.page_table[blk_idx]
        if alloc.ref_counts[bid] > 1:
            # Copy-on-Write: 复制共享物理块，解除共享引用
            new_bid = alloc.alloc()
            alloc.k_pool[new_bid].copy_(alloc.k_pool[bid])
            alloc.v_pool[new_bid].copy_(alloc.v_pool[bid])
            alloc.free(bid)
            req.page_table[blk_idx] = new_bid
            cow_triggered = True

    bid = req.page_table[blk_idx]
    alloc.k_pool[bid, offset].normal_()
    alloc.v_pool[bid, offset].normal_()
    req.generated += 1
    return cow_triggered


def free_request_blocks(req: Request, alloc: PhysicalBlockAllocator) -> None:
    for bid in req.page_table:
        alloc.free(bid)
    req.page_table.clear()


# ============================================================================
# 3. 离散事件仿真：Static Batching vs Iteration-Level Continuous Batching
# ============================================================================
def build_workload() -> list[Request]:
    """16 个异构长度请求：共享 2 种 128-token System Prompt，输出长度跨度 5 ~ 44 tokens"""
    sys_a = list(range(100, 228))  # 128 tokens (8 个完整块)
    sys_b = list(range(300, 428))  # 128 tokens (8 个完整块)
    out_lens = [6, 40, 8, 12, 36, 5, 14, 44, 7, 10, 32, 6, 18, 38, 9, 11]
    extra_prompt_lens = [24, 38, 16, 28, 46, 18, 26, 42, 16, 32, 22, 30, 36, 18, 24, 20]
    reqs = []
    for i in range(16):
        sys_p = sys_a if i % 4 != 3 else sys_b
        user_p = [1000 + i * 100 + j for j in range(extra_prompt_lens[i])]
        reqs.append(Request(
            req_id=i,
            arrival_step=0 if i < 4 else (i - 3) * 2,
            prompt_tokens=sys_p + user_p,
            output_len=out_lens[i],
        ))
    return reqs


def simulate(mode: str, max_batch: int = 4, max_seq_reserve: int = 512, block_size: int = 16):
    reqs = build_workload()
    alloc = PhysicalBlockAllocator(num_blocks=256, block_size=block_size, d_head=16)
    pcache = PrefixCache(alloc)
    waiting = deque(reqs)
    running: list[Request] = []
    finished: list[Request] = []

    step = 0
    total_slot_steps = 0
    active_slot_steps = 0
    total_prompt_tokens = 0
    saved_prefix_tokens = 0
    paged_alloc_slots = 0
    paged_used_slots = 0
    static_reserved_slots = 0

    while waiting or running:
        # 1) 准入控制 (Admission)
        if mode == "static":
            # Static Batching: 必须等整批全部结束后才能装入下一批！
            if not running:
                while waiting and len(running) < max_batch and waiting[0].arrival_step <= step:
                    r = waiting.popleft()
                    r.page_table, cached = pcache.match_or_allocate_prefix(r.prompt_tokens)
                    r.cached_prefix_tokens = cached
                    r.prefill_done_step = step + 1
                    total_prompt_tokens += len(r.prompt_tokens)
                    saved_prefix_tokens += cached
                    running.append(r)
        else:
            # Iteration-Level Continuous Batching: 只要有空闲槽位立刻插队准入！
            while waiting and len(running) < max_batch and waiting[0].arrival_step <= step:
                r = waiting.popleft()
                r.page_table, cached = pcache.match_or_allocate_prefix(r.prompt_tokens)
                r.cached_prefix_tokens = cached
                r.prefill_done_step = step + 1
                total_prompt_tokens += len(r.prompt_tokens)
                saved_prefix_tokens += cached
                running.append(r)

        if not running:
            step += 1
            continue

        # 2) 执行单步 Decode (Iteration)
        step += 1
        total_slot_steps += max_batch
        for r in running:
            if r.generated < r.output_len:
                append_token_cow(r, alloc)
                active_slot_steps += 1
                paged_alloc_slots += len(r.page_table) * block_size
                paged_used_slots += r.current_len
                static_reserved_slots += max_seq_reserve
                if r.generated == r.output_len:
                    r.finish_step = step

        # 3) 退出与显存回收 (Eviction / Completion)
        if mode == "static":
            if all(r.generated >= r.output_len for r in running):
                for r in running:
                    free_request_blocks(r, alloc)
                    finished.append(r)
                running.clear()
        else:
            still_running = []
            for r in running:
                if r.generated >= r.output_len:
                    free_request_blocks(r, alloc)
                    finished.append(r)
                else:
                    still_running.append(r)
            running = still_running

    pcache.release_all_cached()
    alloc.assert_invariants()
    assert alloc.used_blocks == 0, "Memory leak detected!"

    # 汇总指标（假设每步迭代基准延迟 20 ms）
    step_ms = 20.0
    total_out_toks = sum(r.output_len for r in finished)
    ttfts = [(r.prefill_done_step - r.arrival_step) * step_ms for r in finished]
    tpots = [((r.finish_step - r.prefill_done_step) * step_ms) / max(1, r.output_len - 1) for r in finished]
    e2es = [(r.finish_step - r.arrival_step) * step_ms for r in finished]
    util = 100.0 * active_slot_steps / total_slot_steps
    static_mem_waste = 100.0 * (1.0 - paged_used_slots / static_reserved_slots)
    paged_mem_waste = 100.0 * (1.0 - paged_used_slots / paged_alloc_slots)
    prefix_hit_rate = 100.0 * pcache.hits / max(1, pcache.hits + pcache.misses)

    return {
        "steps": step,
        "throughput_tps": total_out_toks / (step * step_ms / 1000.0),
        "avg_ttft_ms": sum(ttfts) / len(ttfts),
        "p95_ttft_ms": sorted(ttfts)[int(0.95 * (len(ttfts) - 1))],
        "avg_tpot_ms": sum(tpots) / len(tpots),
        "avg_e2e_ms": sum(e2es) / len(e2es),
        "slot_util": util,
        "static_mem_waste": static_mem_waste,
        "paged_mem_waste": paged_mem_waste,
        "prefix_hit_rate": prefix_hit_rate,
        "saved_prefill_pct": 100.0 * saved_prefix_tokens / total_prompt_tokens,
    }


def verify_paged_gather_equivalence():
    """验证非连续物理页表 Gather 读出的 KV 与连续张量逐元素完全等价"""
    alloc = PhysicalBlockAllocator(num_blocks=16, block_size=4, d_head=8)
    # 故意先分配再释放打乱物理块顺序，模拟长期运行后的非连续物理帧
    tmp = [alloc.alloc() for _ in range(6)]
    alloc.free(tmp[1]); alloc.free(tmp[3]); alloc.free(tmp[5])

    seq_len = 11
    k_contig = torch.randn(seq_len, 8)
    page_table = []
    for pos in range(seq_len):
        if pos % 4 == 0:
            page_table.append(alloc.alloc())
        bid = page_table[pos // 4]
        alloc.k_pool[bid, pos % 4] = k_contig[pos]

    # 按页表 Gather 还原
    gathered = torch.stack([alloc.k_pool[page_table[p // 4], p % 4] for p in range(seq_len)], dim=0)
    max_diff = (gathered - k_contig).abs().max().item()
    assert max_diff == 0.0
    print(f"PagedAttention 页表非连续物理块映射: page_table = {page_table}")
    print(f"  非连续 Gather vs 连续 KV 张量最大误差 = {max_diff:.1e} (比特级等价!)")


if __name__ == "__main__":
    print("=" * 72)
    print("Mini-vLLM Serving 引擎仿真: Static vs Continuous Batching + Paged KV")
    print("=" * 72)
    verify_paged_gather_equivalence()

    m_static = simulate("static", max_batch=4)
    m_cont   = simulate("continuous", max_batch=4)

    print("\n16 个异构请求 (输出长度 5~44 tokens, Batch Slot=4, 块大小 B=16) 对比结果:")
    print(f"{'指标':<24s} | {'Static Batching':>16s} | {'Continuous Batching':>20s}")
    print("-" * 72)
    print(f"{'总完成迭代步数 (steps)':<22s} | {m_static['steps']:>16d} | {m_cont['steps']:>20d}")
    print(f"{'系统输出吞吐 (tok/s)':<22s} | {m_static['throughput_tps']:>16.1f} | {m_cont['throughput_tps']:>20.1f}")
    print(f"{'平均 TTFT (ms)':<23s} | {m_static['avg_ttft_ms']:>16.1f} | {m_cont['avg_ttft_ms']:>20.1f}")
    print(f"{'P95  TTFT (ms)':<24s} | {m_static['p95_ttft_ms']:>16.1f} | {m_cont['p95_ttft_ms']:>20.1f}")
    print(f"{'平均 TPOT (ms/tok)':<23s} | {m_static['avg_tpot_ms']:>16.1f} | {m_cont['avg_tpot_ms']:>20.1f}")
    print(f"{'平均 E2E 延迟 (ms)':<22s} | {m_static['avg_e2e_ms']:>16.1f} | {m_cont['avg_e2e_ms']:>20.1f}")
    print(f"{'GPU Batch 槽位利用率':<21s} | {m_static['slot_util']:>15.1f}% | {m_cont['slot_util']:>19.1f}%")
    print("-" * 72)
    print(f"连续预分配 (L_max=512) 显存浪费率: {m_cont['static_mem_waste']:.1f}%  ->  "
          f"PagedAttention (B=16) 内部碎片浪费率: {m_cont['paged_mem_waste']:.1f}%")
    print(f"Automatic Prefix Caching 块命中率: {m_cont['prefix_hit_rate']:.1f}% "
          f"(免去 {m_cont['saved_prefill_pct']:.1f}% 的重复 Prompt Prefill 计算!)")
    print("物理块池回收后不变量断言 (ref_count == 0, 无显存泄漏): PASS")
