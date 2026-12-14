"""
第 8 章随书代码：MinHash LSH 去重、Document Packing、BF16 混合精度、
Activation Checkpointing 与 Chinchilla Scaling Laws 预算计算器
=======================================================================
运行方式：
  uv run --no-project --python 3.12 --with torch python llm-book/code/ch08_pretraining_tricks.py
"""

import math
import random
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# =============================================================================
# 1. 3-Shingle MinHash + LSH 近似去重
# =============================================================================
def word_shingles(text: str, k: int = 3) -> set[int]:
    """将文本转为 3-gram 词级 shingle 的 32-bit 哈希集合。"""
    words = text.lower().split()
    return {
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8")) & 0xFFFFFFFF
        for i in range(max(1, len(words) - k + 1))
    }


def exact_jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / len(a | b)


def demo_minhash_lsh() -> None:
    print("=== 1. 3-Shingle MinHash + LSH 近似去重 ===")
    docs = {
        "doc_A": "systems engineers optimize cache locality memory bandwidth and pipeline bubbles for fast distributed llm training",
        "doc_A_near": "systems engineers optimize cache locality memory bandwidth and pipeline bubbles for scalable distributed llm training today",
        "doc_A_exact": "systems engineers optimize cache locality memory bandwidth and pipeline bubbles for fast distributed llm training",
        "doc_B": "kernel page tables map virtual addresses into physical frames using multi level radix trees and tlb caches",
        "doc_C": "raft consensus elects a cluster leader via randomized timeouts and replicates append only logs across nodes",
    }

    # 100 个通用哈希函数 h_i(x) = (a_i * x + b_i) mod P，分成 b=20 个 Band，每 Band r=5 行
    P = 4294967311  # 大于 2^32 的素数
    num_perm, num_bands, rows_per_band = 100, 20, 5
    rng = random.Random(2025)
    coeffs = [(rng.randrange(1, P), rng.randrange(0, P)) for _ in range(num_perm)]

    shingles = {k: word_shingles(v, k=3) for k, v in docs.items()}
    sigs: dict[str, list[int]] = {}
    for name, sh in shingles.items():
        sigs[name] = [min((a * x + b) % P for x in sh) for a, b in coeffs]

    # LSH 分桶：任意 1 个 Band 完全碰撞即成为候选重复对
    buckets: dict[tuple[int, tuple[int, ...]], list[str]] = {}
    candidates: set[tuple[str, str]] = set()
    for name, sig in sigs.items():
        for band in range(num_bands):
            key = (band, tuple(sig[band * rows_per_band : (band + 1) * rows_per_band]))
            prev = buckets.setdefault(key, [])
            for other in prev:
                candidates.add(tuple(sorted((other, name))))
            prev.append(name)

    threshold = (1.0 / num_bands) ** (1.0 / rows_per_band)
    print(f"参数: num_perm={num_perm}, bands b={num_bands}, rows r={rows_per_band}, 理论拐点 t=(1/b)^(1/r)={threshold:.3f}")
    print(f"LSH 命中候选对: {sorted(candidates)}")
    print(f"{'文档对':<26} | {'Exact Jaccard':>13} | {'MinHash Est':>11} | {'P(命中)=1-(1-s^r)^b':>20}")
    print("-" * 78)
    for d1, d2 in [("doc_A", "doc_A_exact"), ("doc_A", "doc_A_near"), ("doc_A", "doc_B"), ("doc_B", "doc_C")]:
        jac = exact_jaccard(shingles[d1], shingles[d2])
        est = sum(x == y for x, y in zip(sigs[d1], sigs[d2])) / num_perm
        p_hit = 1.0 - (1.0 - jac ** rows_per_band) ** num_bands
        print(f"{d1 + ' vs ' + d2:<26} | {jac:>13.3f} | {est:>11.3f} | {p_hit:>20.4f}")


# =============================================================================
# 2. Document Packing 与块对角因果文档掩码（零交叉污染证明）
# =============================================================================
def build_doc_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """构造允许 Attend 的布尔掩码：既要满足因果顺序 (k <= q)，又必须属于同一文档。"""
    T = doc_ids.numel()
    pos = torch.arange(T)
    causal = pos[None, :] <= pos[:, None]              # 下三角
    same_doc = doc_ids[:, None] == doc_ids[None, :]    # 同一文档块
    return causal & same_doc


def demo_document_packing() -> None:
    print("\n=== 2. Document Packing 与块对角文档掩码验证 ===")
    EOS = 0
    raw_docs = [
        [11, 12, 13, 14, EOS],          # len 5
        [21, 22, 23, EOS],              # len 4
        [31, 32, 33, 34, 35, 36, EOS],  # len 7
    ]
    T = 16  # 固定上下文窗口

    # 对比 Naive Padding vs Packing 利用率
    naive_tokens = len(raw_docs) * T
    real_tokens = sum(len(d) for d in raw_docs)
    packed_tokens = [tok for doc in raw_docs for tok in doc]
    doc_ids = torch.tensor([doc_idx for doc_idx, doc in enumerate(raw_docs) for _ in doc])
    assert len(packed_tokens) == T

    print(f"Naive Padding: {len(raw_docs)} 条序列 x {T} = {naive_tokens} 槽位，有效 Token 占比 {real_tokens / naive_tokens * 100:.1f}%")
    print(f"Packed Window: 1 条序列 x {T} = {T} 槽位，有效 Token 占比 {real_tokens / T * 100:.1f}% (零 Padding 浪费)")
    print(f"doc_ids = {doc_ids.tolist()}")

    mask = build_doc_causal_mask(doc_ids)
    # 用简洁的 ASCII 图打印 16x16 块对角因果掩码（1=允许关注，.=屏蔽）
    print("16x16 Block-Diagonal Causal Mask (Doc0=0..4, Doc1=5..8, Doc2=9..15):")
    for r in range(T):
        row_str = "".join("1" if mask[r, c] else "." for c in range(T))
        print(f"  q={r:2d} (d{doc_ids[r].item()}): {row_str}")

    # 验证零跨文档泄漏：大幅篡改 Doc0 的表示，检查 Doc1/Doc2 的 Attention 输出是否完全不变
    torch.manual_seed(7)
    d_model = 16
    X = torch.randn(T, d_model)
    X_perturbed = X.clone()
    X_perturbed[:5] += 100.0  # 暴力篡改 Doc0

    attn_bias = torch.where(mask, 0.0, float("-inf"))
    out_orig = F.softmax((X @ X.T) / math.sqrt(d_model) + attn_bias, dim=-1) @ X
    out_pert = F.softmax((X_perturbed @ X_perturbed.T) / math.sqrt(d_model) + attn_bias, dim=-1) @ X_perturbed
    leak_doc12 = (out_orig[5:] - out_pert[5:]).abs().max().item()
    # 对比若不加文档隔离掩码时的污染量
    plain_causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    plain_bias = torch.where(plain_causal, 0.0, float("-inf"))
    out_plain_orig = F.softmax((X @ X.T) / math.sqrt(d_model) + plain_bias, dim=-1) @ X
    out_plain_pert = F.softmax((X_perturbed @ X_perturbed.T) / math.sqrt(d_model) + plain_bias, dim=-1) @ X_perturbed
    leak_no_mask = (out_plain_orig[5:] - out_plain_pert[5:]).abs().max().item()

    print(f"篡改 Doc0 (+100.0) 后 Doc1/Doc2 输出最大偏差 — 有文档掩码: {leak_doc12:.2e} | 无文档掩码: {leak_no_mask:.2f}")
    assert leak_doc12 == 0.0


# =============================================================================
# 3. BF16 混合精度 (FP32 Master Weights) + Activation Checkpointing 实测
# =============================================================================
class ResidualMLPBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.RMSNorm(d)
        self.fc1 = nn.Linear(d, 4 * d, bias=False)
        self.fc2 = nn.Linear(4 * d, d, bias=False)
        self.last_gemm_dtype = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        mid = self.fc1(h)
        self.last_gemm_dtype = mid.dtype
        return x + self.fc2(F.silu(mid))


def run_with_saved_tracker(model: nn.Module, x: torch.Tensor, use_ckpt: bool, use_bf16: bool):
    saved_bytes = 0
    saved_count = 0

    def pack_hook(t: torch.Tensor):
        nonlocal saved_bytes, saved_count
        saved_bytes += t.numel() * t.element_size()
        saved_count += 1
        return t

    def unpack_hook(t: torch.Tensor):
        return t

    model.zero_grad(set_to_none=True)
    x_in = x.detach().clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
            h = x_in
            for blk in model:
                h = checkpoint(blk, h, use_reentrant=False) if use_ckpt else blk(h)
            loss = h.float().pow(2).mean()
    gemm_dtype = model[0].last_gemm_dtype
    loss.backward()
    grads = [p.grad.detach().clone() for p in model.parameters()]
    return loss.item(), grads, gemm_dtype, saved_count, saved_bytes


def demo_mixed_precision_and_checkpointing() -> None:
    print("\n=== 3. BF16 混合精度与 Activation Checkpointing 验证 ===")
    torch.manual_seed(123)
    num_layers, d, B, T = 6, 128, 4, 64
    model = nn.ModuleList([ResidualMLPBlock(d) for _ in range(num_layers)])
    x = torch.randn(B, T, d)

    l_fp32, g_fp32, dt_fp32, cnt_fp32, bytes_fp32 = run_with_saved_tracker(model, x, use_ckpt=False, use_bf16=False)
    l_ckpt, g_ckpt, dt_ckpt, cnt_ckpt, bytes_ckpt = run_with_saved_tracker(model, x, use_ckpt=True, use_bf16=False)
    l_bf16, g_bf16, dt_bf16, cnt_bf16, bytes_bf16 = run_with_saved_tracker(model, x, use_ckpt=False, use_bf16=True)
    l_both, g_both, dt_both, cnt_both, bytes_both = run_with_saved_tracker(model, x, use_ckpt=True, use_bf16=True)

    ckpt_grad_diff = max((a - b).abs().max().item() for a, b in zip(g_fp32, g_ckpt))
    bf16_grad_cos = F.cosine_similarity(
        torch.cat([g.flatten() for g in g_fp32]),
        torch.cat([g.flatten() for g in g_bf16]),
        dim=0,
    ).item()

    print(f"FP32 Master Weight dtype: {model[0].fc1.weight.dtype} | autocast GEMM 激活 dtype: {dt_bf16}")
    print(f"{'模式':<24} | {'Loss':>8} | {'保存张量数':>9} | {'前向保存激活':>12} | {'相对基准'}")
    print("-" * 74)
    print(f"{'FP32 (No Ckpt)':<24} | {l_fp32:>8.5f} | {cnt_fp32:>9d} | {bytes_fp32 / 1024:>9.1f} KB | 1.00x")
    print(f"{'FP32 + Checkpointing':<24} | {l_ckpt:>8.5f} | {cnt_ckpt:>9d} | {bytes_ckpt / 1024:>9.1f} KB | {bytes_ckpt / bytes_fp32:.2f}x")
    print(f"{'BF16 Mixed Precision':<24} | {l_bf16:>8.5f} | {cnt_bf16:>9d} | {bytes_bf16 / 1024:>9.1f} KB | {bytes_bf16 / bytes_fp32:.2f}x")
    print(f"{'BF16 + Checkpointing':<24} | {l_both:>8.5f} | {cnt_both:>9d} | {bytes_both / 1024:>9.1f} KB | {bytes_both / bytes_fp32:.2f}x")
    print(f"FP32 Checkpointing 最大梯度误差: {ckpt_grad_diff:.2e} (数学完全等价)")
    print(f"BF16 vs FP32 全参数梯度余弦相似度: {bf16_grad_cos:.6f}")
    assert ckpt_grad_diff < 1e-6


# =============================================================================
# 4. Chinchilla Scaling Laws 算力预算规划器（Besiroglu et al. 2024 重拟合常数）
# =============================================================================
def chinchilla_loss(
    N: float,
    D: float,
    E: float = 1.82,
    A: float = 482.0,
    B: float = 2085.4,
    alpha: float = 0.348,
    beta: float = 0.366,
) -> float:
    return E + A / (N ** alpha) + B / (D ** beta)


def chinchilla_optimum(
    C: float,
    A: float = 482.0,
    B: float = 2085.4,
    alpha: float = 0.348,
    beta: float = 0.366,
) -> tuple[float, float]:
    """在固定训练算力 C = 6 N D 下求使 L(N, D) 最小的闭式最优解 (N*, D*)。"""
    G = (alpha * A / (beta * B)) ** (1.0 / (alpha + beta))
    N_opt = G * ((C / 6.0) ** (beta / (alpha + beta)))
    D_opt = C / (6.0 * N_opt)
    return N_opt, D_opt


def demo_chinchilla_budget() -> None:
    print("\n=== 4. Chinchilla Scaling Laws 算力预算规划器 (H100 BF16 @ 40% MFU) ===")
    h100_peak_flops = 989e12
    mfu = 0.40
    flops_per_gpu_day = h100_peak_flops * mfu * 86400.0  # ~3.418e19 FLOPs / H100-day

    print(f"1 H100-day (40% MFU) = {flops_per_gpu_day:.3e} FLOPs | 拟合常数: Besiroglu et al. (2024) 重拟合")
    print(
        f"{'预算 (H100-days)':>16} | {'C (FLOPs)':>10} | {'N* (Chinchilla)':>15} | "
        f"{'D* (Tokens)':>11} | {'D*/N*':>6} | {'L(N*,D*)':>8} | {'L(过训200N)':>14}"
    )
    print("-" * 98)
    for gpu_days in [100, 1000, 10000, 100000]:
        C = gpu_days * flops_per_gpu_day
        N_opt, D_opt = chinchilla_optimum(C)
        L_opt = chinchilla_loss(N_opt, D_opt)
        # 现代推理友好策略（如 Llama-3）：同算力下缩小模型，令 D = 200 * N => 6 * 200 * N^2 = C
        N_over = math.sqrt(C / (6.0 * 200.0))
        D_over = 200.0 * N_over
        L_over = chinchilla_loss(N_over, D_over)
        print(
            f"{gpu_days:>16,d} | {C:>10.2e} | {N_opt / 1e9:>12.2f} B | "
            f"{D_opt / 1e9:>9.1f} B | {D_opt / N_opt:>6.1f} | {L_opt:>8.4f} | "
            f"{L_over:>6.4f} ({N_over / 1e9:>4.1f}B)"
        )


def main() -> None:
    demo_minhash_lsh()
    demo_document_packing()
    demo_mixed_precision_and_checkpointing()
    demo_chinchilla_budget()


if __name__ == "__main__":
    main()
