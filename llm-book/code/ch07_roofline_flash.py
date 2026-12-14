"""
第 7 章随书代码：GPU Roofline 模型、Online Softmax 与 Tiled FlashAttention
=======================================================================
运行方式：
  uv run --no-project --python 3.12 --with torch python llm-book/code/ch07_roofline_flash.py
"""

import math
import time
import torch
import torch.nn.functional as F


# =============================================================================
# 1. 标准 Materialized Attention vs Tiled FlashAttention (Online Softmax)
# =============================================================================
def standard_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """标准 Attention：显式物化 T x T 分数矩阵 S 和概率矩阵 P。"""
    T, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    S = (Q @ K.T) * scale  # [T, T] — 必须写入 HBM
    if causal:
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=Q.device), diagonal=1)
        S = S.masked_fill(mask, float("-inf"))
    P = F.softmax(S, dim=-1)  # [T, T] — 再读 S 写 P
    O = P @ V                 # [T, d] — 再读 P, V 写 O
    return O


def tiled_flash_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    Br: int = 32,
    Bc: int = 32,
    causal: bool = True,
) -> tuple[torch.Tensor, int]:
    """
    纯 PyTorch 分块 FlashAttention-2 前向算法（模拟 SRAM Tiling + Online Softmax）。
    外层遍历 Query 块 Q_i，内层流式遍历 Key/Value 块 K_j, V_j，
    全程在片上维护 (m_i, l_i, O_i)，绝不将完整的 T x T 矩阵写回 HBM。
    返回: (输出矩阵 O, 实际计算的 tile 次数)
    """
    T, d = Q.shape
    scale = 1.0 / math.sqrt(d)
    O = torch.zeros_like(Q)
    tiles_computed = 0

    for i0 in range(0, T, Br):
        i1 = min(i0 + Br, T)
        Qi = Q[i0:i1]  # 载入片上 SRAM: [br, d]
        br = i1 - i0

        # 片上 SRAM 中的 running statistics（FlashAttention-2 非归一化累积形式）
        m_i = torch.full((br, 1), float("-inf"), dtype=Q.dtype, device=Q.device)
        l_i = torch.zeros((br, 1), dtype=Q.dtype, device=Q.device)
        O_acc = torch.zeros((br, d), dtype=Q.dtype, device=Q.device)

        for j0 in range(0, T, Bc):
            j1 = min(j0 + Bc, T)
            # 因果掩码剪枝：整块位于主对角线右上方的 tile 直接跳过（节省 ~50% 计算与 IO）
            if causal and j0 >= i1:
                break

            Kj = K[j0:j1]  # 流式载入 SRAM: [bc, d]
            Vj = V[j0:j1]  # 流式载入 SRAM: [bc, d]
            tiles_computed += 1

            # 1) 在 SRAM 内计算当前分块分数 S_ij: [br, bc]
            S_ij = (Qi @ Kj.T) * scale
            if causal and j1 > i0:
                q_idx = torch.arange(i0, i1, device=Q.device)[:, None]
                k_idx = torch.arange(j0, j1, device=Q.device)[None, :]
                S_ij = S_ij.masked_fill(k_idx > q_idx, float("-inf"))

            # 2) Online Softmax 更新：在线维护每行最大值 m_i 与指数和 l_i
            m_block = S_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_block)

            # 修正因子 alpha = exp(m_old - m_new)，处理首块 -inf 边界
            alpha = torch.where(
                torch.isinf(m_i),
                torch.zeros_like(m_i),
                torch.exp(m_i - m_new),
            )
            P_tilde = torch.exp(S_ij - m_new)  # [br, bc]

            l_new = alpha * l_i + P_tilde.sum(dim=-1, keepdim=True)
            O_acc = alpha * O_acc + (P_tilde @ Vj)

            m_i = m_new
            l_i = l_new

        # 3) 内层循环结束后，仅写回一次最终归一化结果 O_i 到 HBM
        O[i0:i1] = O_acc / l_i

    return O, tiles_computed


def hbm_io_analysis() -> None:
    """定量对比 Standard Attention 与 FlashAttention-2 的单 Head HBM 访问量（BF16）。"""
    print("\n=== 2. 单 Head HBM 访存量定量对比（BF16 Q/K/V/O, d=64, Br=128, Causal） ===")
    print(f"{'SeqLen T':>9} | {'Naive (FP32 S/P)':>17} | {'Naive (BF16 S/P)':>17} | {'FlashAttn-2':>13} | {'IO 缩减倍数':>12}")
    print("-" * 80)
    d, Br = 64, 128
    for T in [1024, 4096, 16384]:
        # Standard Attention: 读 Q,K,V + 写 O = 4Td (BF16=2B)
        # 加上 写 S, 读 S, 写 P, 读 P = 4 T^2（实际 PyTorch Softmax 常将 S/P 保持 FP32=4B）
        naive_fp32_sp = (4 * T * d * 2 + 4 * T * T * 4) / (1024 ** 2)
        naive_bf16_sp = (4 * T * d * 2 + 4 * T * T * 2) / (1024 ** 2)
        # FlashAttention-2 (Causal): 每个 Q 块读 1 次、O 块写 1 次 = 2Td;
        # 对第 b 个 Q 块 (b=1..Tr), 只需流式读取前 b 个 K,V 块，均值约为 (Tr+1)/2 次全量 K,V
        Tr = math.ceil(T / Br)
        kv_passes = (Tr + 1) / 2.0
        flash_mb = (2 * T * d * 2 + kv_passes * 2 * T * d * 2) / (1024 ** 2)
        ratio_fp32 = naive_fp32_sp / flash_mb
        ratio_bf16 = naive_bf16_sp / flash_mb
        print(
            f"{T:>9d} | {naive_fp32_sp:>14.2f} MB | {naive_bf16_sp:>14.2f} MB | "
            f"{flash_mb:>10.2f} MB | {ratio_bf16:>4.1f}x / {ratio_fp32:>4.1f}x"
        )


# =============================================================================
# 2. GEMM Roofline 实测：不同 Batch Size 下的算术强度与有效算力
# =============================================================================
def benchmark_gemm_roofline() -> None:
    """测量 Y = X @ W^T 在不同 Batch Size B 下的算术强度与实测 GFLOP/s。"""
    print("\n=== 3. GEMM Roofline 实测 (Y = X @ W^T, K=2048, N=2048, FP32) ===")
    torch.manual_seed(42)
    K, N = 2048, 2048
    W = torch.randn(K, N, dtype=torch.float32)
    elem_bytes = 4

    print(
        f"{'Batch B':>8} | {'FLOPs (M)':>10} | {'Min IO (MB)':>11} | "
        f"{'AI (FLOP/B)':>11} | {'Time (ms)':>10} | {'Eff. GFLOP/s':>13} | {'状态'}"
    )
    print("-" * 86)

    for B in [1, 8, 64, 512]:
        X = torch.randn(B, K, dtype=torch.float32)
        # 预热，避免首次分配与缓存冷启动干扰
        for _ in range(5):
            _ = X @ W

        # 根据工作量自适应迭代次数以保证计时稳定
        iters = 80 if B <= 8 else (30 if B <= 64 else 12)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = X @ W
        elapsed = (time.perf_counter() - t0) / iters

        flops = 2.0 * B * K * N
        # 理想最低访存字节：读 X (B*K) + 读 W (K*N) + 写 Y (B*N)
        min_bytes = (B * K + K * N + B * N) * elem_bytes
        ai = flops / min_bytes
        gflops = (flops / elapsed) / 1e9
        regime = "Memory-bound (GEMV)" if B == 1 else ("Transition" if B <= 64 else "Compute-bound (GEMM)")

        print(
            f"{B:>8d} | {flops / 1e6:>10.2f} | {min_bytes / 1e6:>11.2f} | "
            f"{ai:>11.2f} | {elapsed * 1e3:>10.3f} | {gflops:>13.1f} | {regime}"
        )


def main() -> None:
    torch.manual_seed(0)
    print("=== 1. Tiled FlashAttention (Online Softmax) 数值等价性验证 ===")
    T, d, Br, Bc = 256, 64, 32, 32
    Q = torch.randn(T, d)
    K = torch.randn(T, d)
    V = torch.randn(T, d)

    for causal in [False, True]:
        O_std = standard_attention(Q, K, V, causal=causal)
        O_flash, tiles = tiled_flash_attention(Q, K, V, Br=Br, Bc=Bc, causal=causal)
        max_diff = (O_std - O_flash).abs().max().item()
        total_tiles = (T // Br) * (T // Bc)
        mode = "Causal   " if causal else "Full     "
        print(
            f"[{mode}] Shape=({T}, {d}), Tile=({Br}x{Bc}) | "
            f"Tiles computed: {tiles:2d}/{total_tiles} | Max |O_flash - O_std| = {max_diff:.2e}"
        )
        assert max_diff < 1e-5, f"Mismatch too large: {max_diff}"

    hbm_io_analysis()
    benchmark_gemm_roofline()


if __name__ == "__main__":
    main()
