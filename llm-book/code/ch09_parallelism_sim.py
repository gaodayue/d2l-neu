"""
第 9 章随书代码：Megatron Tensor Parallelism、FSDP/ZeRO-3 分片模拟与 3D 并行通信账本
===================================================================================
运行方式：
  uv run --no-project --python 3.12 --with torch python llm-book/code/ch09_parallelism_sim.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Megatron-LM ColumnParallel + RowParallel MLP（模拟 W=4 张 GPU）
# =============================================================================
class SimulatedAllReduce(torch.autograd.Function):
    """前向 AllReduce (算子 g)：前向把 W 个局部结果求和，反向将完整上游梯度恒等分发给每张卡。"""

    @staticmethod
    def forward(ctx, *shards: torch.Tensor):
        ctx.num_shards = len(shards)
        return sum(shards)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # 每张卡在前向求和 Y = sum_r Y_r 中的局部导数均为恒等映射 dY/dY_r = I
        return tuple(grad_output for _ in range(ctx.num_shards))


class SimulatedCopyToTP(torch.autograd.Function):
    """输入广播 (算子 f)：前向恒等复制给 W 张卡，反向执行 AllReduce 求和各卡对 X 的偏导！"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, world_size: int):
        ctx.world_size = world_size
        return tuple(x.clone() for _ in range(world_size))

    @staticmethod
    def backward(ctx, *grad_shards: torch.Tensor):
        # 共轭性质：X 同时流向 W 条并行分支，反向必须对各分支梯度执行一次 AllReduce
        return sum(grad_shards), None


def demo_megatron_tp() -> None:
    print("=== 1. Megatron Column -> GeLU -> Row Tensor Parallel (W=4 模拟验证) ===")
    torch.manual_seed(42)
    W = 4
    B, T, D, D_ff = 2, 16, 64, 256

    # 单卡参考 MLP: Y = GeLU(X @ W1^T + b1) @ W2^T + b2
    ref_fc1 = nn.Linear(D, D_ff)
    ref_fc2 = nn.Linear(D_ff, D)
    X_ref = torch.randn(B, T, D, requires_grad=True)

    Y_ref = ref_fc2(F.gelu(ref_fc1(X_ref)))
    grad_out = torch.randn_like(Y_ref)
    Y_ref.backward(grad_out)

    # W=4 张 GPU 的切分权重：
    # - ColumnParallel: 按输出维度(行)切分 W1 [D_ff, D] -> W 个 [D_ff/W, D]
    # - RowParallel:    按输入维度(列)切分 W2 [D, D_ff] -> W 个 [D, D_ff/W]
    W1_shards = [w.detach().clone().requires_grad_(True) for w in ref_fc1.weight.chunk(W, dim=0)]
    b1_shards = [b.detach().clone().requires_grad_(True) for b in ref_fc1.bias.chunk(W, dim=0)]
    W2_shards = [w.detach().clone().requires_grad_(True) for w in ref_fc2.weight.chunk(W, dim=1)]
    b2_full = ref_fc2.bias.detach().clone().requires_grad_(True)  # bias 在 AllReduce 之后只加一次

    X_tp = X_ref.detach().clone().requires_grad_(True)
    # (1) 算子 f：前向零通信广播输入 X，反向执行 1 次 AllReduce 归约 dX
    x_replicas = SimulatedCopyToTP.apply(X_tp, W)

    # (2) 各卡本地独立执行 ColumnParallel + GeLU + RowParallel（全程零通信！）
    partial_outs = []
    for r in range(W):
        h_r = F.gelu(F.linear(x_replicas[r], W1_shards[r], b1_shards[r]))  # [B, T, D_ff/W]
        y_partial_r = F.linear(h_r, W2_shards[r], bias=None)               # [B, T, D]
        partial_outs.append(y_partial_r)

    # (3) 算子 g：前向仅需 1 次 AllReduce 汇总局部矩阵乘结果，反向恒等透传
    Y_tp = SimulatedAllReduce.apply(*partial_outs) + b2_full
    Y_tp.backward(grad_out)

    fwd_diff = (Y_ref - Y_tp).abs().max().item()
    dX_diff = (X_ref.grad - X_tp.grad).abs().max().item()
    dW1_tp = torch.cat([w.grad for w in W1_shards], dim=0)
    dW2_tp = torch.cat([w.grad for w in W2_shards], dim=1)
    dW1_diff = (ref_fc1.weight.grad - dW1_tp).abs().max().item()
    dW2_diff = (ref_fc2.weight.grad - dW2_tp).abs().max().item()
    db2_diff = (ref_fc2.bias.grad - b2_full.grad).abs().max().item()

    ring_bytes = 2 * (W - 1) / W * (B * T * D * 2)  # BF16 激活单次 Ring AllReduce 每卡通信量
    print(f"前向输出最大误差 Max |Y_tp - Y_ref|     = {fwd_diff:.2e}")
    print(f"输入梯度最大误差 Max |dX_tp - dX_ref|   = {dX_diff:.2e}  (验证算子 f 反向 AllReduce)")
    print(f"W1 梯度最大误差  Max |dW1_tp - dW1_ref| = {dW1_diff:.2e}")
    print(f"W2 梯度最大误差  Max |dW2_tp - dW2_ref| = {dW2_diff:.2e}")
    print(f"b2 梯度最大误差  Max |db2_tp - db2_ref| = {db2_diff:.2e}")
    print(f"每张卡持有 MLP 权重比例: 1/{W} ({100/W:.1f}%) | 前向仅 1 次 AllReduce ({ring_bytes:.0f} B/rank in BF16)")
    assert max(fwd_diff, dX_diff, dW1_diff, dW2_diff, db2_diff) < 1e-5


# =============================================================================
# 2. 模拟 FSDP / ZeRO-3 生命周期：Shard -> AllGather -> Compute -> ReduceScatter
# =============================================================================
def demo_fsdp_zero3() -> None:
    print("\n=== 2. FSDP / ZeRO-3 全分片状态机模拟 (W=4 Ranks) ===")
    torch.manual_seed(7)
    W = 4
    D_in, D_out = 64, 64
    B_global = 16
    lr = 1e-2

    X_all = torch.randn(B_global, D_in)
    Y_target = torch.randn(B_global, D_out)
    w_init = torch.randn(D_out, D_in)

    # 单卡全量基线：前向/反向/AdamW 更新
    w_base = w_init.clone().requires_grad_(True)
    opt_base = torch.optim.AdamW([w_base], lr=lr, weight_decay=0.01)
    F.mse_loss(X_all @ w_base.T, Y_target).backward()
    opt_base.step()

    # FSDP (ZeRO-3)：将展平参数精确切分为 W 份，每张卡仅永久存储 1/W 的参数与 AdamW 状态 (m, v)
    shards = [s.clone().requires_grad_(True) for s in w_init.flatten().chunk(W)]
    shard_opts = [torch.optim.AdamW([s], lr=lr, weight_decay=0.01) for s in shards]

    # Step A: AllGather — 临时拼装完整权重用于本层前向/反向
    gathered_grads = []
    X_chunks = X_all.chunk(W, dim=0)
    Y_chunks = Y_target.chunk(W, dim=0)

    for r in range(W):
        w_full = torch.cat([s.detach() for s in shards]).view(D_out, D_in).requires_grad_(True)
        local_loss = F.mse_loss(X_chunks[r] @ w_full.T, Y_chunks[r])
        local_loss.backward()
        gathered_grads.append(w_full.grad.flatten())
        # 前向/反向结束立刻释放临时 w_full（不长期驻留显存）

    # Step B: ReduceScatter — 对各卡完整梯度求均值，但每张卡只保留属于自己的 1/W 分片梯度
    avg_grad_chunks = (sum(gathered_grads) / W).chunk(W)
    for r in range(W):
        shards[r].grad = avg_grad_chunks[r].clone()
        shard_opts[r].step()  # Step C: 每张卡独立更新 1/W 权重与 1/W 优化器状态

    w_fsdp_after = torch.cat([s.detach() for s in shards]).view(D_out, D_in)
    weight_diff = (w_base.detach() - w_fsdp_after).abs().max().item()

    # 计算单卡常驻训练态显存对比（按混合精度 16 Bytes/Param 账本：2B BF16 W + 2B BF16 G + 12B FP32 Master/m/v）
    P = w_init.numel()
    ddp_mem_per_rank = 16 * P
    fsdp_mem_per_rank = (16 * P) // W
    print(f"单步 AdamW 更新后权重最大误差 Max |W_fsdp - W_base| = {weight_diff:.2e}")
    print(f"单卡常驻训练态 (16 B/param): DDP = {ddp_mem_per_rank:,d} B | FSDP(W={W}) = {fsdp_mem_per_rank:,d} B (严格 1/{W})")
    assert weight_diff < 1e-6


# =============================================================================
# 3. Ring AllReduce、TP 跨机悬崖 与 Pipeline 1F1B 气泡定量账本
# =============================================================================
def demo_collective_and_pipeline_math() -> None:
    print("\n=== 3. 集合通信带宽、TP 通信占比与 Pipeline Bubble 定量对比 ===")
    # 7B 模型单层参数量约 P_L ≈ 200M, hidden D = 4096, BF16 e = 2B
    # TP 通信计算比公式（来自 Megatron 分析）:
    # 每层每 microbatch 4 次 AllReduce (2 fwd + 2 bwd): 8 * ((t-1)/t) * b * s * d * e 字节
    # 每层计算量: 6 * b * s * P_L / t FLOPs
    # 通信/计算比 rho_TP = (4/3) * (t - 1) * d * e * (eta * F) / (P_L * beta)  (与 batch b, seq s 无关！)
    P_L = 200e6
    d = 4096
    e = 2
    eff_flops = 400e12  # H100 单卡实际有效算力 ~400 TFLOP/s (~40% MFU)
    links = [
        ("机内 NVLink 4 (单向 450 GB/s)", 450e9),
        ("跨机 IB NDR 400G (单向 50 GB/s)", 50e9),
    ]
    print("--- (a) Tensor Parallel (t=8) 通信时间 / 计算时间比 rho_TP ---")
    t = 8
    for name, beta in links:
        rho = (4.0 / 3.0) * (t - 1) * d * e * eff_flops / (P_L * beta)
        verdict = "可高效并行 (NVLink 域内)" if rho < 0.35 else "严重阻塞 (禁止跨机 TP!)"
        print(f"  {name:<34} -> rho_TP = {rho:>5.2f}x  [{verdict}]")

    print("\n--- (b) Ring AllReduce (S=14 GB, 7B BF16 梯度) 理论通信耗时 ---")
    S = 14e9
    for W in [8, 64]:
        # 机内 8 卡走 NVLink (450 GB/s)，跨机 64 卡瓶颈在 IB NIC (50 GB/s)
        beta = 450e9 if W == 8 else 50e9
        bus_bw_factor = 2.0 * (W - 1) / W
        t_ms = (bus_bw_factor * S / beta) * 1e3
        print(f"  W={W:2d} GPUs (@ {beta/1e9:3.0f} GB/s): 系数 2(W-1)/W = {bus_bw_factor:.4f} | 耗时 = {t_ms:6.1f} ms")

    print("\n--- (c) Pipeline Parallelism: GPipe vs 1F1B 气泡与激活显存 ---")
    print(f"{'Stages P':>8} | {'Microbatch M':>12} | {'Bubble (P-1)/(P-1+M)':>20} | {'GPipe 峰值激活':>14} | {'1F1B 峰值激活'}")
    print("-" * 76)
    for P, M in [(4, 4), (4, 8), (4, 16), (8, 32)]:
        bubble = (P - 1) / (P - 1 + M)
        print(f"{P:>8d} | {M:>12d} | {bubble * 100:>19.1f}% | {f'{M} 份 (O(M))':>14} | {f'{P} 份 (O(P))'}")


def main() -> None:
    demo_megatron_tp()
    demo_fsdp_zero3()
    demo_collective_and_pipeline_math()


if __name__ == "__main__":
    main()
