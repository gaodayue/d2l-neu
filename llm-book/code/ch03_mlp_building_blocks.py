"""
Chapter 3: Linear/GEMM、数值稳定 Softmax/Cross-Entropy、RMSNorm、SwiGLU 与深层残差梯度流
运行方式: uv run --no-project --python 3.12 --with torch python llm-book/code/ch03_mlp_building_blocks.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 朴素 vs 数值稳定 Softmax & Cross-Entropy（Log-Sum-Exp 技巧）
# ==============================================================================
def naive_softmax(logits: torch.Tensor) -> torch.Tensor:
    exps = torch.exp(logits)
    return exps / exps.sum(dim=-1, keepdim=True)


def stable_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    # 减去每行最大值，指数输入恒 <= 0，杜绝上溢 Inf
    m = logits.max(dim=-1, keepdim=True).values
    shifted = logits - m
    log_sum_exp = torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
    return shifted - log_sum_exp


def stable_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    log_probs = stable_log_softmax(logits)
    # 沿最后一维取出每个样本真实类别对应的 log p(y_i)
    nll = -log_probs[torch.arange(logits.size(0), device=logits.device), targets]
    return nll.mean()


def demo_softmax_and_ce():
    print("=== 1. 朴素 vs Log-Sum-Exp 稳定 Softmax 与 Cross-Entropy ===")
    huge_logits = torch.tensor([[1000.0, 1001.0, 999.0]])
    print(f"输入超大 logits = {huge_logits[0].tolist()}")
    print(f"  naive_softmax  -> {naive_softmax(huge_logits)[0].tolist()}  (exp(1000)=inf -> inf/inf=NaN!)")
    stable_p = torch.exp(stable_log_softmax(huge_logits))[0]
    print(f"  stable_softmax -> {[round(x, 6) for x in stable_p.tolist()]}  (数值完全健康)")

    torch.manual_seed(7)
    logits = torch.randn(8, 50) * 5.0 + 200.0  # 故意整体抬高 +200 测试稳定性
    targets = torch.randint(0, 50, (8,))
    loss_ours = stable_cross_entropy(logits, targets)
    loss_ref = F.cross_entropy(logits, targets)
    ppl = math.exp(loss_ours.item())
    print(f"\n8 样本 × 50 词表 Cross-Entropy 对拍 (logits 偏移 +200):")
    print(f"  手写 stable_cross_entropy = {loss_ours.item():.6f}")
    print(f"  PyTorch F.cross_entropy   = {loss_ref.item():.6f}")
    print(f"  绝对误差 = {abs(loss_ours.item() - loss_ref.item()):.2e} | Perplexity (e^loss) = {ppl:.2f}")


# ==============================================================================
# 2. 现代 LLM 核心组件: RMSNorm & SwiGLU FFN
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 在 FP32 中计算均方根更稳妥（工程习惯）
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUFFN(nn.Module):
    """Llama / Qwen / DeepSeek 标配前馈网络: (SiLU(x W_gate) * (x W_up)) W_down"""
    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_hidden, bias=False)
        self.w_up = nn.Linear(d_model, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def demo_rmsnorm_and_swiglu():
    print("\n=== 2. 手写 RMSNorm 与 SwiGLU FFN 验证 ===")
    torch.manual_seed(42)
    B, T, D = 2, 16, 256
    x = torch.randn(B, T, D) * 3.5 + 1.2

    ours_norm = RMSNorm(D, eps=1e-6)
    ref_norm = nn.RMSNorm(D, eps=1e-6)
    y_ours = ours_norm(x)
    y_ref = ref_norm(x)
    max_diff = (y_ours - y_ref).abs().max().item()
    rms_after = y_ours.pow(2).mean(dim=-1).sqrt().mean().item()
    print(f"RMSNorm vs nn.RMSNorm 最大误差 = {max_diff:.2e}")
    print(f"  归一化前平均 RMS = {x.pow(2).mean(dim=-1).sqrt().mean().item():.3f} -> 归一化后 = {rms_after:.4f}")

    # 参数等量对比: 传统 2 矩阵 MLP (4D) vs 3 矩阵 SwiGLU (~8/3 D，对齐到 64 倍数)
    d_swiglu = int(round((8 * D / 3) / 64)) * 64  # 682.6 -> 704 (或 640)
    ffn = SwiGLUFFN(D, d_swiglu)
    out = ffn(y_ours)
    n_params = sum(p.numel() for p in ffn.parameters())
    classic_params = 2 * D * (4 * D)
    print(f"SwiGLU(D={D}, d_hidden={d_swiglu}): 输入 {tuple(y_ours.shape)} -> 输出 {tuple(out.shape)}")
    print(f"  SwiGLU 参数量 = {n_params:,} | 传统 4D MLP 参数量 = {classic_params:,} (比值 {n_params/classic_params:.2f}x)")


# ==============================================================================
# 3. 深度 L=32 网络反向梯度流对比: Plain MLP vs Residual + Pre-RMSNorm
# ==============================================================================
def measure_grad_flow(mode: str, depth: int = 32, dim: int = 128, init_std: float = 0.08):
    torch.manual_seed(123)
    layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(depth)])
    norms = nn.ModuleList([RMSNorm(dim) for _ in range(depth)])
    for lin in layers:
        nn.init.normal_(lin.weight, mean=0.0, std=init_std)

    h = torch.randn(16, dim, requires_grad=True)
    acts = []
    for l in range(depth):
        if mode == "plain":
            h = F.silu(layers[l](h))
        elif mode == "pre_rmsnorm_res":
            # Pre-RMSNorm + Residual 恒等总线: h_{l+1} = h_l + (1/sqrt(L)) * f(RMSNorm(h_l))
            h = h + (1.0 / math.sqrt(depth)) * F.silu(layers[l](norms[l](h)))
        h.retain_grad()
        acts.append(h)

    # 在顶层注入单位范数的上游梯度信号，纯净观测反向传播跨 32 层的衰减/放大倍数
    upstream = torch.randn_like(h)
    upstream = upstream / upstream.norm()
    loss = (h * upstream).sum()
    loss.backward()
    return [a.grad.norm().item() for a in acts]


def demo_depth32_gradflow():
    print("\n=== 3. 深度 L=32 反向梯度范数 ||dL/dh_l|| 对比 (Plain MLP vs Residual + Pre-RMSNorm) ===")
    depth, dim = 32, 128
    # 对 dim=128 的 SiLU 层，临界 std 约 ~0.125；0.08 会指数消失，0.18 会指数爆炸
    g_vanish = measure_grad_flow("plain", depth=depth, dim=dim, init_std=0.08)
    g_explode = measure_grad_flow("plain", depth=depth, dim=dim, init_std=0.18)
    g_res = measure_grad_flow("pre_rmsnorm_res", depth=depth, dim=dim, init_std=1.0 / math.sqrt(dim))

    probes = [0, 7, 15, 23, 31]  # Layer 1, 8, 16, 24, 32
    print(f"  {'架构 / 初始化':26s} | {'Layer 1':>10s} | {'Layer 8':>10s} | {'Layer 16':>10s} | {'Layer 24':>10s} | {'Layer 32':>10s} | {'L1/L32 比值':>11s}")
    print("  " + "-" * 102)
    for label, g in [
        ("Plain MLP (std=0.08)",     g_vanish),
        ("Plain MLP (std=0.18)",     g_explode),
        ("Residual + Pre-RMSNorm",   g_res),
    ]:
        vals = " | ".join(f"{g[i]:10.2e}" for i in probes)
        ratio = g[0] / max(g[-1], 1e-38)
        print(f"  {label:26s} | {vals} | {ratio:11.2e}")


if __name__ == "__main__":
    demo_softmax_and_ce()
    demo_rmsnorm_and_swiglu()
    demo_depth32_gradflow()
