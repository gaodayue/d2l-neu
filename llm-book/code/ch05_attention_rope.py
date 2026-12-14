"""Chapter 5: Scaled Dot-Product Attention, Multi-Head Attention, and RoPE.

Pure PyTorch implementation for systems engineers:
  1. precompute_rope_freqs & apply_rope: norm preservation + relative-distance invariance
  2. CausalSelfAttention: fused W_qkv, Multi-Head split, RoPE, explicit causal masked softmax
  3. Numerical equivalence check against F.scaled_dot_product_attention(..., is_causal=True)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 1. Rotary Position Embeddings (RoPE) ─────────────────────────────────────
def precompute_rope_freqs(
    max_seq_len: int, head_dim: int, base: float = 10000.0, device=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cos/sin tables of shape (max_seq_len, head_dim // 2) in FP32."""
    assert head_dim % 2 == 0, "head_dim must be even for 2D planar rotations"
    pos = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    angles = torch.outer(pos, freqs)  # (max_seq_len, head_dim // 2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply 2D rotations to adjacent feature pairs of x: (B, H, T, d_h)."""
    T = x.shape[-2]
    # Broadcast (1, 1, T, d_h // 2) across batch & heads
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * c - x_odd * s
    out_odd = x_even * s + x_odd * c
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


def verify_rope_properties():
    torch.manual_seed(7)
    max_len, head_dim = 1024, 64
    cos, sin = precompute_rope_freqs(max_len, head_dim)

    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def rope_at(vec: torch.Tensor, pos: int) -> torch.Tensor:
        return apply_rope(vec, cos[pos : pos + 1], sin[pos : pos + 1])

    q_m = rope_at(q, 12)
    k_n = rope_at(k, 5)
    base_dot = (q_m * k_n).sum().item()

    print("=== 1. RoPE 正交保范性与相对位移不变性验证 ===")
    print(f"||q||_2 = {q.norm().item():.6f}, ||R_12 q||_2 = {q_m.norm().item():.6f} "
          f"(norm diff = {abs(q.norm().item() - q_m.norm().item()):.2e})")
    print(f"Base dot <R_12 q, R_5 k> (m - n = 7): {base_dot:+.6f}")

    for shift in (1, 17, 128, 500):
        shifted_dot = (rope_at(q, 12 + shift) * rope_at(k, 5 + shift)).sum().item()
        print(f"  shift +{shift:<3d} -> <R_{12+shift:<3d} q, R_{5+shift:<3d} k> = "
              f"{shifted_dot:+.6f}  |diff| = {abs(shifted_dot - base_dot):.2e}")

    # Contrast with additive sinusoidal encoding: shifting both positions breaks invariance
    pos = torch.arange(max_len, dtype=torch.float32)[:, None]
    omega = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    P = torch.stack((torch.sin(pos * omega), torch.cos(pos * omega)), dim=-1).flatten(-2)
    add_base = ((q[0, 0, 0] + P[12]) @ (k[0, 0, 0] + P[5])).item()
    add_shift = ((q[0, 0, 0] + P[12 + 17]) @ (k[0, 0, 0] + P[5 + 17])).item()
    print(f"Contrast (Additive Sinusoidal, shift +17): |diff| = {abs(add_shift - add_base):.3f} (O(1) drift!)")


# ── 2. Multi-Head Causal Self-Attention with RoPE ────────────────────────────
class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention with fused QKV projection and RoPE."""

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int = 512):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # Fused QKV GEMM: 1 large kernel launch instead of 3 small ones
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        cos, sin = precompute_rope_freqs(max_seq_len, self.head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k, v = self.w_qkv(x).chunk(3, dim=-1)
        # (B, T, D) -> (B, T, H, d_h) -> (B, H, T, d_h)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # Rotate Q and K only; V stays unrotated so retrieved content is shift-invariant
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        return q, k, v

    def forward(self, x: torch.Tensor, use_sdpa: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = x.shape
        q, k, v = self._project_qkv(x)
        if use_sdpa:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            weights = None
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
            causal_mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
            scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
            weights = F.softmax(scores, dim=-1)
            y = weights @ v  # (B, H, T, d_h)
        # Merge heads: (B, H, T, d_h) -> (B, T, H, d_h) -> (B, T, D)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.w_o(y), weights


def verify_attention_and_sdpa():
    torch.manual_seed(42)
    B, T, D, H = 2, 16, 128, 4
    attn = CausalSelfAttention(d_model=D, n_heads=H, max_seq_len=64)
    x = torch.randn(B, T, D)

    y_manual, weights = attn(x, use_sdpa=False)
    y_sdpa, _ = attn(x, use_sdpa=True)
    max_diff = (y_manual - y_sdpa).abs().max().item()

    # Check strict causality: upper triangle (j > i) must be exact 0
    upper = torch.triu(weights, diagonal=1)
    upper_max = upper.abs().max().item()

    # Verify future token perturbation cannot leak into past outputs
    x_perturbed = x.clone()
    x_perturbed[:, -1, :] += 100.0  # Perturb only the last token
    y_perturbed, _ = attn(x_perturbed, use_sdpa=False)
    past_leak = (y_manual[:, :-1, :] - y_perturbed[:, :-1, :]).abs().max().item()

    print("\n=== 2. CausalSelfAttention 手写实现 vs PyTorch SDPA 数值对齐 ===")
    print(f"Input shape: {tuple(x.shape)} -> Output shape: {tuple(y_manual.shape)}")
    print(f"Attention weights shape: {tuple(weights.shape)} (B, H, T, T)")
    print(f"max |manual - F.scaled_dot_product_attention| = {max_diff:.2e} (< 1e-5 PASSED: {max_diff < 1e-5})")
    print(f"Upper-triangle max weight (future leak check) = {upper_max:.2e}")
    print(f"Perturb token t={T-1} by +100 -> max change on t<={T-2} = {past_leak:.2e}")

    # Show 1/sqrt(d_h) scaling variance check
    print("\n=== 3. 1/sqrt(d_h) 缩放方差对比（随机 N(0,1) Q/K） ===")
    for d_h in (16, 64, 256):
        q_r = torch.randn(512, 32, d_h)
        k_r = torch.randn(512, 32, d_h)
        raw_s = q_r @ k_r.transpose(-2, -1)
        scl_s = raw_s / math.sqrt(d_h)
        p_raw = F.softmax(raw_s, dim=-1)
        p_scl = F.softmax(scl_s, dim=-1)
        h_raw = -(p_raw * (p_raw + 1e-12).log()).sum(-1).mean().item()
        h_scl = -(p_scl * (p_scl + 1e-12).log()).sum(-1).mean().item()
        print(f"  d_h={d_h:3d} | unscaled std={raw_s.std().item():5.2f}, H={h_raw:.2f} nats | "
              f"scaled std={scl_s.std().item():4.2f}, H={h_scl:.2f} nats")


def main():
    verify_rope_properties()
    verify_attention_and_sdpa()


if __name__ == "__main__":
    main()
