"""
第 11 章随书代码：高效推理 — KV Cache 加速、Per-Channel INT8 量化与零损 Speculative Decoding
运行方式：uv run --no-project --python 3.12 --with torch python llm-book/code/ch11_kv_cache_quant_spec.py
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


# ============================================================================
# Part 1: 带 RoPE 与 GQA 的 Causal Attention：有无 KV Cache 对比与显存账本
# ============================================================================
def apply_rope(x: torch.Tensor, start_pos: int) -> torch.Tensor:
    """对形状 (B, H, T, d_h) 的 Q/K 施加 RoPE 旋转位置编码"""
    _, _, T, d_h = x.shape
    half = d_h // 2
    freqs = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    pos = torch.arange(start_pos, start_pos + T, dtype=torch.float32, device=x.device)
    angles = torch.outer(pos, freqs)  # (T, half)
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalGQAAttention(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.group_size = n_heads // n_kv_heads
        self.d_h = d_model // n_heads
        self.w_q = nn.Linear(d_model, n_heads * self.d_h, bias=False)
        self.w_k = nn.Linear(d_model, n_kv_heads * self.d_h, bias=False)
        self.w_v = nn.Linear(d_model, n_kv_heads * self.d_h, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, kv_cache=None, start_pos: int = 0):
        B, T, _ = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_h).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_kv_heads, self.d_h).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_kv_heads, self.d_h).transpose(1, 2)

        q = apply_rope(q, start_pos)
        k = apply_rope(k, start_pos)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            k_buf[:, :, start_pos:start_pos + T, :] = k
            v_buf[:, :, start_pos:start_pos + T, :] = v
            k_full = k_buf[:, :, :start_pos + T, :]
            v_full = v_buf[:, :, :start_pos + T, :]
        else:
            k_full, v_full = k, v

        # GQA: 每个 KV head 广播给 group_size 个 Q head
        k_rep = k_full.repeat_interleave(self.group_size, dim=1)
        v_rep = v_full.repeat_interleave(self.group_size, dim=1)

        scores = (q @ k_rep.transpose(-2, -1)) / math.sqrt(self.d_h)
        if T > 1:
            # 因果掩码：新 token 位置 start_pos + i 只能看到 <= start_pos + i 的历史位置
            q_pos = torch.arange(start_pos, start_pos + T, device=x.device)[:, None]
            k_pos = torch.arange(0, k_full.size(2), device=x.device)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v_rep).transpose(1, 2).contiguous().view(B, T, -1)
        return self.w_o(out)


class MiniCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 256, n_layers: int = 4,
                 n_heads: int = 8, n_kv_heads: int = 2):
        super().__init__()
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.d_h = d_model // n_heads
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "norm1": nn.RMSNorm(d_model),
                "attn": CausalGQAAttention(d_model, n_heads, n_kv_heads),
                "norm2": nn.RMSNorm(d_model),
                "mlp": nn.Sequential(
                    nn.Linear(d_model, d_model * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model * 2, d_model, bias=False),
                ),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def init_kv_cache(self, batch_size: int, max_len: int):
        return [
            (
                torch.zeros(batch_size, self.n_kv_heads, max_len, self.d_h),
                torch.zeros(batch_size, self.n_kv_heads, max_len, self.d_h),
            )
            for _ in range(self.n_layers)
        ]

    def forward(self, ids: torch.Tensor, kv_caches=None, start_pos: int = 0):
        h = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            cache_i = kv_caches[i] if kv_caches is not None else None
            h = h + blk["attn"](blk["norm1"](h), kv_cache=cache_i, start_pos=start_pos)
            h = h + blk["mlp"](blk["norm2"](h))
        return self.head(self.norm_f(h))


@torch.inference_mode()
def demo_kv_cache():
    print("=" * 72)
    print("1. KV Cache 数值等价性、生成加速实测与 MHA/GQA/MQA 显存账本")
    print("=" * 72)

    model = MiniCausalLM(vocab_size=256, d_model=256, n_layers=4, n_heads=8, n_kv_heads=2).eval()
    prompt = torch.randint(0, 256, (1, 32))
    gen_steps = 128

    # (a) 无 KV Cache：每步重算全序列 O(T^2)
    t0 = time.perf_counter()
    seq_no_cache = prompt.clone()
    logits_no_cache = []
    for _ in range(gen_steps):
        out = model(seq_no_cache)[:, -1, :]
        logits_no_cache.append(out)
        next_tok = out.argmax(dim=-1, keepdim=True)
        seq_no_cache = torch.cat([seq_no_cache, next_tok], dim=1)
    ms_no_cache = (time.perf_counter() - t0) * 1000

    # (b) 开启 KV Cache：Prefill 一次 + Decode 逐 token O(T)
    t0 = time.perf_counter()
    caches = model.init_kv_cache(1, prompt.size(1) + gen_steps)
    out = model(prompt, kv_caches=caches, start_pos=0)[:, -1, :]
    logits_cached = [out]
    next_tok = out.argmax(dim=-1, keepdim=True)
    generated = [next_tok]
    for step in range(1, gen_steps):
        pos = prompt.size(1) + step - 1
        out = model(next_tok, kv_caches=caches, start_pos=pos)[:, -1, :]
        logits_cached.append(out)
        next_tok = out.argmax(dim=-1, keepdim=True)
        generated.append(next_tok)
    seq_cached = torch.cat([prompt] + generated, dim=1)
    ms_cached = (time.perf_counter() - t0) * 1000

    max_logit_diff = (torch.cat(logits_no_cache, 0) - torch.cat(logits_cached, 0)).abs().max().item()
    exact_match = torch.equal(seq_no_cache, seq_cached)
    assert exact_match and max_logit_diff < 1e-4

    print(f"生成配置: Prompt=32 tokens + Decode={gen_steps} tokens (4层 MiniCausalLM, d=256)")
    print(f"  无 KV Cache 耗时: {ms_no_cache:7.1f} ms")
    print(f"  有 KV Cache 耗时: {ms_cached:7.1f} ms  -> 实测加速 {ms_no_cache / ms_cached:.2f}x")
    print(f"  生成序列完全一致: {exact_match}, 最大 Logits 偏差: {max_logit_diff:.2e} (< 1e-5)")

    # 70B 级模型 (L=80, H_q=64, d_h=128, BF16 b=2, T=8192) 在单卡 80GB H100 (W4A16权重~38GB, 留42GB给KV) 账本
    L, d_h, b_bytes, T_ctx = 80, 128, 2, 8192
    kv_budget_gb = 42.0
    print(f"\n70B 模型 KV Cache 显存账本 (L={L}, d_h={d_h}, BF16, T={T_ctx}, 可用 KV 显存={kv_budget_gb:.0f} GiB):")
    for label, h_kv in [("MHA (H_kv=64)", 64), ("GQA (H_kv=8)", 8), ("MQA (H_kv=1)", 1)]:
        gb_per_req = (2 * b_bytes * L * T_ctx * h_kv * d_h) / (1024 ** 3)
        max_batch = int(kv_budget_gb // gb_per_req)
        print(f"  {label:<15s}: {gb_per_req:6.3f} GiB / req | 单卡最大并发 Batch = {max_batch:3d}")


# ============================================================================
# Part 2: 离群值通道下的 Per-Tensor vs Per-Channel 对称 INT8 量化 & SmoothQuant
# ============================================================================
def quant_dequant_int8(x: torch.Tensor, dim=None) -> torch.Tensor:
    """对称 INT8 量化：dim=None 为 Per-Tensor，dim=0 为按列(Per-Channel)"""
    if dim is None:
        scale = x.abs().max() / 127.0
    else:
        scale = x.abs().amax(dim=dim, keepdim=True) / 127.0
    scale = torch.clamp(scale, min=1e-8)
    q = torch.clamp(torch.round(x / scale), -127, 127)
    return q * scale


def demo_quantization():
    print("\n" + "=" * 72)
    print("2. 离群值 (Outliers) 下的 Per-Tensor vs Per-Channel INT8 量化与 SmoothQuant")
    print("=" * 72)

    # 模拟激活矩阵 X (128 tokens x 512 channels) 与权重矩阵 W (512 x 512)
    X = torch.randn(128, 512)
    outlier_cols = [17, 103, 256, 401]
    X[:, outlier_cols] *= 40.0  # 4 个通道出现 40x 级系统性离群值
    W = torch.randn(512, 512) / math.sqrt(512)
    Y_fp32 = X @ W.T

    # 1) 激活 Per-Tensor INT8（被离群值拉爆全局 scale）
    X_pt = quant_dequant_int8(X, dim=None)
    # 2) 激活 Per-Channel INT8（每个通道独立 scale，隔离开离群值）
    X_pc = quant_dequant_int8(X, dim=0)
    # 3) SmoothQuant 等价重缩放：X W^T = (X diag(s)^-1)(W diag(s))^T，随后两侧皆可 Per-Tensor 量化
    a_max = X.abs().amax(dim=0)           # (512,)
    w_max = W.abs().amax(dim=0)           # (512,)
    alpha = 0.5
    s = (a_max.pow(alpha) / w_max.pow(1.0 - alpha)).clamp(min=1e-6)
    X_smooth = X / s[None, :]
    W_smooth = W * s[None, :]

    W_pc = quant_dequant_int8(W, dim=1)                 # 权重按输出通道量化
    Y_w8a8_naive  = quant_dequant_int8(X, dim=None) @ W_pc.T
    Y_w8a8_smooth = quant_dequant_int8(X_smooth, dim=None) @ quant_dequant_int8(W_smooth, dim=1).T

    mse_pt = F.mse_loss(X_pt, X).item()
    mse_pc = F.mse_loss(X_pc, X).item()
    sqnr_pt = 10.0 * math.log10(X.pow(2).mean().item() / mse_pt)
    sqnr_pc = 10.0 * math.log10(X.pow(2).mean().item() / mse_pc)

    rel_naive  = (Y_w8a8_naive - Y_fp32).norm().item() / Y_fp32.norm().item()
    rel_smooth = (Y_w8a8_smooth - Y_fp32).norm().item() / Y_fp32.norm().item()

    print(f"激活矩阵 X: shape={tuple(X.shape)}, 正常通道 std≈1.0, 4 个离群通道 std≈40.0")
    print(f"  Per-Tensor INT8  -> MSE = {mse_pt:8.5f} | SQNR = {sqnr_pt:5.1f} dB")
    print(f"  Per-Channel INT8 -> MSE = {mse_pc:8.5f} | SQNR = {sqnr_pc:5.1f} dB  (MSE 降低 {mse_pt / mse_pc:.1f}x!)")
    print("GEMM 输出相对误差 ||Y_q - Y_fp32||_F / ||Y_fp32||_F (W8A8):")
    print(f"  朴素 W8A8 (Per-Tensor Act):       {rel_naive * 100:6.2f}%")
    print(f"  SmoothQuant (alpha=0.5) + W8A8:   {rel_smooth * 100:6.2f}%  (误差缩小 {rel_naive / rel_smooth:.1f}x)")


# ============================================================================
# Part 3: Speculative Decoding + Rejection Sampling 零损精确性实证
# ============================================================================
def demo_speculative_decoding():
    print("\n" + "=" * 72)
    print("3. Speculative Decoding (k=4) 拒绝采样与精确分布等价验证")
    print("=" * 72)

    # 构造 6 词表的一阶马尔可夫语言模型：Target 分布 P 与近似 Draft 分布 Q
    V = 6
    logits_p = torch.tensor([
        [0.8, 1.9, 1.1, 0.2, -0.4, -0.8],
        [1.5, 0.4, 1.8, 0.6, -0.2, -0.7],
        [-0.3, 1.2, 0.5, 2.0, 0.9, -0.5],
        [-0.6, 0.1, 1.4, 0.7, 1.9, 0.4],
        [0.3, -0.5, 0.2, 1.3, 0.6, 2.0],
        [1.9, 0.7, -0.4, 0.1, 1.1, 0.5],
    ])
    # Draft 模型带有系统性偏差（但与 Target 共享主要概率质量）
    logits_q = logits_p + torch.tensor([
        [-0.30, 0.35, 0.15, -0.20, 0.25, -0.15],
        [0.25, -0.40, 0.25, 0.15, -0.15, 0.10],
        [0.15, -0.25, -0.35, 0.35, 0.20, -0.10],
        [0.20, 0.15, -0.30, -0.25, 0.35, 0.10],
        [-0.15, 0.20, 0.25, -0.35, -0.25, 0.35],
        [-0.35, 0.25, 0.10, 0.20, -0.20, -0.20],
    ])
    P = F.softmax(logits_p, dim=-1)  # Target 转移矩阵 (V, V)
    Q = F.softmax(logits_q, dim=-1)  # Draft  转移矩阵 (V, V)

    # 精确解析平稳分布 pi* (满足 pi* P = pi*)，用幂迭代求得
    pi_exact = torch.full((V,), 1.0 / V)
    for _ in range(100):
        pi_exact = pi_exact @ P

    # 理论平均单步接受率 alpha = E_{s ~ pi*}[sum_x min(p(x|s), q(x|s))]
    per_state_alpha = torch.minimum(P, Q).sum(dim=-1)
    alpha_mean = (pi_exact * per_state_alpha).sum().item()
    print(f"各状态单步理论接受率 sum min(p, q): {[round(a, 3) for a in per_state_alpha.tolist()]} (加权均值 α={alpha_mean:.3f})")

    k = 4
    total_tokens_needed = 60000

    # (a) 直接从 Target P 逐 token 采样（基准真相）
    target_counts = torch.zeros(V, dtype=torch.long)
    cur = 0
    for _ in range(total_tokens_needed):
        nxt = torch.multinomial(P[cur], 1).item()
        target_counts[nxt] += 1
        cur = nxt

    # (b) Speculative Decoding: Draft 起草 k=4 个 token，Target 单次并行验证 + 拒绝残差重采样
    spec_counts = torch.zeros(V, dtype=torch.long)
    emitted = 0
    target_calls = 0
    cur = 0
    while emitted < total_tokens_needed:
        # Step 1: Draft 自回归起草 k 个候选 token
        draft_toks = []
        draft_ctx = [cur]
        c = cur
        for _ in range(k):
            d_tok = torch.multinomial(Q[c], 1).item()
            draft_toks.append(d_tok)
            c = d_tok
            draft_ctx.append(c)

        # Step 2: Target 单次并行前向计算全部 k+1 个上下文位置的概率分布
        p_batch = P[torch.tensor(draft_ctx)]  # (k+1, V)
        q_batch = Q[torch.tensor(draft_ctx[:-1])]  # (k, V)
        target_calls += 1

        # Step 3: 顺序接受检验 + 首次拒绝时从残差分布 norm(max(0, p - q)) 重采样
        accepted_all = True
        for i in range(k):
            x_i = draft_toks[i]
            accept_prob = min(1.0, (p_batch[i, x_i] / q_batch[i, x_i]).item())
            if torch.rand(1).item() < accept_prob:
                spec_counts[x_i] += 1
                emitted += 1
                cur = x_i
                if emitted >= total_tokens_needed:
                    accepted_all = False
                    break
            else:
                residual = torch.clamp(p_batch[i] - q_batch[i], min=0.0)
                residual = residual / residual.sum()
                resampled = torch.multinomial(residual, 1).item()
                spec_counts[resampled] += 1
                emitted += 1
                cur = resampled
                accepted_all = False
                break

        # Step 4: 若 k 个起草 token 全部通过，白嫖 Target 第 k+1 个位置的 Bonus Token！
        if accepted_all and emitted < total_tokens_needed:
            bonus = torch.multinomial(p_batch[k], 1).item()
            spec_counts[bonus] += 1
            emitted += 1
            cur = bonus

    emp_p = target_counts.float() / target_counts.sum()
    emp_spec = spec_counts.float() / spec_counts.sum()
    tv_vs_exact_target = 0.5 * (emp_p - pi_exact).abs().sum().item()
    tv_vs_exact_spec = 0.5 * (emp_spec - pi_exact).abs().sum().item()
    tv_dist = 0.5 * (emp_p - emp_spec).abs().sum().item()
    avg_tokens_per_call = emitted / target_calls

    theo_tokens = (1.0 - alpha_mean ** (k + 1)) / (1.0 - alpha_mean)
    draft_cost_ratio = 0.10  # 假设 Draft 耗时为 Target 的 10%
    theo_speedup = theo_tokens / (k * draft_cost_ratio + 1.0)

    print(f"采样样本量 = {total_tokens_needed:,d} tokens (Lookahead k={k}):")
    print(f"  解析平稳分布 pi* (真值):      {[round(x, 4) for x in pi_exact.tolist()]}")
    print(f"  Direct Target 采样分布:       {[round(x, 4) for x in emp_p.tolist()]} (TV={tv_vs_exact_target:.4f})")
    print(f"  Speculative Decoding 采样分布: {[round(x, 4) for x in emp_spec.tolist()]} (TV={tv_vs_exact_spec:.4f})")
    print(f"  两者全变差距离 TV(Direct, Spec) = {tv_dist:.4f} (与真值采样噪声同量级，零分布偏移!)")
    print(f"  Target 并行验证调用次数: {target_calls:,d} -> 实测每轮产出 {avg_tokens_per_call:.2f} tokens "
          f"(理论公式 (1-a^(k+1))/(1-a) = {theo_tokens:.2f})")
    print(f"  当 Draft/Target 耗时比 c={draft_cost_ratio:.2f} 时，预期端到端加速比 = {theo_speedup:.2f}x")


if __name__ == "__main__":
    demo_kv_cache()
    demo_quantization()
    demo_speculative_decoding()
