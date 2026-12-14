"""Chapter 6: Complete Modern Mini-GPT (Pre-RMSNorm + RoPE + SwiGLU + Weight Tying).

Zero-dependency native PyTorch implementation (~145 lines of core model + training)
that trains end-to-end on CPU in a few seconds and generates structured systems code.
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 1. Core Building Blocks (Llama / Modern GPT Recipe) ──────────────────────
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope(max_len: int, head_dim: int, base: float = 10000.0):
    pos = torch.arange(max_len, dtype=torch.float32)
    freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    ang = torch.outer(pos, freq)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[-2]
    c, s = cos[:T].to(x.dtype)[None, None], sin[:T].to(x.dtype)[None, None]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.w_qkv(x).chunk(3, dim=-1)
        q, k, v = (u.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for u in (q, k, v))
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.w_o(y.transpose(1, 2).contiguous().view(B, T, D))


class SwiGLU(nn.Module):
    """Gated FFN with width ~ 8/3 * d_model to match classic 4d GELU param budget."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Decoder Block: uninterrupted residual stream."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 96, n_heads: int = 4, n_layers: int = 4, max_len: int = 128):
        super().__init__()
        self.max_len = max_len
        d_ff = ((int(8 * d_model / 3) + 15) // 16) * 16  # 256 when d_model=96
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        cos, sin = precompute_rope(max_len, d_model // n_heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                # GPT-2 residual branch scaling: prevents stream variance from growing as O(L)
                std = 0.02 / math.sqrt(2 * n_layers) if name.endswith(("w_o", "w_down")) else 0.02
                nn.init.normal_(m.weight, std=std)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(idx)  # (B, T, D)
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin)
        # Weight Tying: reuse tok_emb.weight^T as the output LM head
        return F.linear(self.final_norm(h), self.tok_emb.weight)  # (B, T, V)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.7, top_k: int = 8) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.max_len :]
            logits = self(ctx)[:, -1, :]
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx


# ── 2. End-to-End CPU Training & Generation ──────────────────────────────────
CORPUS = (
    "struct Page { uint64_t pfn; uint32_t refcount; bool dirty; };\n"
    "void *alloc_page(Pool *p) { if (p->free == 0) return NULL; p->free--; return p->head++; }\n"
    "void free_page(Pool *p, Page *pg) { if (pg->refcount == 0) p->free++; }\n"
    "int ring_push(Ring *r, int val) { if (r->len == r->cap) return -1; r->buf[r->tail++ % r->cap] = val; return 0; }\n"
    "int ring_pop(Ring *r, int *out) { if (r->len == 0) return -1; *out = r->buf[r->head++ % r->cap]; return 0; }\n"
    "void spin_lock(atomic_int *lk) { while (atomic_exchange(lk, 1)) { cpu_relax(); } }\n"
    "void spin_unlock(atomic_int *lk) { atomic_store(lk, 0); }\n"
) * 18


def main():
    torch.manual_seed(42)
    chars = sorted(set(CORPUS))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in CORPUS], dtype=torch.long)

    V, D, H, L, T_ctx = len(chars), 96, 4, 4, 64
    model = MiniGPT(vocab_size=V, d_model=D, n_heads=H, n_layers=L, max_len=T_ctx)

    # Parameter accounting breakdown
    p_emb = model.tok_emb.weight.numel()
    p_attn = sum(p.numel() for blk in model.blocks for p in blk.attn.parameters())
    p_ffn = sum(p.numel() for blk in model.blocks for p in blk.ffn.parameters())
    p_norm = sum(p.numel() for blk in model.blocks for p in (*blk.norm1.parameters(), *blk.norm2.parameters()))
    p_norm += model.final_norm.weight.numel()
    p_total = sum(p.numel() for p in model.parameters())

    print("=== 1. Mini-GPT 参数账本 (Weight Tying 共享输入/输出 Embedding) ===")
    print(f"Config: V={V}, L={L}, D={D}, H={H} (d_h={D//H}), d_ff={model.blocks[0].ffn.w_gate.out_features}")
    print(f"  Token Emb (+ Tied LM Head): {p_emb:>8,} ({100*p_emb/p_total:5.1f}%)")
    print(f"  Attention ({L} x 4*D^2)     : {p_attn:>8,} ({100*p_attn/p_total:5.1f}%)")
    print(f"  SwiGLU FFN ({L} x 3*D*d_ff) : {p_ffn:>8,} ({100*p_ffn/p_total:5.1f}%)")
    print(f"  RMSNorm gains             : {p_norm:>8,} ({100*p_norm/p_total:5.1f}%)")
    print(f"  Total trainable params    : {p_total:>8,} (rule of thumb 12*L*D^2 = {12*L*D*D:,})")

    # Selective AdamW: decay 2D weight matrices only, never 1D RMSNorm gains
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=4e-3,
    )

    steps, batch_size = 160, 24
    print(f"\n=== 2. 端到端 CPU 训练 ({steps} steps, B={batch_size}, T={T_ctx}) ===")
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Cosine LR schedule with 15-step linear warmup
        if step <= 15:
            lr = 4e-3 * step / 15
        else:
            prog = (step - 15) / (steps - 15)
            lr = 4e-4 + 0.5 * (4e-3 - 4e-4) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        starts = torch.randint(0, len(data) - T_ctx - 1, (batch_size,))
        x = torch.stack([data[i : i + T_ctx] for i in starts])
        y = torch.stack([data[i + 1 : i + T_ctx + 1] for i in starts])

        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (1, 20, 50, 100, 160):
            ppl = math.exp(min(loss.item(), 20.0))
            print(f"  step {step:3d}/{steps} | lr={lr:.4f} | loss={loss.item():.4f} | ppl={ppl:6.2f}")

    elapsed = time.perf_counter() - t0
    tok_per_sec = (steps * batch_size * T_ctx) / elapsed
    print(f"Done in {elapsed:.2f}s ({tok_per_sec:,.0f} tok/s on CPU)")

    print("\n=== 3. 自回归补全生成 (Greedy & Top-k Sampling) ===")
    prompts = ["void *alloc_page(", "void spin_lock(", "int ring_push("]
    for prompt in prompts:
        ctx = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long)
        out_ids = model.generate(ctx, max_new_tokens=104, temperature=0.0)[0].tolist()
        text = "".join(itos[i] for i in out_ids).split("\n")[0]
        print(f"  [Greedy] {text}")
    ctx = torch.tensor([[stoi[c] for c in "struct Page {"]], dtype=torch.long)
    out_ids = model.generate(ctx, max_new_tokens=64, temperature=0.7, top_k=5)[0].tolist()
    text = "".join(itos[i] for i in out_ids).split("\n")[0]
    print(f"  [Sample] {text}")


if __name__ == "__main__":
    main()
