"""Chapter 4: Byte-Level BPE Tokenizer, Embedding Lookup & Decoding Strategies.

Pure PyTorch + stdlib implementation for systems engineers:
  1. Trainable Byte-Level BPE Tokenizer (~55 lines) with UTF-8 byte safety
  2. nn.Embedding O(1) index lookup vs dense one-hot matmul verification
  3. Unified Autoregressive Sampler: Greedy, Temperature, Top-k, and Top-p
"""

from collections import Counter
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── 1. Byte-Level BPE Tokenizer (~55 lines) ──────────────────────────────────
class ByteLevelBPETokenizer:
    """Minimal byte-level BPE: base vocab = 256 raw UTF-8 bytes (zero OOV)."""

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    @staticmethod
    def _pair_counts(ids: list[int]) -> Counter:
        return Counter(zip(ids, ids[1:]))

    @staticmethod
    def _merge_once(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        out, i, n = [], 0, len(ids)
        while i < n:
            if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    def train(self, text: str, num_merges: int = 48) -> list[tuple[int, bytes, int]]:
        ids = list(text.encode("utf-8"))
        history = []
        for step in range(num_merges):
            counts = self._pair_counts(ids)
            if not counts:
                break
            best_pair, freq = counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = 256 + step
            ids = self._merge_once(ids, best_pair, new_id)
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]
            history.append((new_id, self.vocab[new_id], freq))
        return history

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            counts = self._pair_counts(ids)
            # Pick the pair with the earliest (lowest) learned merge ID
            pair = min(counts, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge_once(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.vocab[i] for i in ids)
        return raw.decode("utf-8", errors="replace")


# ── 2. Embedding Table Lookup vs One-Hot Matmul ──────────────────────────────
def verify_embedding_lookup():
    torch.manual_seed(42)
    vocab_size, d_model, batch_size, seq_len = 8192, 256, 8, 64
    emb = nn.Embedding(vocab_size, d_model)
    token_ids = torch.randint(0, vocab_size, (batch_size, seq_len))

    # (a) Standard nn.Embedding == direct row indexing weight[ids]
    out_emb = emb(token_ids)
    out_idx = emb.weight[token_ids]

    # (b) Mathematical equivalent: dense one-hot matmul (V times more work!)
    one_hot = F.one_hot(token_ids, num_classes=vocab_size).float()
    out_matmul = one_hot @ emb.weight

    # Quick wall-clock micro-benchmark on CPU
    t0 = time.perf_counter()
    for _ in range(30):
        _ = emb(token_ids)
    t_lookup_ms = (time.perf_counter() - t0) * 1000 / 30

    t0 = time.perf_counter()
    for _ in range(30):
        _ = F.one_hot(token_ids, num_classes=vocab_size).float() @ emb.weight
    t_matmul_ms = (time.perf_counter() - t0) * 1000 / 30

    print("\n=== 2. nn.Embedding = O(1) 数组索引查表（非稠密矩阵乘法） ===")
    print(f"token_ids shape: {tuple(token_ids.shape)} -> output shape: {tuple(out_emb.shape)}")
    print(f"max |emb(ids) - weight[ids]|     = {(out_emb - out_idx).abs().max().item():.2e}")
    print(f"max |emb(ids) - one_hot @ W|     = {(out_emb - out_matmul).abs().max().item():.2e}")
    print(f"avg latency: lookup = {t_lookup_ms:.3f} ms vs one_hot@W = {t_matmul_ms:.3f} ms "
          f"({t_matmul_ms / max(t_lookup_ms, 1e-6):.1f}x faster)")


# ── 3. Unified Autoregressive Sampler (Temperature / Top-k / Top-p) ──────────
def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[int, torch.Tensor, int]:
    """Return (sampled_id, filtered_probs, num_kept_candidates)."""
    if temperature <= 0.0:
        idx = int(torch.argmax(logits).item())
        probs = torch.zeros_like(logits)
        probs[idx] = 1.0
        return idx, probs, 1

    scaled = logits / temperature

    # Top-k: keep only the k highest logits
    if 0 < top_k < scaled.numel():
        kth_val = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth_val, float("-inf"))

    # Top-p (Nucleus): sort descending and mask tail beyond cumulative mass p
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Shift right by 1 so the token that first crosses top_p is kept
        remove = (cum_probs - sorted_probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf"))
        scaled.scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    kept = int((probs > 0).sum().item())
    next_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return next_id, probs, kept


def demo_decoding():
    candidates = [
        "NULL", "nullptr", "0", "buf", "err", "ptr", "size", "void", "free", "exit"
    ]
    # Simulated next-token logits after prompt: "void *p = malloc(n); if (p == "
    logits = torch.tensor([4.6, 3.8, 3.1, 1.9, 1.4, 0.9, 0.2, -0.3, -0.8, -1.5])

    print("\n=== 3. Decoding 策略对比：Greedy / Temperature / Top-k / Top-p ===")
    print('Prompt: "void *p = malloc(n); if (p == "')
    configs = [
        ("Greedy (τ=0.0)", 0.0, 0, 1.0),
        ("Low Temp (τ=0.5)", 0.5, 0, 1.0),
        ("Raw Softmax (τ=1.0)", 1.0, 0, 1.0),
        ("High Temp (τ=1.8)", 1.8, 0, 1.0),
        ("Top-k (τ=1.0, k=3)", 1.0, 3, 1.0),
        ("Top-p (τ=1.0, p=0.90)", 1.0, 0, 0.90),
        ("Top-p (τ=1.5, p=0.85)", 1.5, 0, 0.85),
    ]
    for idx, (name, temp, k, p) in enumerate(configs):
        gen = torch.Generator().manual_seed(100 + idx)
        draws = []
        probs_ref, kept_ref = None, 0
        for _ in range(6):
            tok_id, probs, kept = sample_next_token(logits, temp, k, p, gen)
            draws.append(candidates[tok_id])
            probs_ref, kept_ref = probs, kept
        nz = probs_ref[probs_ref > 0]
        entropy = max(0.0, -(nz * nz.log2()).sum().item())
        top3 = ", ".join(f"{candidates[i]}:{probs_ref[i]:.2f}" for i in range(3))
        print(f"  {name:<22} | kept={kept_ref:2d} | H={entropy:.2f} bits | "
              f"top3=[{top3}] | 6 draws={draws}")


def main():
    corpus = (
        "void *malloc_buffer(size_t size) { return malloc(size); }\n"
        "void free_buffer(void *buffer) { if (buffer != NULL) free(buffer); }\n"
        "void *alloc_page(size_t size) { return malloc_buffer(size); }\n"
        "系统编程与语言模型：malloc_buffer 分配内存，free_buffer 释放内存。\n"
        "malloc_buffer(4096); free_buffer(ptr); malloc_buffer(8192);\n"
    )
    tok = ByteLevelBPETokenizer()
    merges = tok.train(corpus, num_merges=36)

    print("=== 1. Byte-Level BPE 训练与压缩率 ===")
    print(f"Base vocab: 256 bytes -> Trained vocab: {len(tok.vocab)} tokens ({len(merges)} merges)")
    print("Top-8 learned merges:")
    for new_id, raw_bytes, freq in merges[:8]:
        label = raw_bytes.decode("utf-8", errors="replace").replace("\n", "\\n")
        print(f"  id={new_id:3d}  freq={freq:2d}  token={label!r}")

    samples = [
        "malloc_buffer(4096); free_buffer(ptr);",
        "系统编程：malloc_buffer 分配内存！🚀",
    ]
    for s in samples:
        raw_len = len(s.encode("utf-8"))
        ids = tok.encode(s)
        decoded = tok.decode(ids)
        assert decoded == s, "Round-trip UTF-8 decode mismatch!"
        ratio = raw_len / len(ids)
        print(f"\nText: {s!r}")
        print(f"  UTF-8 bytes: {raw_len} -> BPE tokens: {len(ids)} (compression: {ratio:.2f}x)")
        print(f"  IDs: {ids[:14]}{' ...' if len(ids) > 14 else ''}")
        print(f"  Round-trip lossless: {decoded == s}")

    verify_embedding_lookup()
    demo_decoding()


if __name__ == "__main__":
    main()
