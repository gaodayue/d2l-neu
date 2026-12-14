"""
Chapter 2: Autograd 计算图、反向传播、手写 AdamW 与训练显存账本
运行方式: uv run --no-project --python 3.12 --with torch python llm-book/code/ch02_autograd_optim.py
"""

import math
import torch


# ==============================================================================
# 1. 35 行微型标量 Autograd 引擎（动态 DAG 录制 + 拓扑逆序求导）
# ==============================================================================
class Value:
    def __init__(self, data, children=(), op=""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(children)
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __pow__(self, power):
        out = Value(self.data ** power, (self,), f"**{power}")
        def _backward():
            self.grad += (power * (self.data ** (power - 1))) * out.grad
        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (other * -1.0 if isinstance(other, Value) else Value(-other))

    def backward(self):
        topo, visited = [], set()
        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def demo_micro_autograd():
    print("=== 1. 手写 35 行 Value DAG Autograd vs torch.autograd ===")
    # 计算图: L = (w * x + b - y)^2，并额外验证扇出（w 被使用两次: L2 = L + 0.1 * w^2）
    w_v, x_v, b_v, y_v = Value(0.8), Value(2.0), Value(-0.5), Value(3.0)
    pred_v = w_v * x_v + b_v
    loss_v = (pred_v - y_v) ** 2 + (w_v ** 2) * 0.1
    loss_v.backward()

    # PyTorch 对照
    w_t = torch.tensor(0.8, requires_grad=True)
    x_t = torch.tensor(2.0, requires_grad=True)
    b_t = torch.tensor(-0.5, requires_grad=True)
    y_t = torch.tensor(3.0)
    loss_t = (w_t * x_t + b_t - y_t) ** 2 + 0.1 * (w_t ** 2)
    loss_t.backward()

    print(f"Forward loss: Value={loss_v.data:.6f} | Torch={loss_t.item():.6f}")
    for name, gv, gt in [
        ("dL/dw", w_v.grad, w_t.grad.item()),
        ("dL/dx", x_v.grad, x_t.grad.item()),
        ("dL/db", b_v.grad, b_t.grad.item()),
    ]:
        print(f"  {name}: Value={gv:+.6f} | Torch={gt:+.6f} | diff={abs(gv - gt):.2e}")


def demo_autograd_pitfalls():
    print("\n=== 2. PyTorch Autograd 两大高频坑: 梯度累加 & 中间图释放 ===")
    w = torch.tensor([2.0], requires_grad=True)

    # 坑 A: 忘记 zero_grad() —— 梯度默认累加 (+=)
    for step in range(1, 3):
        loss = (w * 3.0 - 1.0) ** 2
        loss.backward()
        print(f"  [未清零] 第 {step} 次 backward 后 w.grad = {w.grad.item():.2f} (理论单步=30.00)")
    w.grad.zero_()
    loss = (w * 3.0 - 1.0) ** 2
    loss.backward()
    print(f"  [已清零] zero_grad() 后重新 backward: w.grad = {w.grad.item():.2f}")

    # 坑 B: 中间激活默认在第一次 backward 后立刻释放（省显存）
    x = torch.tensor([3.0], requires_grad=True)
    z = (x * x) * 2.0
    z.backward()  # 第一次成功，同时释放计算图中间缓冲
    try:
        z.backward()  # 第二次触发 RuntimeError
    except RuntimeError as e:
        first_line = str(e).splitlines()[0]
        print(f"  [重复 backward 报错] RuntimeError: {first_line[:74]}...")


def demo_handwritten_adamw():
    print("\n=== 3. 手写 AdamW vs torch.optim.AdamW 精确数值对齐 ===")
    torch.manual_seed(0)
    lr, beta1, beta2, eps, wd = 1e-2, 0.9, 0.999, 1e-8, 0.1

    w_init = torch.randn(4, 4)
    w_ref = w_init.clone().requires_grad_(True)
    w_our = w_init.clone().requires_grad_(True)

    opt_ref = torch.optim.AdamW([w_ref], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
    m = torch.zeros_like(w_our)
    v = torch.zeros_like(w_our)

    max_diff_all = 0.0
    for t in range(1, 11):
        # 构造相同随机梯度（模拟 10 个 minibatch step）
        grad = torch.randn_like(w_init)

        # PyTorch 官方 AdamW
        opt_ref.zero_grad()
        w_ref.grad = grad.clone()
        opt_ref.step()

        # 手写 AdamW（Decoupled Weight Decay）
        with torch.no_grad():
            # Step 1: 解耦权重衰减（不经过自适应分母缩放）
            w_our.mul_(1.0 - lr * wd)
            # Step 2: 更新一阶动量 m_t 与二阶能量 v_t
            m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            # Step 3: 偏差修正（消除初始 m_0=v_0=0 的冷启动偏置）
            m_hat = m / (1.0 - beta1 ** t)
            v_hat = v / (1.0 - beta2 ** t)
            # Step 4: 按坐标自适应步长更新
            w_our.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)

        diff = (w_our - w_ref).abs().max().item()
        max_diff_all = max(max_diff_all, diff)

    print(f"连续 10 步随机梯度更新后:")
    print(f"  w_ref[:2, 0] = {[round(x, 6) for x in w_ref[:2, 0].tolist()]}")
    print(f"  w_our[:2, 0] = {[round(x, 6) for x in w_our[:2, 0].tolist()]}")
    print(f"  最大逐元素误差 max |w_our - w_ref| = {max_diff_all:.3e} (< 1e-6: {max_diff_all < 1e-6})")


def cosine_warmup_lr(step, warmup_steps, total_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def demo_schedule_and_memory():
    print("\n=== 4. Cosine Warmup 学习率调度与 8B 模型训练显存账本 ===")
    warmup, total, max_lr, min_lr = 200, 2000, 3e-4, 3e-5
    sample_steps = [0, 99, 199, 600, 1100, 1600, 1999]
    pts = [f"step {s:4d}: {cosine_warmup_lr(s, warmup, total, max_lr, min_lr):.2e}" for s in sample_steps]
    print("Cosine Warmup LR 关键采样点:")
    print("  " + " | ".join(pts[:4]))
    print("  " + " | ".join(pts[4:]))

    # 8B 模型静态训练显存账本（不含激活值 Activations）
    params = 8_000_000_000  # 8B
    gb = 1024 ** 3
    print("\n8B (8×10^9 参数) LLM 静态训练显存账本（1 GiB = 1024^3 B）:")
    rows = [
        ("纯 FP32 + SGD (无动量)",   4, 4, 0, 0),
        ("纯 FP32 + AdamW",          4, 4, 4, 4),
        ("混合精度 BF16 + FP32 AdamW", 2, 2, 4 + 4, 4),  # 2B BF16权重 + 2B BF16梯度 + (4B FP32主权重+4B m) + 4B v
    ]
    print(f"  {'训练配置':28s} | {'Bytes/Param':>11s} | {'静态显存 (GiB)':>14s} | 构成拆解")
    print("  " + "-" * 86)
    details = [
        "4B 权重 + 4B 梯度",
        "4B 权重 + 4B 梯度 + 4B m + 4B v",
        "2B BF16权重 + 2B BF16梯度 + 4B FP32主权重 + 4B m + 4B v",
    ]
    for (name, w_b, g_b, s1_b, s2_b), desc in zip(rows, details):
        bpp = w_b + g_b + s1_b + s2_b
        mem_gib = params * bpp / gb
        print(f"  {name:28s} | {bpp:8d} B  | {mem_gib:11.2f} GiB | {desc}")


if __name__ == "__main__":
    demo_micro_autograd()
    demo_autograd_pitfalls()
    demo_handwritten_adamw()
    demo_schedule_and_memory()
