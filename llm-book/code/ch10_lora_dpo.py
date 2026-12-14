"""
第 10 章随书代码：后训练与对齐 — SFT Loss Mask、LoRA 零延迟合并与 DPO 损失
运行方式：uv run --no-project --python 3.12 --with torch python llm-book/code/ch10_lora_dpo.py
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)


# ============================================================================
# Part 1: SFT Chat Template, Completion-Only Loss Mask 与微批归一化陷阱
# ============================================================================
def demo_sft_loss_mask():
    print("=" * 72)
    print("1. SFT Chat Template、Completion-Only Loss Mask 与微批归一化陷阱")
    print("=" * 72)

    # 迷你词表（模拟 ChatML 特殊控制符 + 正文 token）
    vocab = [
        "<|im_start|>", "<|im_end|>", "user", "assistant", "\n",
        "如何", "查看", "Linux", "内存", "?", "使用", "free", "-h", "命令", "。",
    ]
    tok2id = {t: i for i, t in enumerate(vocab)}
    V = len(vocab)

    # 序列化一条单轮对话：
    # <|im_start|> user \n 如何 查看 Linux 内存 ? <|im_end|> \n
    # <|im_start|> assistant \n 使用 free -h 命令 。 <|im_end|>
    prompt_toks = ["<|im_start|>", "user", "\n", "如何", "查看", "Linux", "内存", "?", "<|im_end|>", "\n",
                   "<|im_start|>", "assistant", "\n"]
    resp_toks   = ["使用", "free", "-h", "命令", "。", "<|im_end|>"]

    all_toks = prompt_toks + resp_toks
    input_ids = torch.tensor([[tok2id[t] for t in all_toks]], dtype=torch.long)

    # 构造 labels：prompt 部分全部设为 -100（PyTorch CrossEntropy 的 ignore_index），
    # 仅监督 assistant 回复内容以及结尾的 <|im_end|>（教会模型何时停止生成！）
    labels = input_ids.clone()
    labels[:, :len(prompt_toks)] = -100

    # 自回归移位：位置 t 的 logits 预测位置 t+1 的 token
    T = input_ids.size(1)
    logits = torch.randn(1, T, V)  # 模拟模型前向输出的 logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_full   = input_ids[:, 1:].contiguous()

    loss_masked = F.cross_entropy(shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100)
    loss_full   = F.cross_entropy(shift_logits.view(-1, V), shift_full.view(-1))

    supervised_cnt = (shift_labels != -100).sum().item()
    print(f"序列总长度 T = {T}, 预测位置数 = {T - 1}, 参与梯度计算的助手 Token 数 = {supervised_cnt}")
    print(f"  Completion-Only SFT Loss (仅助手回复 + <|im_end|>): {loss_masked.item():.4f}")
    print(f"  Full-Sequence Loss (包含用户 Prompt):               {loss_full.item():.4f}")
    print("\n逐位置移位监督视图 (预测目标 -> label -> 是否计入 Loss):")
    for idx in range(T - 1):
        src = all_toks[idx].replace("\n", "\\n")
        tgt = all_toks[idx + 1].replace("\n", "\\n")
        lbl = shift_labels[0, idx].item()
        flag = "✓ 监督" if lbl != -100 else "✗ Mask (-100)"
        if idx in (0, 7, 11, 12, 13, 17):
            print(f"  pos {idx:2d}: 读入 {src:<12s} -> 预测 {tgt:<12s} | label={lbl:4d} | {flag}")

    # 验证梯度累积时的 "Mean-of-Means" 权重偏移 Bug
    # 假设有效 Batch 由 2 个 Micro-Batch 组成，分别含 10 个和 90 个有效监督 token
    n1, n2 = 10, 90
    mb1_losses = torch.full((n1,), 2.0)  # 短回复每个 token 损失 2.0
    mb2_losses = torch.full((n2,), 1.0)  # 长回复每个 token 损失 1.0

    # 错误写法：对每个 micro-batch 先求均值，再对 micro-batch 取平均
    loss_mean_of_means = 0.5 * (mb1_losses.mean() + mb2_losses.mean())
    # 正确写法：按全局有效监督 token 总数 N = n1 + n2 统一归一化
    loss_exact_token   = (mb1_losses.sum() + mb2_losses.sum()) / (n1 + n2)

    print(f"\n[工程陷阱] Micro-Batch 归一化偏差验证 (n1={n1}, n2={n2}, N={n1 + n2}):")
    print(f"  错误 Mean-of-Means 损失 = {loss_mean_of_means.item():.4f} "
          f"(短回复单 Token 权重被放大 {(n1 + n2) / (2 * n1):.2f}x!)")
    print(f"  正确 Token-Weighted 损失 = {loss_exact_token.item():.4f} "
          f"(所有有效 Token 权重严格相等 = 1/{n1 + n2})")


# ============================================================================
# Part 2: 从零手写 LoRALinear、微调与零延迟权重合并
# ============================================================================
class LoRALinear(nn.Module):
    """
    低秩适配线性层：y = x W_0^T + b + (alpha / r) * (x A^T) B^T
    - 冻结基础权重 W_0 (requires_grad=False)
    - A ~ Kaiming Uniform, B = 0 保证初始化瞬间输出与原模型完全一致
    - 推理部署前调用 merge_weights() 将低秩增量折叠回 W_0，零额外延迟
    """

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.merged = False

        in_f, out_f = base_linear.in_features, base_linear.out_features
        self.lora_A = nn.Parameter(torch.empty(r, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.merged:
            return base_out
        # 先投影到低维 r 再升维，避免显式物化 d_out x d_in 的稠密增量矩阵
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + self.scaling * lora_out

    @torch.no_grad()
    def merge_weights(self) -> None:
        if not self.merged:
            delta_w = self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight.add_(delta_w)
            self.merged = True

    @torch.no_grad()
    def unmerge_weights(self) -> None:
        if self.merged:
            delta_w = self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight.sub_(delta_w)
            self.merged = False


class MiniTransformerMLPStack(nn.Module):
    """模拟 4 层 Pre-RMSNorm Transformer 的线性投影堆栈 (d=512)"""

    def __init__(self, d: int = 512, num_layers: int = 4):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.RMSNorm(d),
                nn.Linear(d, d, bias=False),
                nn.SiLU(),
                nn.Linear(d, d, bias=False),
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            x = x + 0.1 * block(x)
        return x


def inject_lora(module: nn.Module, r: int = 4, alpha: float = 8.0) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r=r, alpha=alpha))
        else:
            inject_lora(child, r=r, alpha=alpha)


def demo_lora():
    print("\n" + "=" * 72)
    print("2. LoRALinear 参数压缩、微调与 merge_weights() 零误差验证")
    print("=" * 72)

    d, r, alpha = 512, 4, 8.0
    model = MiniTransformerMLPStack(d=d, num_layers=4)

    x_eval = torch.randn(16, 32, d) * 0.5
    with torch.no_grad():
        y_base = model(x_eval)

    # 注入 LoRA (r=4 -> 每层 2*r*d / d^2 = 8/512 = 1.56%)
    inject_lora(model, r=r, alpha=alpha)

    # 仅统计线性投影参数，与 LoRA 注入目标严格对齐
    base_params = sum(m.base.weight.numel() for m in model.modules() if isinstance(m, LoRALinear))
    lora_params = sum(m.lora_A.numel() + m.lora_B.numel() for m in model.modules() if isinstance(m, LoRALinear))
    # 冻结非 LoRA 参数（如 RMSNorm）
    for name, p in model.named_parameters():
        if "lora_" not in name:
            p.requires_grad = False

    with torch.no_grad():
        y_init = model(x_eval)
    init_diff = (y_init - y_base).abs().max().item()

    # 显存账本对比 (假设 BF16 基础权重 2B/param, FP32 AdamW 状态 12B/trainable param)
    full_ft_opt_mb = (base_params * 16) / (1024 ** 2)       # 2B BF16 + 2B grad + 12B FP32 AdamW
    lora_ft_opt_mb = (base_params * 2 + lora_params * 16) / (1024 ** 2)

    print(f"网络配置: 4 层 MLP 堆栈 (d={d}), LoRA rank r={r}, alpha={alpha}")
    print(f"  基础冻结参数:  {base_params:>10,d}")
    print(f"  LoRA 可训练参数: {lora_params:>10,d} ({100.0 * lora_params / base_params:.2f}% of base)")
    print(f"  初始化 (B=0) 与原模型最大输出偏差: {init_diff:.2e}")
    print(f"  权重+梯度+AdamW 状态估算: Full FT = {full_ft_opt_mb:.2f} MiB vs LoRA = {lora_ft_opt_mb:.2f} MiB "
          f"(节省 {100.0 * (1 - lora_ft_opt_mb / full_ft_opt_mb):.1f}%)")

    # 构造合成微调目标（在基础模型输出上叠加低秩任务偏移），运行 25 步 AdamW
    low_rank_u = torch.randn(d, 4) / math.sqrt(d)
    low_rank_v = torch.randn(4, d) / math.sqrt(4)
    x_train = torch.randn(32, 16, d) * 0.5
    with torch.no_grad():
        y_target = model(x_train) + 0.5 * (x_train @ low_rank_u @ low_rank_v)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    losses = []
    for step in range(25):
        optimizer.zero_grad()
        pred = model(x_train)
        loss = F.mse_loss(pred, y_target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    print(f"  LoRA 微调 25 步 MSE Loss: step 1 = {losses[0]:.4f} -> step 25 = {losses[-1]:.4f}")

    # 验证 merge_weights() 数值等价性与推理延迟对比
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        for _ in range(40):
            y_unmerged = model(x_eval)
        t_unmerged_ms = (time.perf_counter() - t0) * 1000 / 40

        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.merge_weights()

        t0 = time.perf_counter()
        for _ in range(40):
            y_merged = model(x_eval)
        t_merged_ms = (time.perf_counter() - t0) * 1000 / 40

    merge_diff = (y_unmerged - y_merged).abs().max().item()
    assert merge_diff < 1e-6, f"Merge diff too large: {merge_diff}"
    print(f"  merge_weights() 整网数值误差: max |y_unmerged - y_merged| = {merge_diff:.2e} (< 1e-6)")
    print(f"  前向单次耗时 (CPU): Unmerged = {t_unmerged_ms:.2f} ms -> Merged = {t_merged_ms:.2f} ms "
          f"(推理零 LoRA 旁路开销)")


# ============================================================================
# Part 3: Direct Preference Optimization (DPO) 损失与隐式奖励边际
# ============================================================================
def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
):
    """
    精确 DPO 损失：
      L_DPO = -E[ log sigmoid( beta * (log(pi/pi_ref)(y_w) - log(pi/pi_ref)(y_l)) ) ]
    注意：序列级 logp 是所有回复 token 对数概率的“和”(sum)，而非均值。
    """
    delta_chosen = policy_chosen_logps - ref_chosen_logps
    delta_rejected = policy_rejected_logps - ref_rejected_logps
    logits = beta * (delta_chosen - delta_rejected)

    losses = -F.logsigmoid(logits)
    # 梯度权重 w = sigmoid(-logits)：当模型当前把 y_l 排在 y_w 前面时权重逼近 1，重点修正！
    grad_weights = torch.sigmoid(-logits).detach()
    chosen_rewards = (beta * delta_chosen).detach()
    rejected_rewards = (beta * delta_rejected).detach()
    margins = (chosen_rewards - rejected_rewards).detach()
    return losses.mean(), grad_weights, margins


def demo_dpo():
    print("\n" + "=" * 72)
    print("3. DPO 损失函数、梯度聚焦权重与偏好边际演化")
    print("=" * 72)

    beta = 0.1
    # 对比三种典型样本状态：初始重合、排序错误（需重点纠正）、排序正确（梯度自动衰减）
    ref_w = torch.tensor([-20.0, -20.0, -20.0])
    ref_l = torch.tensor([-22.0, -22.0, -22.0])
    # 分别构造 delta_w - delta_l = 0.0, -10.0, +15.0
    pol_w = torch.tensor([-20.0, -25.0, -12.0])
    pol_l = torch.tensor([-22.0, -17.0, -29.0])

    print(f"固定 beta = {beta}，检查 3 类样本的 DPO 损失与梯度权重 sigma(-beta*(Delta_w - Delta_l)):")
    names = ["(1) 初始重合 pi == pi_ref", "(2) 错排样本 (偏好 y_l) ", "(3) 对齐样本 (偏好 y_w) "]
    for i, name in enumerate(names):
        loss_i, gw_i, m_i = dpo_loss(pol_w[i:i+1], pol_l[i:i+1], ref_w[i:i+1], ref_l[i:i+1], beta=beta)
        print(f"  {name} | 隐式奖励边际={m_i.item():+6.2f} | Loss={loss_i.item():.4f} | 梯度权重={gw_i.item():.4f}")

    # 在玩具对数概率参数上执行 30 步 DPO 梯度更新，观察边际拉大与准确度提升
    num_pairs = 8
    ref_chosen = -15.0 - 5.0 * torch.rand(num_pairs)
    ref_rejected = -15.0 - 5.0 * torch.rand(num_pairs)
    # 初始化策略参数等于参考模型
    delta_w_param = nn.Parameter(torch.zeros(num_pairs))
    delta_l_param = nn.Parameter(torch.zeros(num_pairs))
    opt = torch.optim.Adam([delta_w_param, delta_l_param], lr=0.25)

    for step in range(1, 31):
        opt.zero_grad()
        loss, gw, margin = dpo_loss(
            ref_chosen + delta_w_param,
            ref_rejected + delta_l_param,
            ref_chosen,
            ref_rejected,
            beta=0.2,
        )
        loss.backward()
        opt.step()
        if step in (1, 10, 30):
            acc = (margin > 0).float().mean().item() * 100
            print(f"  DPO Step {step:2d}: Loss={loss.item():.4f} | Avg Margin={margin.mean().item():+.3f} "
                  f"| Avg GradWeight={gw.mean().item():.3f} | Reward Acc={acc:.0f}%")


if __name__ == "__main__":
    demo_sft_loss_mask()
    demo_lora()
    demo_dpo()
