# 随书原生 PyTorch 代码说明

本目录包含《面向系统工程师的 LLM 原理与实践》全 12 章的独立可运行代码。
所有脚本仅依赖原生 `torch`（零 `d2l` 黑盒封装），均可在 CPU 或 Apple Silicon (MPS) 上数秒内运行完成。

## 运行方式

```bash
# 方式 1：使用 uv 一键隔离运行（推荐，不污染系统 Python）
uv run --no-project --with torch python llm-book/code/ch01_tensors_memory.py

# 方式 2：已有安装 PyTorch 的 Python 环境
python3 llm-book/code/ch01_tensors_memory.py
```

## 脚本清单

| 章节 | 文件名 | 核心内容 |
| :--- | :--- | :--- |
| Ch 01 | `ch01_tensors_memory.py` | Stride 零拷贝视图、`data_ptr()`、BF16/FP16 数值实验、向量化吞吐对比 |
| Ch 02 | `ch02_autograd_optim.py` | 微型计算图 Autograd 实现、手写 AdamW 与 `torch.optim.AdamW` 对齐、显存账本 |
| Ch 03 | `ch03_mlp_building_blocks.py` | 数值稳定 Softmax/Cross-Entropy、手写 `RMSNorm` 与 `SwiGLU`、残差梯度流验证 |
| Ch 04 | `ch04_bpe_and_decoding.py` | 从零实现 Byte-Level BPE Tokenizer、`nn.Embedding` 查表、Top-k / Top-p 采样 |
| Ch 05 | `ch05_attention_rope.py` | Causal Multi-Head Attention + RoPE 旋转位置编码、与 PyTorch SDPA 等价性验证 |
| Ch 06 | `ch06_mini_gpt.py` | 完整现代 Mini-GPT（Pre-RMSNorm + RoPE + SwiGLU）端到端训练与自回归生成 |
| Ch 07 | `ch07_roofline_flash.py` | 分块 Online Softmax + Tiled FlashAttention 数值验证、GEMM Roofline 吞吐实测 |
| Ch 08 | `ch08_pretraining_tricks.py` | MinHash 近似去重、Document Packing、BF16 混合精度与 Activation Checkpointing |
| Ch 09 | `ch09_parallelism_sim.py` | Megatron Column/Row Tensor Parallel 数值等价实现、ZeRO-3 分片模拟与通信量核算 |
| Ch 10 | `ch10_lora_dpo.py` | 手写 `LoRALinear` 注入与零延迟权重合并、SFT Loss Mask 与 DPO Loss 实现 |
| Ch 11 | `ch11_kv_cache_quant_spec.py` | Mini-GPT KV Cache 加速对比、Per-Channel INT8 量化、零损 Speculative Decoding |
| Ch 12 | `ch12_serving_engine.py` | 迷你推理引擎：PagedAttention BlockAllocator + PageTable + Continuous Batching + Prefix Caching |
