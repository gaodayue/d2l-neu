"""
Chapter 1: Tensor 内存布局、浮点位表示与向量化吞吐
运行方式: uv run --no-project --python 3.12 --with torch python llm-book/code/ch01_tensors_memory.py
"""

import time
import torch


def demo_stride_and_views():
    print("=== 1. Tensor 内存描述符: shape / stride / storage_offset / data_ptr ===")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    print(f"x (3x4 连续行主序): shape={tuple(x.shape)}, stride={x.stride()}, "
          f"offset={x.storage_offset()}, contiguous={x.is_contiguous()}, ptr={hex(x.data_ptr())}")

    # Zero-copy transpose: 只改元数据，不动底层 1D RAM
    xt = x.t()
    print(f"x.t() (零拷贝转置): shape={tuple(xt.shape)}, stride={xt.stride()}, "
          f"offset={xt.storage_offset()}, contiguous={xt.is_contiguous()}, ptr={hex(xt.data_ptr())}")
    print(f"  -> 与原 Tensor 共享底层缓冲? {xt.data_ptr() == x.data_ptr()}")

    # Zero-copy strided slice: 起点后移 1 个 float32 (4 bytes)，行步长翻倍
    xs = x[::2, 1:]
    byte_delta = xs.data_ptr() - x.data_ptr()
    print(f"x[::2, 1:] (切片): shape={tuple(xs.shape)}, stride={xs.stride()}, "
          f"offset={xs.storage_offset()}, contiguous={xs.is_contiguous()}, ptr_delta=+{byte_delta}B")

    # 共享内存验证: 改视图即改原数组
    xt[1, 2] = 999.0
    print(f"  -> 修改 xt[1, 2] = 999 后，x[2, 1] = {x[2, 1].item():.1f} (同一物理地址!)")

    # contiguous() 触发真正的深拷贝重排，恢复行主序以适配 SIMD / GEMM
    xc = xt.contiguous()
    print(f"xt.contiguous():    shape={tuple(xc.shape)}, stride={xc.stride()}, "
          f"contiguous={xc.is_contiguous()}, 同一物理缓冲? {xc.data_ptr() == x.data_ptr()}")


def demo_broadcasting():
    print("\n=== 2. Broadcasting: 零分配的 stride=0 技巧 ===")
    row = torch.tensor([[10.0, 20.0, 30.0, 40.0]])  # shape (1, 4)
    expanded = row.expand(4, 4)                      # 逻辑扩展为 (4, 4)
    print(f"row:      shape={tuple(row.shape)}, stride={row.stride()}, "
          f"storage_bytes={row.untyped_storage().nbytes()}")
    print(f"expanded: shape={tuple(expanded.shape)}, stride={expanded.stride()}, "
          f"storage_bytes={expanded.untyped_storage().nbytes()}, "
          f"同一 ptr? {expanded.data_ptr() == row.data_ptr()}")

    bias_demo = torch.arange(16, dtype=torch.float32).reshape(4, 4) + row
    print(f"(4x4) + (1x4) -> shape={tuple(bias_demo.shape)}, row0={bias_demo[0].tolist()}, row3={bias_demo[3].tolist()}")


def demo_floating_point():
    print("\n=== 3. FP32 vs FP16 vs BF16: 动态范围与精度权衡 ===")
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        fi = torch.finfo(dt)
        print(f"{str(dt):15s} | bits={fi.bits:2d} | max={fi.max:11.4e} | "
              f"tiny(normal)={fi.tiny:10.3e} | eps(1+x>1)={fi.eps:10.3e}")

    print("\n[陷阱 A] 溢出测试: 300.0 ** 2 (期望 90000.0)")
    val = torch.tensor(300.0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        sq = (val.to(dt) ** 2).item()
        print(f"  {str(dt):15s} -> {sq}")

    print("\n[陷阱 B] 大数吃小数测试: 1.0 + 0.001 (模拟微小梯度更新)")
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        w = torch.tensor(1.0, dtype=dt)
        dw = torch.tensor(0.001, dtype=dt)
        updated = (w + dw).item()
        print(f"  {str(dt):15s} -> {updated:.6f} (delta={updated - 1.0:.6f})")

    print("\n[陷阱 C] 极小梯度下溢测试: 1e-8")
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        g = torch.tensor(1e-8, dtype=dt).item()
        print(f"  {str(dt):15s} -> {g:.3e}")


def demo_vectorization_benchmark():
    print("\n=== 4. 向量化威力: Python 标量循环 vs BLAS/SIMD 矩阵乘 (torch.matmul) ===")
    torch.manual_seed(42)
    n = 128
    a_t = torch.randn(n, n)
    b_t = torch.randn(n, n)
    a_py = a_t.tolist()
    b_py = b_t.tolist()

    # 1. 纯 Python 三重循环
    t0 = time.perf_counter()
    c_py = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai = a_py[i]
        ci = c_py[i]
        for k in range(n):
            aik = ai[k]
            bk = b_py[k]
            for j in range(n):
                ci[j] += aik * bk[j]
    t_py = (time.perf_counter() - t0) * 1000.0

    # 2. 原生 PyTorch GEMM (底层调用 BLAS/AMX/AVX SIMD + 多核分块)
    _ = a_t @ b_t  # warmup
    iters = 50
    t0 = time.perf_counter()
    for _ in range(iters):
        c_t = a_t @ b_t
    t_vec = (time.perf_counter() - t0) * 1000.0 / iters

    max_err = (c_t - torch.tensor(c_py)).abs().max().item()
    print(f"N={n}x{n} GEMM (2*N^3 = {2 * n**3:,} FLOPs):")
    print(f"  Python 三重循环: {t_py:8.2f} ms")
    print(f"  torch.matmul:    {t_vec:8.4f} ms  (加速比 {t_py / t_vec:,.0f}x, max_err={max_err:.2e})")

    # 3. 大矩阵展示真实 CPU GFLOP/s 吞吐
    big = 1024
    A = torch.randn(big, big)
    B = torch.randn(big, big)
    _ = A @ B
    t0 = time.perf_counter()
    runs = 10
    for _ in range(runs):
        _ = A @ B
    dt_s = (time.perf_counter() - t0) / runs
    gflops = (2.0 * big**3) / dt_s / 1e9
    print(f"N={big}x{big} GEMM: {dt_s * 1000:.2f} ms/iter  (~{gflops:.1f} GFLOP/s on CPU)")


if __name__ == "__main__":
    demo_stride_and_views()
    demo_broadcasting()
    demo_floating_point()
    demo_vectorization_benchmark()
