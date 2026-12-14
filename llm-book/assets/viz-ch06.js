/* ==========================================================================
   Chapter 6 Interactive Visualization
   - Viz 6A (#viz-transformer): Transformer Block Dataflow, Tensor Shape &
     FLOPs / Parameter / KV-Cache Real-Time Inspector
   ========================================================================== */
(function () {
  const PRESETS = {
    minigpt: {
      name: "Mini-GPT 1M",
      V: 4096,
      L: 6,
      D: 128,
      H: 4,
      Hkv: 4,
      dff: 352,
      T: 256,
      B: 1,
      tied: true,
      moe: false,
      E: 1,
      k: 1,
      shared: 0,
      note: "教学级小型模型，Weight Tying 省去一半词表矩阵；适合 CPU 几秒端到端训练。",
    },
    llama8b: {
      name: "Llama-3 8B",
      V: 128256,
      L: 32,
      D: 4096,
      H: 32,
      Hkv: 8,
      dff: 14336,
      T: 4096,
      B: 1,
      tied: false,
      moe: false,
      E: 1,
      k: 1,
      shared: 0,
      note: "典型现代 Dense 8B 架构：GQA 32:8 将 KV Cache 压缩 4×，大词表 128K 占约 13% 参数。",
    },
    llama70b: {
      name: "Llama-3 70B",
      V: 128256,
      L: 80,
      D: 8192,
      H: 64,
      Hkv: 8,
      dff: 28672,
      T: 4096,
      B: 1,
      tied: false,
      moe: false,
      E: 1,
      k: 1,
      shared: 0,
      note: "80 层深网：GQA 64:8 将 KV Cache 压缩 8×；SwiGLU FFN 占据整网约 80% 参数量。",
    },
    deepseek: {
      name: "DeepSeek-style MoE",
      V: 129280,
      L: 61,
      D: 7168,
      H: 128,
      Hkv: 16,
      dff: 2048,
      T: 4096,
      B: 1,
      tied: false,
      moe: true,
      E: 256,
      k: 8,
      shared: 1,
      note: "稀疏 MoE 架构（256 细粒度专家 + 1 共享专家，每 Token 仅激活 8+1 个）：存储参数巨大，单 Token 算力极低！",
    },
  };

  // Discrete slider stops for Hidden D and Seq Len T
  const D_STOPS = [96, 128, 256, 512, 1024, 2048, 4096, 7168, 8192];
  const T_STOPS = [64, 256, 512, 1024, 2048, 4096, 8192, 16384];

  function fmtBytes(b) {
    if (b >= 1e9) return (b / 1e9).toFixed(2) + " GB";
    if (b >= 1e6) return (b / 1e6).toFixed(2) + " MB";
    if (b >= 1e3) return (b / 1e3).toFixed(1) + " KB";
    return `${Math.round(b)} B`;
  }

  function initTransformerViz() {
    const root = document.getElementById("viz-transformer");
    if (!root || !window.Viz) return;

    const svgHost = root.querySelector("#tf-svg-host");
    const detailHost = root.querySelector("#tf-detail-host");
    const barsHost = root.querySelector("#tf-bars-host");
    const presetBtns = root.querySelectorAll("[data-tf-preset]");
    const slL = root.querySelector("#tf-L");
    const slD = root.querySelector("#tf-D");
    const slT = root.querySelector("#tf-T");
    const slB = root.querySelector("#tf-B");
    const valL = root.querySelector("#tf-L-val");
    const valD = root.querySelector("#tf-D-val");
    const valT = root.querySelector("#tf-T-val");
    const valB = root.querySelector("#tf-B-val");

    const mTotal = root.querySelector("#tf-m-total");
    const mActive = root.querySelector("#tf-m-active");
    const mFlops = root.querySelector("#tf-m-flops");
    const mKv = root.querySelector("#tf-m-kv");

    let cfg = { ...PRESETS.llama8b };
    let selectedBlock = "ffn";

    function syncSlidersFromCfg() {
      slL.value = String(cfg.L);
      const di = D_STOPS.reduce((best, d, i) => (Math.abs(d - cfg.D) < Math.abs(D_STOPS[best] - cfg.D) ? i : best), 0);
      slD.value = String(di);
      const ti = T_STOPS.reduce((best, t, i) => (Math.abs(t - cfg.T) < Math.abs(T_STOPS[best] - cfg.T) ? i : best), 0);
      slT.value = String(ti);
      slB.value = String(cfg.B);
    }

    function computeStats() {
      const { V, L, D, H, Hkv, dff, T, B, tied, moe, E, k, shared } = cfg;
      const dh = Math.max(16, Math.round(D / H));
      const Dkv = Hkv * dh;

      // Per-block parameters
      const pNorm1 = D;
      const pQkv = D * (D + 2 * Dkv);
      const pWo = D * D;
      const pAttnLayer = pQkv + pWo;
      const pNorm2 = D;

      const pOneFfn = 3 * D * dff;
      const pFfnStoredLayer = moe ? (E + shared) * pOneFfn + D * E : pOneFfn;
      const pFfnActiveLayer = moe ? (k + shared) * pOneFfn + D * E : pOneFfn;

      const pEmb = V * D;
      const pFinalNorm = D;
      const pLmHead = tied ? 0 : V * D; // stored extra params

      const totalEmb = pEmb + pLmHead;
      const totalAttn = L * pAttnLayer;
      const totalFfnStored = L * pFfnStoredLayer;
      const totalFfnActive = L * pFfnActiveLayer;
      const totalNorm = L * (pNorm1 + pNorm2) + pFinalNorm;

      const totalParams = totalEmb + totalAttn + totalFfnStored + totalNorm;
      const activeParams = totalEmb + totalAttn + totalFfnActive + totalNorm;

      // Forward FLOPs (2 * MACs) for input (B, T)
      const fEmb = 0; // O(1) gather lookup
      const fNormLayer = 4 * B * T * D;
      const fQkvLayer = 2 * B * T * pQkv;
      const fAttnCoreLayer = 4 * B * T * T * D; // QK^T + P@V (dense matmul count)
      const fWoLayer = 2 * B * T * pWo;
      const fFfnLayer = 2 * B * T * pFfnActiveLayer;
      const fLmHead = 2 * B * T * V * D; // always computed regardless of weight tying!

      const totalFlopsQkvO = L * (fQkvLayer + fWoLayer);
      const totalFlopsAttnCore = L * fAttnCoreLayer;
      const totalFlopsFfn = L * fFfnLayer;
      const totalFlopsNorm = (2 * L + 1) * fNormLayer;
      const totalFlops = totalFlopsQkvO + totalFlopsAttnCore + totalFlopsFfn + totalFlopsNorm + fLmHead;

      // KV cache bytes per token in BF16 (2 bytes * 2 tensors (K,V) * L * Dkv)
      const kvBytesPerTok = 2 * 2 * L * Dkv;

      const blocks = {
        emb: {
          title: "Token Embedding (查表层)",
          inShape: `(B=${B}, T=${T}) [int64]`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: pEmb,
          paramFormula: `V × D = ${V.toLocaleString()} × ${D}`,
          flops: fEmb,
          flopFormula: `0 FLOPs (纯 O(1) 显存 Gather 索引，无矩阵乘法)`,
          sysNote: tied
            ? "开启 Weight Tying：输出 LM Head 复用同一块权重内存，节省 V×D 参数。"
            : "大词表模型（如 Llama-3 128K）通常解绑输入/输出矩阵，提高表达自由度。",
          colorKey: "indigo",
        },
        norm1: {
          title: "Pre-RMSNorm 1",
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: L * pNorm1,
          paramFormula: `L × D = ${L} × ${D}（每层仅 1D 缩放向量 γ，无 bias）`,
          flops: L * fNormLayer,
          flopFormula: `L × 4·B·T·D（逐元素平方均值 + rsqrt，算力可忽略）`,
          sysNote: "置于子层输入分支而非残差主干上，保证梯度经由恒等路径直达底层；Memory-Bound 算子常与残差加法融合。",
          colorKey: "teal",
        },
        qkv: {
          title: `QKV Projection + RoPE (${Hkv < H ? `GQA ${H}:${Hkv}` : `MHA ${H} 头`})`,
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `Q:(${B},${H},${T},${dh}), K/V:(${B},${Hkv},${T},${dh})`,
          params: L * pQkv,
          paramFormula: `L × D × (D + 2·D_kv) = ${L} × ${D} × ${D + 2 * Dkv}`,
          flops: L * fQkvLayer,
          flopFormula: `L × 2·B·T·D·(D + 2·D_kv)（单次融合 GEMM + 原地 RoPE 旋转）`,
          sysNote: `将 W_q, W_k, W_v 拼为单个大 GEMM 提升 Tensor Core 利用率；仅对 Q/K 施加 RoPE，保持 V 绝对位移不变。`,
          colorKey: "blue",
        },
        attn: {
          title: "Causal Scaled Dot-Product Attention",
          inShape: `Q:(${B},${H},${T},${dh}), K/V:(${B},${Hkv},${T},${dh})`,
          outShape: `(${B}, ${H}, ${T}, ${dh}) → merge (${B}, ${T}, ${D})`,
          params: 0,
          paramFormula: `0 参数（纯动态内容寻址 Soft-HashMap 算子）`,
          flops: totalFlopsAttnCore,
          flopFormula: `L × 4·B·T²·D（随序列长度 T 呈平方 O(T²) 暴涨！）`,
          sysNote: `当 T > 2D 时，二次项 4BT²D 超过线性投影成本；生产环境用 FlashAttention 分块融合避免把 T×T 矩阵落盘到 HBM（第 7 章）。`,
          colorKey: "coral",
        },
        wo: {
          title: "Output Projection (W_o)",
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: L * pWo,
          paramFormula: `L × D² = ${L} × ${D}²`,
          flops: L * fWoLayer,
          flopFormula: `L × 2·B·T·D²`,
          sysNote: "将多头拼接后的子空间重新线性混合回残差总线；初始化按 1/√(2L) 缩放防止深层方差爆炸。",
          colorKey: "blue",
        },
        res1: {
          title: "Residual Add 1 (残差总线汇合)",
          inShape: `X + Attn(Norm(X)): (${B}, ${T}, ${D})`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: 0,
          paramFormula: `0 参数`,
          flops: L * B * T * D,
          flopFormula: `L × B·T·D（逐元素向量加法）`,
          sysNote: "整座 Transformer 是一条共享的 D 维「残差总线」：Attention 负责跨位置读写（Token Mixing），随后把增量写回总线。",
          colorKey: "amber",
        },
        norm2: {
          title: "Pre-RMSNorm 2",
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: L * pNorm2,
          paramFormula: `L × D = ${L} × ${D}`,
          flops: L * fNormLayer,
          flopFormula: `L × 4·B·T·D`,
          sysNote: "进入 FFN 前重新稳定向量模长，使 SwiGLU 门控区间保持数值健康。",
          colorKey: "teal",
        },
        ffn: {
          title: moe ? `Sparse MoE SwiGLU (${E} 专家, Top-${k} + ${shared} 共享)` : `SwiGLU FFN (d_ff=${dff})`,
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `(B=${B}, T=${T}, D=${D})`,
          params: totalFfnStored,
          paramFormula: moe
            ? `存储: L×((${E}+${shared})×3·D·d_ff + D·${E}) | 激活: 每 Token 仅 ${k + shared} 个专家`
            : `L × 3·D·d_ff = ${L} × 3 × ${D} × ${dff}（约占整网 2/3 参数！）`,
          flops: totalFlopsFfn,
          flopFormula: moe
            ? `L × 2·B·T × Active_FFN_Params（仅对激活的 ${k + shared} 个专家做 GEMM）`
            : `L × 6·B·T·D·d_ff ≈ 16·L·B·T·D²（3 个大 GEMM：W_gate, W_up, W_down）`,
          sysNote: moe
            ? `条件计算解耦「容量」与「算力」：显存按总参数 ${window.Viz.fmtNum(totalFfnStored)} 占用，单 Token 算力仅按激活参数 ${window.Viz.fmtNum(totalFfnActive)} 计费！`
            : "逐 Token 独立的通道混合（Channel Mixing），天然是高算术强度的稠密 GEMM，是现代 LLM 记忆事实知识的主仓库。",
          colorKey: "indigo",
        },
        lmhead: {
          title: `Final RMSNorm + LM Head (${tied ? "Weight Tied" : "Untied"})`,
          inShape: `(B=${B}, T=${T}, D=${D})`,
          outShape: `Logits: (B=${B}, T=${T}, V=${V})`,
          params: pLmHead + pFinalNorm,
          paramFormula: tied
            ? `额外参数 = D（共享 tok_emb.weight^T）`
            : `V × D + D = ${V.toLocaleString()} × ${D} + ${D}`,
          flops: fLmHead + fNormLayer,
          flopFormula: `2·B·T·V·D（不论是否 Weight Tying，前向都必须计算到全词表 V 的投影）`,
          sysNote: "推理 Decode 阶段仅需对最后一个位置 T-1 计算 LM Head；训练阶段需对全部 T 个位置并行计算 Cross-Entropy。",
          colorKey: "coral",
        },
      };

      return {
        dh,
        Dkv,
        totalEmb,
        totalAttn,
        totalFfnStored,
        totalFfnActive,
        totalNorm,
        totalParams,
        activeParams,
        totalFlopsQkvO,
        totalFlopsAttnCore,
        totalFlopsFfn,
        totalFlopsNorm,
        fLmHead,
        totalFlops,
        kvBytesPerTok,
        blocks,
      };
    }

    function render() {
      const p = window.Viz.palette();
      const s = computeStats();
      const { B, T, D, L, H, Hkv, dff, moe, E, k, shared } = cfg;

      valL.textContent = String(L);
      valD.textContent = String(D);
      valT.textContent = String(T);
      valB.textContent = String(B);

      // Build clickable horizontal/two-row SVG block dataflow diagram
      const W = 760, HH = 250;
      const colorMap = {
        blue: p.blue,
        coral: p.coral,
        teal: p.teal,
        indigo: p.indigo,
        amber: p.amber,
      };
      const softMap = {
        blue: p.blueSoft,
        coral: p.coralSoft,
        teal: p.tealSoft,
        indigo: p.indigoSoft,
        amber: p.amberSoft,
      };

      const nodes = [
        // Row 1: Emb -> Norm1 -> QKV+RoPE -> Causal Attn -> W_o
        { id: "emb", x: 14, y: 42, w: 112, h: 52, title: "Token Emb", sub: `(${B},${T},${D})`, ck: "indigo" },
        { id: "norm1", x: 152, y: 42, w: 102, h: 52, title: "RMSNorm 1", sub: "Pre-Norm", ck: "teal" },
        { id: "qkv", x: 278, y: 42, w: 138, h: 52, title: "QKV + RoPE", sub: `${H}Q:${Hkv}KV d_h=${s.dh}`, ck: "blue" },
        { id: "attn", x: 440, y: 42, w: 150, h: 52, title: "Causal Attn", sub: `O(T²) T=${T}`, ck: "coral" },
        { id: "wo", x: 614, y: 42, w: 126, h: 52, title: "Out Proj W_o", sub: `(${B},${T},${D})`, ck: "blue" },
        // Row 2: Residual1 -> Norm2 -> SwiGLU/MoE -> LM Head
        { id: "res1", x: 152, y: 156, w: 116, h: 52, title: "Residual ⊕", sub: "X + Attn", ck: "amber" },
        { id: "norm2", x: 294, y: 156, w: 106, h: 52, title: "RMSNorm 2", sub: "Pre-Norm", ck: "teal" },
        { id: "ffn", x: 426, y: 156, w: 162, h: 52, title: moe ? `MoE (${E}→${k}+${shared})` : "SwiGLU FFN", sub: `d_ff=${dff}`, ck: "indigo" },
        { id: "lmhead", x: 614, y: 156, w: 126, h: 52, title: "Norm+LM Head", sub: `(${B},${T},${cfg.V})`, ck: "coral" },
      ];

      let svg = `<svg viewBox="0 0 ${W} ${HH}" xmlns="http://www.w3.org/2000/svg" style="font-family:var(--font-sans)">
        <defs>
          <marker id="tf-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 8 5 L 0 9 z" fill="${p.inkMuted}"/>
          </marker>
          <marker id="tf-arr-res" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 8 5 L 0 9 z" fill="${p.amber}"/>
          </marker>
        </defs>`;

      // Dashed frame grouping the L × TransformerBlock
      svg += `<rect x="140" y="16" width="608" height="206" rx="12" fill="none" stroke="${p.border}" stroke-dasharray="6,4" stroke-width="1.3"/>`;
      svg += `<text x="152" y="32" font-size="11" font-weight="700" fill="${p.inkMuted}">× ${L} 层 Decoder Block（点击任意模块查看精确 Shape、参数与 FLOPs）</text>`;

      // Main flow arrows Row 1
      const edges = [
        [126, 68, 150, 68],
        [254, 68, 276, 68],
        [416, 68, 438, 68],
        [590, 68, 612, 68],
        // Row 2
        [268, 182, 292, 182],
        [400, 182, 424, 182],
        [588, 182, 612, 182],
      ];
      edges.forEach(([x1, y1, x2, y2]) => {
        svg += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${p.inkMuted}" stroke-width="1.6" marker-end="url(#tf-arr)"/>`;
      });

      // Wrap-around connector from W_o down-left to Residual 1
      svg += `<path d="M 677 94 L 677 122 L 210 122 L 210 153" fill="none" stroke="${p.inkMuted}" stroke-width="1.6" marker-end="url(#tf-arr)"/>`;

      // Residual Skip 1 (from before Norm1 directly to Residual 1)
      svg += `<path d="M 134 68 L 134 182 L 149 182" fill="none" stroke="${p.amber}" stroke-width="2" stroke-dasharray="4,3" marker-end="url(#tf-arr-res)"/>`;
      svg += `<text x="128" y="138" text-anchor="end" font-size="10" font-weight="700" fill="${p.amber}">残差捷径</text>`;

      // Residual Skip 2 (from Residual 1 underneath FFN to right side)
      svg += `<path d="M 276 182 L 276 234 L 598 234 L 598 182" fill="none" stroke="${p.amber}" stroke-width="2" stroke-dasharray="4,3"/>`;
      svg += `<circle cx="598" cy="182" r="7" fill="${p.surface}" stroke="${p.amber}" stroke-width="1.8"/>`;
      svg += `<text x="598" y="185.5" text-anchor="middle" font-size="11" font-weight="800" fill="${p.amber}">+</text>`;
      svg += `<text x="438" y="246" text-anchor="middle" font-size="10" font-weight="700" fill="${p.amber}">FFN 残差捷径（H + FFN(Norm(H))）</text>`;

      // Draw clickable nodes
      nodes.forEach((nd) => {
        const isSel = nd.id === selectedBlock;
        const c = colorMap[nd.ck];
        const fill = isSel ? c : softMap[nd.ck];
        const stroke = c;
        const tCol = isSel ? "#ffffff" : p.ink;
        const sCol = isSel ? "rgba(255,255,255,0.88)" : p.inkSec;
        svg += `<g class="tf-node" data-tf-blk="${nd.id}" style="cursor:pointer;">
          <rect x="${nd.x}" y="${nd.y}" width="${nd.w}" height="${nd.h}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isSel ? 2.4 : 1.4}"/>
          <text x="${nd.x + nd.w / 2}" y="${nd.y + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="${tCol}">${nd.title}</text>
          <text x="${nd.x + nd.w / 2}" y="${nd.y + 40}" text-anchor="middle" font-size="10.5" font-family="var(--font-mono)" fill="${sCol}">${nd.sub}</text>
        </g>`;
      });
      svg += `</svg>`;
      svgHost.innerHTML = svg;

      svgHost.querySelectorAll(".tf-node").forEach((el) => {
        el.addEventListener("click", () => {
          selectedBlock = el.dataset.tfBlk;
          render();
        });
      });

      // Detail Panel for Selected Block
      const blk = s.blocks[selectedBlock];
      const bc = colorMap[blk.colorKey];
      detailHost.innerHTML = `
        <div style="border-left:4px solid ${bc};background:${p.bgSubtle};border-radius:8px;padding:12px 16px;">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
            <strong style="font-size:14.5px;color:${p.ink};">${blk.title}</strong>
            <span style="font-family:var(--font-mono);font-size:12px;color:${bc};font-weight:700;">
              ${blk.inShape} → ${blk.outShape}
            </span>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:8px;font-size:12.5px;margin-bottom:8px;">
            <div style="background:${p.surface};border:1px solid ${p.border};border-radius:6px;padding:7px 10px;">
              <div style="color:${p.inkMuted};font-size:11px;font-weight:600;">参数量（全网该模块总计）</div>
              <div style="font-family:var(--font-mono);font-size:14px;font-weight:700;color:${p.ink};margin:2px 0;">${window.Viz.fmtNum(blk.params, 2)}</div>
              <div style="font-family:var(--font-mono);font-size:11px;color:${p.inkSec};">${blk.paramFormula}</div>
            </div>
            <div style="background:${p.surface};border:1px solid ${p.border};border-radius:6px;padding:7px 10px;">
              <div style="color:${p.inkMuted};font-size:11px;font-weight:600;">单次前向 FLOPs (B=${B}, T=${T})</div>
              <div style="font-family:var(--font-mono);font-size:14px;font-weight:700;color:${bc};margin:2px 0;">${window.Viz.fmtNum(blk.flops, 2)}FLOPs</div>
              <div style="font-family:var(--font-mono);font-size:11px;color:${p.inkSec};">${blk.flopFormula}</div>
            </div>
          </div>
          <div style="font-size:12.5px;color:${p.inkSec};line-height:1.55;">
            <strong style="color:${p.ink};">系统视角：</strong>${blk.sysNote}
          </div>
        </div>`;

      // Real-time Stacked Breakdown Bars (Params & Forward FLOPs)
      function stackedBar(title, segs, total) {
        const barSegs = segs
          .map((g) => {
            const pct = total > 0 ? (g.val / total) * 100 : 0;
            return `<div title="${g.label}: ${pct.toFixed(1)}%" style="width:${pct}%;background:${g.col};height:100%;min-width:${pct > 0.5 ? 2 : 0}px;"></div>`;
          })
          .join("");
        const legend = segs
          .map((g) => {
            const pct = total > 0 ? (g.val / total) * 100 : 0;
            return `<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;color:${p.inkSec};">
              <span style="width:9px;height:9px;border-radius:2px;background:${g.col};display:inline-block;"></span>
              ${g.label} <strong style="font-family:var(--font-mono);color:${p.ink};">${pct.toFixed(1)}%</strong>
            </span>`;
          })
          .join("");
        return `<div style="margin-top:12px;">
          <div style="font-size:12px;font-weight:700;color:${p.ink};margin-bottom:5px;">${title}</div>
          <div style="display:flex;height:14px;border-radius:6px;overflow:hidden;background:${p.bgSubtle};border:1px solid ${p.border};">${barSegs}</div>
          <div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:5px;">${legend}</div>
        </div>`;
      }

      barsHost.innerHTML =
        stackedBar(
          `总存储参数占比（共 ${window.Viz.fmtNum(s.totalParams, 2)}）`,
          [
            { label: "Embedding/LM Head", val: s.totalEmb, col: p.teal },
            { label: "Attention (QKV+O)", val: s.totalAttn, col: p.blue },
            { label: moe ? "MoE FFN (全部专家)" : "SwiGLU FFN", val: s.totalFfnStored, col: p.indigo },
          ],
          s.totalParams
        ) +
        stackedBar(
          `单次前向 FLOPs 占比（共 ${window.Viz.fmtNum(s.totalFlops, 2)}FLOPs · 拖动 Seq Len T 观察 O(T²) 变化）`,
          [
            { label: "Attention 投影 (QKV+O)", val: s.totalFlopsQkvO, col: p.blue },
            { label: "Attention 核心 O(T²)", val: s.totalFlopsAttnCore, col: p.coral },
            { label: moe ? "MoE FFN (仅激活专家)" : "SwiGLU FFN", val: s.totalFlopsFfn, col: p.indigo },
            { label: "LM Head", val: s.fLmHead, col: p.amber },
          ],
          s.totalFlops
        );

      // Metrics strip
      mTotal.textContent = window.Viz.fmtNum(s.totalParams, 2);
      mActive.textContent =
        window.Viz.fmtNum(s.activeParams, 2) +
        (moe ? ` (${((s.activeParams / s.totalParams) * 100).toFixed(1)}%)` : " (100%)");
      mFlops.textContent = window.Viz.fmtNum(s.totalFlops, 2) + "FLOPs";
      mKv.textContent = fmtBytes(s.kvBytesPerTok) + "/tok";
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.tfPreset;
        if (!PRESETS[key]) return;
        cfg = { ...PRESETS[key] };
        presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
        syncSlidersFromCfg();
        render();
      });
    });

    slL?.addEventListener("input", () => {
      cfg.L = Number(slL.value);
      render();
    });
    slD?.addEventListener("input", () => {
      const nextD = D_STOPS[Number(slD.value)];
      const ratioFfn = cfg.dff / cfg.D;
      const gqaRatio = Math.max(1, Math.round(cfg.H / cfg.Hkv));
      cfg.D = nextD;
      cfg.H = nextD >= 2048 ? Math.round(nextD / 128) : Math.max(4, Math.round(nextD / 32));
      cfg.Hkv = Math.max(1, Math.round(cfg.H / gqaRatio));
      cfg.dff = Math.max(64, Math.round((nextD * ratioFfn) / 16) * 16);
      render();
    });
    slT?.addEventListener("input", () => {
      cfg.T = T_STOPS[Number(slT.value)];
      render();
    });
    slB?.addEventListener("input", () => {
      cfg.B = Number(slB.value);
      render();
    });

    syncSlidersFromCfg();
    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", initTransformerViz);
})();
