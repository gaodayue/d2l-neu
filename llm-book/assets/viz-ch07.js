/* ==========================================================================
   Chapter 7 Interactive Visualizations
   - Viz 7A (#viz-roofline): GPU Roofline Model Calculator
   - Viz 7B (#viz-flash):    FlashAttention SRAM Tiling Animator
   ========================================================================== */
(function () {
  /* ── Viz 7A: Interactive GPU Roofline Model Calculator ────── */
  function initRoofline() {
    const root = document.getElementById("viz-roofline");
    if (!root || !window.Viz) return;

    const GPUS = {
      h100: { name: "NVIDIA H100 SXM", peakTF: 989, bwTB: 3.35, note: "80 GB HBM3 · BF16 Tensor Core" },
      a100: { name: "NVIDIA A100 SXM", peakTF: 312, bwTB: 2.0, note: "80 GB HBM2e · BF16 Tensor Core" },
      rtx4090: { name: "NVIDIA RTX 4090", peakTF: 330, bwTB: 1.01, note: "24 GB GDDR6X · FP16-acc 峰值 (BF16-FP32 为 165 TF)" },
    };

    const gpuSel = document.getElementById("rf-gpu");
    const batchInput = document.getElementById("rf-batch");
    const batchVal = document.getElementById("rf-batch-val");
    const dimSel = document.getElementById("rf-dim");
    const canvas = document.getElementById("rf-canvas");

    const mRidge = document.getElementById("rf-m-ridge");
    const mAi = document.getElementById("rf-m-ai");
    const mPerf = document.getElementById("rf-m-perf");
    const mRegime = document.getElementById("rf-m-regime");

    // Batch stops allow smooth exploration from B=1 to B=512 (covering [1, 256] plus H100 ridge crossing)
    const BATCH_STOPS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 512];

    function currentBatch() {
      const idx = Math.max(0, Math.min(BATCH_STOPS.length - 1, parseInt(batchInput.value, 10) || 0));
      return BATCH_STOPS[idx];
    }

    function render() {
      const p = window.Viz.palette();
      const gpu = GPUS[gpuSel.value] || GPUS.h100;
      const B = currentBatch();
      const D = parseInt(dimSel.value, 10) || 4096;
      batchVal.textContent = String(B);

      const ridge = gpu.peakTF / gpu.bwTB; // FLOP/Byte (TF / (TB/s) == FLOP/B)

      // Exact BF16 (2 bytes/elem) Arithmetic Intensity for MLP GEMM: X [B, D] @ W [D, 4D]
      const mlpFlops = 2 * B * D * (4 * D);
      const mlpBytes = 2 * (B * D + D * 4 * D + B * 4 * D);
      const mlpAI = mlpFlops / mlpBytes;

      // Reference workloads on the same GPU (BF16)
      const decodeAI = (2 * 1 * D * (4 * D)) / (2 * (D + 4 * D * D + 4 * D)); // ~1.0 FLOP/B
      const normAI = 1.25; // RMSNorm: ~5 FLOPs / 4 bytes read+write (BF16)
      // Standard materialized attention (T=4096, d_head=128, BF16 QKVO + FP32 S,P)
      const Tref = 4096, dh = 128;
      const stdAttnAI = (4 * Tref * Tref * dh) / (8 * Tref * dh + 16 * Tref * Tref); // ~31.0 FLOP/B
      // FlashAttention-2 (Causal, T=4096, d_head=128, Br=128): moves ~2Td*(1 + (T/Br+1)/2)*2 B
      const flashBytes = 4 * Tref * dh * (1 + (Tref / 128 + 1) / 2);
      const flashAttnAI = (2 * Tref * Tref * dh) / flashBytes; // causal halves FLOPs too -> ~183 FLOP/B

      function attainable(ai) {
        return Math.min(gpu.peakTF, gpu.bwTB * ai);
      }

      const mlpPerf = attainable(mlpAI);
      const isComputeBound = mlpAI >= ridge;
      const utilPct = (mlpPerf / gpu.peakTF) * 100;

      mRidge.textContent = `${ridge.toFixed(0)} FLOP/B`;
      mAi.textContent = `${mlpAI.toFixed(1)} FLOP/B`;
      mPerf.textContent = `${mlpPerf.toFixed(1)} TF (${utilPct.toFixed(0)}%)`;
      mRegime.textContent = isComputeBound ? "Compute-bound (吃满算力)" : "Memory-bound (受限于带宽)";
      mRegime.className = "viz-metric-value " + (isComputeBound ? "teal" : "coral");

      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 355);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = { l: 64, r: 28, t: 38, b: 50 };
      const plotW = w - pad.l - pad.r;
      const plotH = h - pad.t - pad.b;

      const xMin = Math.log10(0.4);
      const xMax = Math.log10(1600);
      const yMin = Math.log10(0.8);
      const yMax = Math.log10(3200);

      const toX = (ai) => pad.l + ((Math.log10(ai) - xMin) / (xMax - xMin)) * plotW;
      const toY = (tf) => pad.t + (1 - (Math.log10(tf) - yMin) / (yMax - yMin)) * plotH;

      const ridgeX = toX(ridge);
      const peakY = toY(gpu.peakTF);

      // Shaded regime regions
      ctx.fillStyle = p.coralSoft;
      ctx.fillRect(pad.l, pad.t, Math.max(0, ridgeX - pad.l), plotH);
      ctx.fillStyle = p.tealSoft;
      ctx.fillRect(ridgeX, pad.t, Math.max(0, pad.l + plotW - ridgeX), plotH);

      // Top bar above plot: GPU headline spec (left) & Ridge summary (right) — zero collision!
      ctx.font = "700 11.5px JetBrains Mono, monospace";
      ctx.fillStyle = p.blue;
      ctx.textAlign = "left";
      ctx.fillText(`${gpu.name} · Peak ${gpu.peakTF} TF · BW ${gpu.bwTB} TB/s`, pad.l, 22);
      ctx.fillStyle = p.amber;
      ctx.textAlign = "right";
      ctx.fillText(`Ridge Point I* = ${ridge.toFixed(0)} FLOP/B`, pad.l + plotW, 22);

      // Regime labels cleanly inside top corners of plot
      ctx.font = "600 11px var(--font-sans), sans-serif";
      ctx.fillStyle = p.coral;
      ctx.textAlign = "left";
      ctx.fillText("Memory-Bandwidth-Bound (带宽墙)", pad.l + 10, pad.t + 16);
      ctx.fillStyle = p.teal;
      ctx.textAlign = "right";
      ctx.fillText("Compute-Bound (算力天花板)", pad.l + plotW - 10, pad.t + 16);

      // Log Grid
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      const xTicks = [0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.fillStyle = p.inkMuted;
      xTicks.forEach((v) => {
        const x = toX(v);
        if (x < pad.l || x > pad.l + plotW) return;
        ctx.beginPath();
        ctx.moveTo(x, pad.t);
        ctx.lineTo(x, pad.t + plotH);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(String(v), x, pad.t + plotH + 17);
      });

      const yTicks = [1, 3, 10, 30, 100, 300, 1000];
      yTicks.forEach((v) => {
        const y = toY(v);
        if (y < pad.t || y > pad.t + plotH) return;
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + plotW, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(v >= 1000 ? "1000" : String(v), pad.l - 8, y + 4);
      });

      // Axes border
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pad.l, pad.t, plotW, plotH);

      // Axis titles
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 12px var(--font-sans), sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Arithmetic Intensity 算术强度 I (FLOP / Byte, 对数坐标)", pad.l + plotW / 2, h - 10);

      ctx.save();
      ctx.translate(18, pad.t + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("可达吞吐 Performance (TFLOP/s)", 0, 0);
      ctx.restore();

      // Vertical Ridge Point dashed line
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = p.amber;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(ridgeX, peakY);
      ctx.lineTo(ridgeX, pad.t + plotH);
      ctx.stroke();
      ctx.restore();

      // Roofline Polyline
      const xStartAI = Math.max(0.4, 0.8 / gpu.bwTB);
      ctx.strokeStyle = p.blue;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(toX(xStartAI), toY(gpu.bwTB * xStartAI));
      ctx.lineTo(ridgeX, peakY);
      ctx.lineTo(pad.l + plotW, peakY);
      ctx.stroke();

      // Ridge Point dot + non-overlapping lower badge along dashed line
      ctx.fillStyle = p.amber;
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ridgeX, peakY, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      const ridgeTag = `I*=${ridge.toFixed(0)}`;
      ctx.font = "700 10.5px JetBrains Mono, monospace";
      const rtw = ctx.measureText(ridgeTag).width;
      window.Viz.roundRect(ctx, ridgeX - rtw / 2 - 4, pad.t + plotH - 24, rtw + 8, 16, 4);
      ctx.fillStyle = p.dark ? "rgba(22,28,39,0.9)" : "rgba(255,255,255,0.92)";
      ctx.fill();
      ctx.fillStyle = p.amber;
      ctx.textAlign = "center";
      ctx.fillText(ridgeTag, ridgeX, pad.t + plotH - 12);

      // Workload points — carefully staggered offsets so labels never collide at any B
      const points = [
        { label: "Decode GEMV (B=1)", ai: decodeAI, color: p.coral, dx: 8, dy: 16, align: "left" },
        { label: "RMSNorm", ai: normAI, color: p.purple, dx: 8, dy: -11, align: "left" },
        { label: "Attn (Naive)", ai: stdAttnAI, color: p.amber, dx: 6, dy: 19, align: "left" },
        { label: "FlashAttn-2", ai: flashAttnAI, color: p.teal, dx: 8, dy: 17, align: "left" },
        { label: `MLP GEMM (B=${B})`, ai: mlpAI, color: p.blue, dx: 0, dy: -16, align: "center", hero: true },
      ];

      points.forEach((pt) => {
        const px = toX(pt.ai);
        const py = toY(attainable(pt.ai));

        if (pt.hero) {
          // Drop line to x-axis
          ctx.save();
          ctx.setLineDash([3, 3]);
          ctx.strokeStyle = p.blue;
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(px, pad.t + plotH);
          ctx.stroke();
          ctx.restore();

          // Glow ring
          ctx.fillStyle = p.blueSoft;
          ctx.beginPath();
          ctx.arc(px, py, 12, 0, Math.PI * 2);
          ctx.fill();
        }

        ctx.fillStyle = pt.color;
        ctx.strokeStyle = p.bg;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(px, py, pt.hero ? 6.5 : 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Label with clean background pill so text never clashes with grid lines
        ctx.font = pt.hero ? "700 11.5px var(--font-sans), sans-serif" : "600 10.5px var(--font-sans), sans-serif";
        const tw = ctx.measureText(pt.label).width;
        let lx = px + pt.dx;
        let ly = py + pt.dy;
        // Clamp label inside plot
        if (pt.align === "center") {
          lx = Math.max(pad.l + tw / 2 + 4, Math.min(pad.l + plotW - tw / 2 - 4, lx));
        } else if (pt.align === "left") {
          lx = Math.min(pad.l + plotW - tw - 6, lx);
        } else {
          lx = Math.max(pad.l + tw + 6, lx);
        }
        ly = Math.max(pad.t + 32, Math.min(pad.t + plotH - 8, ly));

        const bx = pt.align === "center" ? lx - tw / 2 - 4 : pt.align === "left" ? lx - 4 : lx - tw - 4;
        window.Viz.roundRect(ctx, bx, ly - 11, tw + 8, 16, 4);
        ctx.fillStyle = p.dark ? "rgba(22,28,39,0.88)" : "rgba(255,255,255,0.90)";
        ctx.fill();
        ctx.fillStyle = pt.color;
        ctx.textAlign = pt.align;
        ctx.fillText(pt.label, lx, ly + 1);
      });
    }

    gpuSel.addEventListener("change", render);
    batchInput.addEventListener("input", render);
    dimSel.addEventListener("change", render);
    window.Viz.onThemeChange(render);
    render();
  }

  /* ── Viz 7B: FlashAttention SRAM Tiling Animator ──────────── */
  function initFlashAnimator() {
    const root = document.getElementById("viz-flash");
    if (!root || !window.Viz) return;

    const btnPrev = document.getElementById("fa-prev");
    const btnPlay = document.getElementById("fa-play");
    const btnNext = document.getElementById("fa-next");
    const btnReset = document.getElementById("fa-reset");
    const chkCausal = document.getElementById("fa-causal");
    const stepLabel = document.getElementById("fa-step-label");
    const canvas = document.getElementById("fa-canvas");

    const mTile = document.getElementById("fa-m-tile");
    const mState = document.getElementById("fa-m-state");
    const mHbm = document.getElementById("fa-m-hbm");
    const mSave = document.getElementById("fa-m-save");

    const N = 4; // 4 x 4 tiled blocks
    let stepIdx = 0;
    let timer = null;

    // Deterministic synthetic block max/sum values for pedagogical online softmax display
    const BLOCK_MAX = [
      [1.42, 0.85, 1.10, 0.62],
      [0.94, 1.78, 1.20, 0.55],
      [1.15, 1.32, 2.04, 0.88],
      [0.77, 1.51, 1.39, 1.92],
    ];

    function buildSteps(causal) {
      const steps = [];
      for (let i = 0; i < N; i++) {
        let mCur = -Infinity;
        let lCur = 0;
        for (let j = 0; j < N; j++) {
          if (causal && j > i) continue;
          const mBlk = BLOCK_MAX[i][j];
          const mNew = Math.max(mCur, mBlk);
          const alpha = mCur === -Infinity ? 0 : Math.exp(mCur - mNew);
          const lNew = alpha * lCur + 3.2 * Math.exp(mBlk - mNew);
          const isLastForRow = causal ? j === i : j === N - 1;
          steps.push({ i, j, mOld: mCur, mBlk, mNew, alpha, lNew, writeOut: isLastForRow });
          mCur = mNew;
          lCur = lNew;
        }
      }
      return steps;
    }

    function stopPlay() {
      if (timer) {
        clearInterval(timer);
        timer = null;
        btnPlay.textContent = "▶ 自动播放";
        btnPlay.classList.remove("active");
      }
    }

    function render() {
      const p = window.Viz.palette();
      const causal = chkCausal.checked;
      const steps = buildSteps(causal);
      if (stepIdx >= steps.length) stepIdx = steps.length - 1;
      if (stepIdx < 0) stepIdx = 0;
      const cur = steps[stepIdx];

      stepLabel.textContent = `Step ${stepIdx + 1}/${steps.length} · Q${cur.i} × K${cur.j},V${cur.j}`;

      // Track completed tiles & rows
      const doneSet = new Set();
      const doneRows = new Set();
      let qLoads = 0, kvLoads = 0, oWrites = 0;
      const loadedQ = new Set();
      for (let s = 0; s <= stepIdx; s++) {
        const st = steps[s];
        doneSet.add(`${st.i},${st.j}`);
        if (!loadedQ.has(st.i)) {
          loadedQ.add(st.i);
          qLoads++;
        }
        kvLoads += 2; // K_j and V_j
        if (st.writeOut) {
          doneRows.add(st.i);
          oWrites++;
        }
      }

      // Quantitative HBM ratio at realistic T=4096, d=64, Br=128 (BF16 QKVO, FP32 S/P in Naive)
      const Tref = 4096, dRef = 64, Br = 128;
      const naiveMB = (4 * Tref * dRef * 2 + 4 * Tref * Tref * 4) / (1024 * 1024); // 258 MB
      const kvPasses = causal ? (Tref / Br + 1) / 2 : Tref / Br;
      const flashTotalMB = (2 * Tref * dRef * 2 + kvPasses * 2 * Tref * dRef * 2) / (1024 * 1024);
      const progress = (stepIdx + 1) / steps.length;
      const flashCurMB = flashTotalMB * progress;
      const ratio = naiveMB / flashTotalMB;

      mTile.textContent = `Tile (Q${cur.i}, K${cur.j})`;
      mState.textContent = `m=${cur.mNew.toFixed(2)}, α=${cur.alpha.toFixed(2)}`;
      mHbm.textContent = `Q:${qLoads} · K/V:${kvLoads} · O:${oWrites} 块`;
      mSave.textContent = `${ratio.toFixed(1)}× HBM IO 缩减`;

      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 365);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      // Left Panel: HBM (Slow, Large)
      window.Viz.roundRect(ctx, 14, 14, 224, 246, 10);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.4;
      ctx.stroke();

      ctx.fillStyle = p.coral;
      ctx.font = "700 12px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("HBM 显存 (80 GB · 3.35 TB/s)", 24, 36);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10.5px var(--font-sans), sans-serif";
      ctx.fillText("容量大但带宽慢 — 严禁落盘 T×T 矩阵", 24, 52);

      // Draw Q, K, V, O block stacks inside HBM
      const drawStack = (label, x, y, activeIdx, activeColor, doneSetRows, isWritten) => {
        ctx.fillStyle = p.inkSec;
        ctx.font = "700 11px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(label, x + 20, y - 6);
        for (let k = 0; k < N; k++) {
          const by = y + k * 40;
          const isAct = k === activeIdx;
          const isDone = doneSetRows && doneSetRows.has(k);
          window.Viz.roundRect(ctx, x, by, 40, 33, 5);
          ctx.fillStyle = isAct ? activeColor : isDone ? p.greenSoft : p.bgSubtle;
          ctx.fill();
          ctx.strokeStyle = isAct ? activeColor : isDone ? p.green : p.border;
          ctx.lineWidth = isAct ? 2 : 1.1;
          ctx.stroke();

          ctx.fillStyle = isAct ? "#ffffff" : isDone ? p.green : p.inkSec;
          ctx.font = "600 11px JetBrains Mono, monospace";
          ctx.fillText(`${label}${k}`, x + 20, by + 20);
          if (isWritten && isDone) {
            ctx.fillStyle = p.green;
            ctx.font = "700 9px sans-serif";
            ctx.fillText("✓", x + 34, by + 11);
          }
        }
      };

      drawStack("Q", 24, 82, cur.i, p.blue, null, false);
      drawStack("K", 76, 82, cur.j, p.teal, null, false);
      drawStack("V", 128, 82, cur.j, p.teal, null, false);
      drawStack("O", 184, 82, cur.writeOut ? cur.i : -1, p.green, doneRows, true);

      // Arrows HBM -> SRAM (wider dedicated channel x=242..300)
      window.Viz.drawArrow(ctx, 243, 122, 298, 122, p.blue, 2.2, 8);
      ctx.fillStyle = p.blue;
      ctx.font = "700 10.5px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText("载入", 270, 99);
      ctx.fillText("Qᵢ,Kⱼ,Vⱼ", 270, 113);

      // Arrow SRAM -> HBM (write O_i only when row finishes)
      if (cur.writeOut) {
        window.Viz.drawArrow(ctx, 298, 194, 243, 194, p.green, 2.4, 8);
        ctx.fillStyle = p.green;
        ctx.font = "700 10.5px JetBrains Mono, monospace";
        ctx.fillText(`写回 O${cur.i}`, 270, 211);
      } else {
        ctx.fillStyle = p.inkMuted;
        ctx.font = "10px var(--font-sans), sans-serif";
        ctx.fillText("片上累积", 270, 196);
        ctx.fillText("暂不写回", 270, 210);
      }

      // Right Panel: On-Chip SRAM (Fast, Small)
      window.Viz.roundRect(ctx, 302, 14, 444, 246, 10);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.teal;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      ctx.fillStyle = p.teal;
      ctx.font = "700 12.5px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("片上 SRAM / Shared Memory (~20 MB · >30 TB/s)", 316, 36);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "11px var(--font-sans), sans-serif";
      ctx.fillText("在寄存器与 SRAM 内融合 QKᵀ → Online Softmax → PV", 316, 52);

      // Virtual 4x4 Score Grid S_ij
      const gx = 322, gy = 76, cell = 38, gap = 5;
      ctx.fillStyle = p.inkSec;
      ctx.font = "700 11px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      for (let j = 0; j < N; j++) {
        ctx.fillText(`K${j}`, gx + j * (cell + gap) + cell / 2, gy - 6);
      }
      ctx.textAlign = "right";
      for (let i = 0; i < N; i++) {
        ctx.fillText(`Q${i}`, gx - 6, gy + i * (cell + gap) + cell / 2 + 4);
      }

      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          const cx = gx + j * (cell + gap);
          const cy = gy + i * (cell + gap);
          const isSkipped = causal && j > i;
          const isCur = i === cur.i && j === cur.j;
          const isDone = doneSet.has(`${i},${j}`);

          window.Viz.roundRect(ctx, cx, cy, cell, cell, 5);
          if (isSkipped) {
            ctx.fillStyle = p.bgSubtle;
            ctx.fill();
            ctx.strokeStyle = p.grid;
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = p.inkMuted;
            ctx.font = "10px var(--font-sans), sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("Skip", cx + cell / 2, cy + cell / 2 + 4);
          } else if (isCur) {
            ctx.fillStyle = p.amber;
            ctx.fill();
            ctx.strokeStyle = p.ink;
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.fillStyle = "#111827";
            ctx.font = "700 11px JetBrains Mono, monospace";
            ctx.textAlign = "center";
            ctx.fillText(`S${i}${j}`, cx + cell / 2, cy + cell / 2 + 4);
          } else if (isDone) {
            ctx.fillStyle = p.tealSoft;
            ctx.fill();
            ctx.strokeStyle = p.teal;
            ctx.lineWidth = 1.2;
            ctx.stroke();
            ctx.fillStyle = p.teal;
            ctx.font = "600 10.5px JetBrains Mono, monospace";
            ctx.textAlign = "center";
            ctx.fillText("✓", cx + cell / 2, cy + cell / 2 + 4);
          } else {
            ctx.fillStyle = p.bg;
            ctx.fill();
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = p.inkMuted;
            ctx.font = "10px JetBrains Mono, monospace";
            ctx.textAlign = "center";
            ctx.fillText(`S${i}${j}`, cx + cell / 2, cy + cell / 2 + 4);
          }
        }
      }

      // Online Softmax Registers Card inside SRAM panel
      const rx = 506, ry = 70, rw = 226, rh = 174;
      window.Viz.roundRect(ctx, rx, ry, rw, rh, 8);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.textAlign = "left";
      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans), sans-serif";
      ctx.fillText(`Online Softmax 状态 (行 Q${cur.i})`, rx + 12, ry + 22);

      const rows = [
        [`块内最大 m_blk`, cur.mBlk.toFixed(2), p.amber],
        [`全局最大 m_new`, cur.mNew.toFixed(2), p.blue],
        [`重缩放 α = e^(m-m')`, cur.alpha.toFixed(3), p.purple],
        [`归一化分母 ℓ_new`, cur.lNew.toFixed(2), p.teal],
      ];
      rows.forEach(([k, v, col], idx) => {
        const yPos = ry + 48 + idx * 24;
        ctx.fillStyle = p.inkSec;
        ctx.font = "11.5px var(--font-sans), sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(k, rx + 12, yPos);
        ctx.fillStyle = col;
        ctx.font = "700 12px JetBrains Mono, monospace";
        ctx.textAlign = "right";
        ctx.fillText(v, rx + rw - 12, yPos);
      });

      ctx.fillStyle = cur.writeOut ? p.green : p.inkMuted;
      ctx.font = "600 11px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        cur.writeOut ? `→ O${cur.i} = Õ${cur.i} / ℓ_new，写回 HBM！` : `→ Õ${cur.i} ← α·Õ${cur.i} + P̃·V${cur.j} (片上累积)`,
        rx + 12,
        ry + rh - 14
      );

      // Bottom Bar Chart: HBM Traffic Comparison (T=4096, d=64, Single Head)
      const by = 274;
      window.Viz.roundRect(ctx, 14, by, 732, 78, 10);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("单 Head HBM 累计访存量对比（参考尺度 T=4096, d=64, Br=128）", 26, by + 20);

      const barX = 185, barMaxW = 460;
      // Standard Attention bar
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11.5px var(--font-sans), sans-serif";
      ctx.fillText("Standard O(T²)", 26, by + 44);
      window.Viz.roundRect(ctx, barX, by + 33, barMaxW, 14, 4);
      ctx.fillStyle = p.coral;
      ctx.fill();
      ctx.fillStyle = p.coral;
      ctx.font = "700 11.5px JetBrains Mono, monospace";
      ctx.fillText(`${naiveMB.toFixed(1)} MB`, barX + barMaxW + 10, by + 44);

      // FlashAttention bar (grows live with step progress)
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11.5px var(--font-sans), sans-serif";
      ctx.fillText("FlashAttn O(T²d/M)", 26, by + 66);
      const flashW = Math.max(8, (flashCurMB / naiveMB) * barMaxW);
      const flashFullW = Math.max(8, (flashTotalMB / naiveMB) * barMaxW);
      // Ghost outline for full FlashAttn total
      window.Viz.roundRect(ctx, barX, by + 55, flashFullW, 14, 4);
      ctx.fillStyle = p.tealSoft;
      ctx.fill();
      // Filled live progress
      window.Viz.roundRect(ctx, barX, by + 55, flashW, 14, 4);
      ctx.fillStyle = p.teal;
      ctx.fill();
      ctx.fillStyle = p.teal;
      ctx.font = "700 11.5px JetBrains Mono, monospace";
      ctx.fillText(`${flashCurMB.toFixed(1)} / ${flashTotalMB.toFixed(1)} MB`, barX + flashFullW + 10, by + 66);
    }

    btnPrev.addEventListener("click", () => {
      stopPlay();
      stepIdx = Math.max(0, stepIdx - 1);
      render();
    });
    btnNext.addEventListener("click", () => {
      stopPlay();
      const steps = buildSteps(chkCausal.checked);
      stepIdx = (stepIdx + 1) % steps.length;
      render();
    });
    btnReset.addEventListener("click", () => {
      stopPlay();
      stepIdx = 0;
      render();
    });
    btnPlay.addEventListener("click", () => {
      if (timer) {
        stopPlay();
        return;
      }
      btnPlay.textContent = "⏸ 暂停";
      btnPlay.classList.add("active");
      timer = setInterval(() => {
        const steps = buildSteps(chkCausal.checked);
        stepIdx = (stepIdx + 1) % steps.length;
        render();
      }, 850);
    });
    chkCausal.addEventListener("change", () => {
      stopPlay();
      stepIdx = 0;
      render();
    });
    window.Viz.onThemeChange(render);
    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initRoofline();
    initFlashAnimator();
  });
})();
