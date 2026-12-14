/* ==========================================================================
   Chapter 8 Interactive Visualizations
   - Viz 8A (#viz-mem):     Training Memory Breakdown & Checkpointing Calculator
   - Viz 8B (#viz-scaling): Chinchilla Scaling Laws Budget Planner
   ========================================================================== */
(function () {
  /* ── Viz 8A: Training Memory Breakdown & Checkpointing ────── */
  function initMemCalculator() {
    const root = document.getElementById("viz-mem");
    if (!root || !window.Viz) return;

    const PRESETS = {
      "1b": { label: "1B (Llama-style)", N: 1.2e9, L: 16, D: 2048 },
      "7b": { label: "7B (Llama-2/3-8B)", N: 7.0e9, L: 32, D: 4096 },
      "70b": { label: "70B (Llama-3-70B)", N: 70.0e9, L: 80, D: 8192 },
    };

    let currentPreset = "7b";
    const presetBtns = root.querySelectorAll("[data-preset]");
    const batchInput = document.getElementById("mem-batch");
    const batchVal = document.getElementById("mem-batch-val");
    const seqInput = document.getElementById("mem-seq");
    const seqVal = document.getElementById("mem-seq-val");
    const chkBf16 = document.getElementById("mem-bf16");
    const chkCkpt = document.getElementById("mem-ckpt");
    const canvas = document.getElementById("mem-canvas");

    const mTotal = document.getElementById("mem-m-total");
    const mStatic = document.getElementById("mem-m-static");
    const mAct = document.getElementById("mem-m-act");
    const mGpus = document.getElementById("mem-m-gpus");

    function computeBreakdown(cfg, B, T, bf16, ckpt) {
      const GB = 1e9;
      const N = cfg.N;
      // Static Training State:
      // - Pure FP32: Weights (4N) + Grads (4N) + AdamW m,v (8N) = 16N
      // - BF16 Mixed Precision: BF16 Weights (2N) + BF16 Grads (2N) + FP32 Master (4N) + AdamW m,v (8N) = 16N
      const wGB = (bf16 ? 2 : 4) * N / GB;
      const gGB = (bf16 ? 2 : 4) * N / GB;
      const optGB = (bf16 ? 12 : 8) * N / GB; // Master (4N) + m (4N) + v (4N) when BF16

      // Activations (with FlashAttention so O(T^2) attention scores aren't saved):
      // ~11 stored intermediate activations per token per layer (RMSNorm, QKV, MLP gate/up/silu) -> 22 B T D bytes in BF16 (44 in FP32)
      const elemBytes = bf16 ? 2 : 4;
      const fullLayerBytes = 11 * elemBytes * B * T * cfg.D;
      let actBytes;
      if (ckpt) {
        // Save only 1 boundary tensor per layer + peak recompute buffer for 1 active layer
        actBytes = cfg.L * elemBytes * B * T * cfg.D + fullLayerBytes;
      } else {
        actBytes = cfg.L * fullLayerBytes;
      }
      const actGB = actBytes / GB;
      const totalGB = wGB + gGB + optGB + actGB;
      return { wGB, gGB, optGB, actGB, totalGB, staticGB: wGB + gGB + optGB };
    }

    function render() {
      const p = window.Viz.palette();
      const cfg = PRESETS[currentPreset] || PRESETS["7b"];
      const B = parseInt(batchInput.value, 10) || 4;
      const T = parseInt(seqInput.value, 10) || 2048;
      const bf16 = chkBf16.checked;
      const ckpt = chkCkpt.checked;

      batchVal.textContent = String(B);
      seqVal.textContent = String(T);

      const cur = computeBreakdown(cfg, B, T, bf16, ckpt);
      const altCkpt = computeBreakdown(cfg, B, T, bf16, !ckpt);
      const h100Cap = 80;
      const fits = cur.totalGB <= h100Cap;
      const minGpus = Math.ceil(cur.totalGB / (h100Cap * 0.85)); // leave ~15% allocator/CUDA headroom

      mTotal.textContent = `${cur.totalGB.toFixed(1)} GB`;
      mTotal.className = "viz-metric-value " + (fits ? "teal" : "coral");
      mStatic.textContent = `${cur.staticGB.toFixed(1)} GB`;
      mAct.textContent = `${cur.actGB.toFixed(1)} GB`;
      mGpus.textContent = fits ? "1 卡 H100 可装下" : `OOM · 至少 ${minGpus}× H100`;
      mGpus.className = "viz-metric-value " + (fits ? "teal" : "coral");

      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 270);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const padL = 24, padR = 24, barW = w - padL - padR;
      // Scale axis gracefully so both the 80 GB wall and total bar are legible
      const maxScale = Math.max(100, Math.ceil((Math.max(cur.totalGB, altCkpt.totalGB) * 1.15) / 20) * 20);
      const toW = (gb) => (gb / maxScale) * barW;

      const segments = [
        { key: "wGB", name: bf16 ? "Weights (BF16 · 2B/p)" : "Weights (FP32 · 4B/p)", color: p.blue },
        { key: "gGB", name: bf16 ? "Gradients (BF16 · 2B/p)" : "Gradients (FP32 · 4B/p)", color: p.indigo },
        { key: "optGB", name: bf16 ? "FP32 Master + AdamW (12B/p)" : "AdamW m,v (8B/p)", color: p.amber },
        { key: "actGB", name: "Activations (中间激活)", color: p.teal },
      ];

      // Legend row at top
      let lx = padL;
      ctx.font = "600 11.5px var(--font-sans), sans-serif";
      segments.forEach((seg) => {
        window.Viz.roundRect(ctx, lx, 14, 11, 11, 3);
        ctx.fillStyle = seg.color;
        ctx.fill();
        ctx.fillStyle = p.inkSec;
        ctx.textAlign = "left";
        ctx.fillText(seg.name, lx + 16, 23.5);
        lx += ctx.measureText(seg.name).width + 32;
      });

      function drawStackedBar(y, title, data, highlight) {
        ctx.fillStyle = highlight ? p.ink : p.inkMuted;
        ctx.font = highlight ? "700 12.5px var(--font-sans), sans-serif" : "600 11.5px var(--font-sans), sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(title, padL, y - 8);

        ctx.textAlign = "right";
        ctx.fillStyle = data.totalGB > h100Cap ? p.coral : p.teal;
        ctx.font = "700 12px JetBrains Mono, monospace";
        ctx.fillText(
          `${data.totalGB.toFixed(1)} GB (${data.totalGB > h100Cap ? "超出单卡 H100" : "单卡可容纳"})`,
          padL + barW,
          y - 8
        );

        // Track background
        window.Viz.roundRect(ctx, padL, y, barW, 42, 7);
        ctx.fillStyle = p.bgSubtle;
        ctx.fill();

        let curX = padL;
        segments.forEach((seg, idx) => {
          const val = data[seg.key];
          const sw = toW(val);
          if (sw <= 0.5) return;
          ctx.save();
          ctx.fillStyle = seg.color;
          ctx.globalAlpha = highlight ? 1 : 0.48;
          ctx.fillRect(curX, y, sw, 42);
          ctx.restore();

          if (sw > 46) {
            ctx.fillStyle = idx === 2 && !p.dark ? "#1a1d24" : "#ffffff";
            ctx.font = "700 11px JetBrains Mono, monospace";
            ctx.textAlign = "center";
            ctx.fillText(`${val.toFixed(1)}G`, curX + sw / 2, y + 25);
          }
          curX += sw;
        });

        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1.2;
        window.Viz.roundRect(ctx, padL, y, barW, 42, 7);
        ctx.stroke();
      }

      // Main active bar + Counterfactual Checkpointing comparison bar
      drawStackedBar(66, `当前配置: ${cfg.label} · B=${B}, T=${T} · ${bf16 ? "BF16" : "FP32"} · ${ckpt ? "已开 Checkpointing" : "未开 Checkpointing"}`, cur, true);
      drawStackedBar(152, `对照（${!ckpt ? "若开启 Checkpointing" : "若关闭 Checkpointing"}）`, altCkpt, false);

      // X-axis ticks
      const axisY = 216;
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, axisY);
      ctx.lineTo(padL + barW, axisY);
      ctx.stroke();

      const tickCount = 5;
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.fillStyle = p.inkMuted;
      for (let i = 0; i <= tickCount; i++) {
        const gb = (maxScale / tickCount) * i;
        const tx = padL + toW(gb);
        ctx.beginPath();
        ctx.moveTo(tx, axisY);
        ctx.lineTo(tx, axisY + 5);
        ctx.stroke();
        ctx.textAlign = i === 0 ? "left" : i === tickCount ? "right" : "center";
        ctx.fillText(`${Math.round(gb)} GB`, tx, axisY + 18);
      }

      // 80 GB H100 Red Capacity Wall (cleanly aligned to bar area, never crossing title text)
      const wallX = padL + toW(h100Cap);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = p.coral;
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(wallX, 64);
      ctx.lineTo(wallX, axisY);
      ctx.stroke();
      ctx.restore();

      // Badge on top of 80 GB line
      const wallLabel = "80 GB H100 单卡上限";
      ctx.font = "700 11px var(--font-sans), sans-serif";
      const wlW = ctx.measureText(wallLabel).width + 12;
      const badgeX = Math.max(padL, Math.min(padL + barW - wlW, wallX - wlW / 2));
      window.Viz.roundRect(ctx, badgeX, 240, wlW, 20, 5);
      ctx.fillStyle = p.coral;
      ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.textAlign = "center";
      ctx.fillText(wallLabel, badgeX + wlW / 2, 254);
    }

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        presetBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        currentPreset = btn.dataset.preset;
        render();
      });
    });
    batchInput.addEventListener("input", render);
    seqInput.addEventListener("input", render);
    chkBf16.addEventListener("change", render);
    chkCkpt.addEventListener("change", render);
    window.Viz.onThemeChange(render);
    render();
  }

  /* ── Viz 8B: Chinchilla Scaling Laws Budget Planner ───────── */
  function initScalingPlanner() {
    const root = document.getElementById("viz-scaling");
    if (!root || !window.Viz) return;

    // Besiroglu et al. (2024) refit of Chinchilla: L(N, D) = E + A/N^alpha + B/D^beta
    const E = 1.82, A = 482.0, B_COEF = 2085.4, ALPHA = 0.348, BETA = 0.366;
    const FLOPS_PER_H100_DAY = 989e12 * 0.40 * 86400; // 40% MFU = 3.418e19 FLOPs/day

    const daysInput = document.getElementById("sc-days");
    const daysVal = document.getElementById("sc-days-val");
    const nInput = document.getElementById("sc-n");
    const nVal = document.getElementById("sc-n-val");
    const btnChin = document.getElementById("sc-preset-chinchilla");
    const btnLlama = document.getElementById("sc-preset-llama");
    const btnUltra = document.getElementById("sc-preset-ultra");
    const canvas = document.getElementById("sc-canvas");

    const mTokens = document.getElementById("sc-m-tokens");
    const mRatio = document.getElementById("sc-m-ratio");
    const mLoss = document.getElementById("sc-m-loss");
    const mInfer = document.getElementById("sc-m-infer");

    function lossAt(N, D) {
      return E + A / Math.pow(N, ALPHA) + B_COEF / Math.pow(D, BETA);
    }

    function optForCompute(C) {
      const G = Math.pow((ALPHA * A) / (BETA * B_COEF), 1 / (ALPHA + BETA));
      const Nopt = G * Math.pow(C / 6, BETA / (ALPHA + BETA));
      const Dopt = C / (6 * Nopt);
      return { Nopt, Dopt, Lopt: lossAt(Nopt, Dopt) };
    }

    // Sliders operate on log10 scales:
    // days: 10^1 (10) .. 10^5 (100,000) -> slider 100..500 (val / 100)
    // N (Billions): 0.3B .. 300B -> slider -52..248 (val / 100)
    function currentDays() {
      return Math.pow(10, parseFloat(daysInput.value) / 100);
    }
    function currentNBillions() {
      return Math.pow(10, parseFloat(nInput.value) / 100);
    }
    function setNBillions(nb) {
      const clamped = Math.max(0.3, Math.min(300, nb));
      nInput.value = String(Math.round(Math.log10(clamped) * 100));
    }

    function render() {
      const p = window.Viz.palette();
      const days = currentDays();
      const C = days * FLOPS_PER_H100_DAY;
      const { Nopt, Dopt, Lopt } = optForCompute(C);
      const NoptB = Nopt / 1e9;

      const NB = currentNBillions();
      const N = NB * 1e9;
      const D = C / (6 * N);
      const ratio = D / N;
      const Lcur = lossAt(N, D);
      const deltaL = Lcur - Lopt;
      const inferSpeedup = Nopt / N;

      daysVal.textContent = days >= 1000 ? `${(days / 1000).toFixed(1)}k 卡天` : `${Math.round(days)} 卡天`;
      nVal.textContent = NB >= 10 ? `${NB.toFixed(1)}B` : `${NB.toFixed(2)}B`;

      mTokens.textContent = (D >= 1e12 ? `${(D / 1e12).toFixed(2)}T` : `${(D / 1e9).toFixed(1)}B`) + ` (${C.toExponential(1)})`;
      mRatio.textContent = `${ratio >= 100 ? Math.round(ratio) : ratio.toFixed(1)} tok/p`;
      mLoss.textContent = `${Lcur.toFixed(4)} (+${deltaL.toFixed(4)})`;
      mInfer.textContent = inferSpeedup >= 1 ? `${inferSpeedup.toFixed(2)}× 推理更便宜` : `${(1 / inferSpeedup).toFixed(2)}× 推理更贵`;
      mInfer.className = "viz-metric-value " + (inferSpeedup >= 1 ? "teal" : "coral");

      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 340);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const pad = { l: 62, r: 28, t: 32, b: 48 };
      const plotW = w - pad.l - pad.r;
      const plotH = h - pad.t - pad.b;

      // Dynamic X-range centered nicely around NoptB (1.5 decades left, 1.0 decade right)
      const logMin = Math.log10(Math.max(0.25, NoptB / 28));
      const logMax = Math.log10(Math.min(400, NoptB * 8));
      const sampleCount = 140;
      const pts = [];
      let yMaxVal = Lopt + 0.35;
      for (let i = 0; i <= sampleCount; i++) {
        const logN = logMin + (i / sampleCount) * (logMax - logMin);
        const nb = Math.pow(10, logN);
        const nValAbs = nb * 1e9;
        const dValAbs = C / (6 * nValAbs);
        const lv = lossAt(nValAbs, dValAbs);
        pts.push({ nb, logN, lv });
      }
      const yMinVal = Math.max(E, Lopt - 0.06);
      yMaxVal = Math.min(Lopt + 0.55, Math.max(Lcur + 0.08, Lopt + 0.32));

      const toX = (nb) => pad.l + ((Math.log10(nb) - logMin) / (logMax - logMin)) * plotW;
      const toY = (lv) => pad.t + (1 - (lv - yMinVal) / (yMaxVal - yMinVal)) * plotH;

      const optX = toX(NoptB);
      // Shaded zones: left = Over-trained (Inference-friendly), right = Under-trained
      ctx.fillStyle = p.tealSoft;
      ctx.fillRect(pad.l, pad.t, Math.max(0, optX - pad.l), plotH);
      ctx.fillStyle = p.coralSoft;
      ctx.fillRect(optX, pad.t, Math.max(0, pad.l + plotW - optX), plotH);

      ctx.font = "600 11px var(--font-sans), sans-serif";
      ctx.fillStyle = p.teal;
      ctx.textAlign = "left";
      ctx.fillText("过训区 (D >> 20N)：小模型推理便宜", pad.l + 10, pad.t + 18);
      ctx.fillStyle = p.coral;
      ctx.textAlign = "right";
      ctx.fillText("欠训区 (D < 20N)：训推双亏", pad.l + plotW - 10, pad.t + 18);

      // Grid lines
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      const xTicks = [0.3, 0.5, 1, 2, 5, 10, 20, 50, 100, 200];
      ctx.font = "11px JetBrains Mono, monospace";
      ctx.fillStyle = p.inkMuted;
      xTicks.forEach((v) => {
        const x = toX(v);
        if (x < pad.l + 6 || x > pad.l + plotW - 6) return;
        ctx.beginPath();
        ctx.moveTo(x, pad.t);
        ctx.lineTo(x, pad.t + plotH);
        ctx.stroke();
        ctx.textAlign = "center";
        ctx.fillText(`${v}B`, x, pad.t + plotH + 17);
      });

      const ySteps = 5;
      for (let i = 0; i <= ySteps; i++) {
        const lv = yMinVal + (i / ySteps) * (yMaxVal - yMinVal);
        const y = toY(lv);
        ctx.beginPath();
        ctx.moveTo(pad.l, y);
        ctx.lineTo(pad.l + plotW, y);
        ctx.stroke();
        ctx.textAlign = "right";
        ctx.fillText(lv.toFixed(2), pad.l - 8, y + 4);
      }

      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.4;
      ctx.strokeRect(pad.l, pad.t, plotW, plotH);

      // Axis labels
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 12px var(--font-sans), sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("固定算力 C = 6ND 下的模型参数量 N (Billions, 对数轴)", pad.l + plotW / 2, h - 10);

      ctx.save();
      ctx.translate(18, pad.t + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillText("预测验证集交叉熵 Loss L(N, D)", 0, 0);
      ctx.restore();

      // Clip & plot iso-compute Loss curve
      ctx.save();
      ctx.beginPath();
      ctx.rect(pad.l, pad.t, plotW, plotH);
      ctx.clip();

      ctx.strokeStyle = p.blue;
      ctx.lineWidth = 2.8;
      ctx.beginPath();
      pts.forEach((pt, idx) => {
        const x = toX(pt.nb);
        const y = toY(pt.lv);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();

      // Vertical dashed Chinchilla optimum line
      const optY = toY(Lopt);
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = p.amber;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(optX, optY);
      ctx.lineTo(optX, pad.t + plotH);
      ctx.stroke();
      ctx.restore();

      // Chinchilla Optimum Marker
      ctx.fillStyle = p.amber;
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(optX, optY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = "700 11px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = p.amber;
      ctx.fillText(`Chinchilla N*=${NoptB.toFixed(1)}B (${(Dopt / Nopt).toFixed(0)}N)`, Math.min(pad.l + plotW - 90, Math.max(pad.l + 90, optX)), optY + 20);

      // Llama-3 style over-training reference marker (D = 200N), label placed BELOW curve so user pill above never collides
      const nLlamaB = Math.sqrt(C / (6 * 200)) / 1e9;
      if (nLlamaB >= Math.pow(10, logMin) && nLlamaB <= Math.pow(10, logMax)) {
        const lLlama = lossAt(nLlamaB * 1e9, 200 * nLlamaB * 1e9);
        const lx = toX(nLlamaB), ly = toY(lLlama);
        if (ly >= pad.t + 10 && ly <= pad.t + plotH - 6) {
          ctx.fillStyle = p.teal;
          ctx.strokeStyle = p.bg;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.arc(lx, ly, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.font = "600 10.5px var(--font-sans), sans-serif";
          ctx.textAlign = "center";
          ctx.fillText(`200N 过训 (${nLlamaB.toFixed(1)}B)`, Math.max(pad.l + 56, lx), Math.min(pad.t + plotH - 8, ly + 20));
        }
      }

      // User selected N dot (clamped visually to plot)
      const clampedNB = Math.max(Math.pow(10, logMin), Math.min(Math.pow(10, logMax), NB));
      const ux = toX(clampedNB);
      const uy = Math.max(pad.t + 8, Math.min(pad.t + plotH - 8, toY(Lcur)));
      ctx.fillStyle = p.blueSoft;
      ctx.beginPath();
      ctx.arc(ux, uy, 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = p.blue;
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(ux, uy, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      const tag = `当前 N=${NB >= 10 ? NB.toFixed(1) : NB.toFixed(2)}B · L=${Lcur.toFixed(3)}`;
      ctx.font = "700 11.5px JetBrains Mono, monospace";
      const tw = ctx.measureText(tag).width;
      const tx = Math.max(pad.l + tw / 2 + 6, Math.min(pad.l + plotW - tw / 2 - 6, ux));
      const ty = Math.max(pad.t + 36, uy - 16);
      window.Viz.roundRect(ctx, tx - tw / 2 - 5, ty - 12, tw + 10, 18, 4);
      ctx.fillStyle = p.dark ? "rgba(22,28,39,0.9)" : "rgba(255,255,255,0.92)";
      ctx.fill();
      ctx.fillStyle = p.blue;
      ctx.textAlign = "center";
      ctx.fillText(tag, tx, ty + 1);
    }

    btnChin.addEventListener("click", () => {
      const C = currentDays() * FLOPS_PER_H100_DAY;
      setNBillions(optForCompute(C).Nopt / 1e9);
      render();
    });
    btnLlama.addEventListener("click", () => {
      const C = currentDays() * FLOPS_PER_H100_DAY;
      setNBillions(Math.sqrt(C / (6 * 200)) / 1e9);
      render();
    });
    btnUltra.addEventListener("click", () => {
      const C = currentDays() * FLOPS_PER_H100_DAY;
      setNBillions(Math.sqrt(C / (6 * 1000)) / 1e9);
      render();
    });

    daysInput.addEventListener("input", render);
    nInput.addEventListener("input", render);
    window.Viz.onThemeChange(render);
    render();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMemCalculator();
    initScalingPlanner();
  });
})();
