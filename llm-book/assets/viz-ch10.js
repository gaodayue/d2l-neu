/* ==========================================================================
   Chapter 10 Interactive Visualizations
   - Viz 10A (#viz-lora): LoRA Low-Rank Decomposition & Memory Explorer
   - Viz 10B (#viz-dpo):  DPO Implicit Reward Margin & Gradient Weight Playground
   ========================================================================== */
(function () {
  /* ── Viz 10A: LoRA Low-Rank Decomposition Explorer ────────── */
  function initLoRAViz() {
    const root = document.getElementById("viz-lora");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("lora-canvas");
    const rSlider = document.getElementById("lora-r-slider");
    const rVal = document.getElementById("lora-r-val");
    const dButtons = root.querySelectorAll("[data-lora-d]");
    const mergeToggle = document.getElementById("lora-merge-btn");

    const mTrainable = document.getElementById("lora-m-trainable");
    const mCompress = document.getElementById("lora-m-compress");
    const mOptSave = document.getElementById("lora-m-optsave");
    const mOverhead = document.getElementById("lora-m-overhead");

    let d = 4096;
    let r = 16;
    let merged = false;

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 290);

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      // Compute exact per-layer (d x d) metrics
      const baseParams = d * d;
      const loraParams = 2 * r * d;
      const trainablePct = (100 * loraParams) / baseParams;
      const compRatio = baseParams / loraParams;

      // AdamW FP32 optimizer states (m, v, fp32 master = 12 bytes / trainable param)
      const optFullBytes = baseParams * 12;
      const optLoraBytes = loraParams * 12;
      const optSavePct = 100 * (1 - optLoraBytes / optFullBytes);

      // Total static training memory per matrix: BF16 weights (2B) + Grads (2B) + AdamW (12B)
      const fullMemMB = (baseParams * 16) / (1024 * 1024);
      const loraMemMB = (baseParams * 2 + loraParams * 16) / (1024 * 1024);

      if (mTrainable) mTrainable.textContent = `${window.Viz.fmtNum(loraParams, 1)} (${trainablePct.toFixed(2)}%)`;
      if (mCompress) mCompress.textContent = `${compRatio.toFixed(1)}×`;
      if (mOptSave) mOptSave.textContent = `${optSavePct.toFixed(2)}%`;
      if (mOverhead) mOverhead.textContent = merged ? "0 FLOPs (已合并)" : `+${(200 * r / d).toFixed(2)}% (未合并)`;

      // ── Left Diagram: Matrix Geometry & Bypass Path ────────
      const titleY = 24;
      ctx.fillStyle = p.ink;
      ctx.font = "700 13px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText(
        merged ? `部署态 (Merged): W' = W₀ + (α/r)·B·A  [单一 GEMM]` : `训练态 (Unmerged): y = xW₀ᵀ + (α/r)·(xAᵀ)Bᵀ`,
        18,
        titleY
      );

      // Input box x
      const inX = 18, inY = 128, inW = 48, inH = 54;
      window.Viz.roundRect(ctx, inX, inY, inW, inH, 7);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.fillStyle = p.ink;
      ctx.font = "700 13px var(--font-mono)";
      ctx.textAlign = "center";
      ctx.fillText("x", inX + inW / 2, inY + 24);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10.5px var(--font-mono)";
      ctx.fillText(`1×${d}`, inX + inW / 2, inY + 41);

      // Frozen W0 square (scaled mildly with d)
      const dScale = { 1024: 112, 2048: 124, 4096: 136, 8192: 148 }[d] || 136;
      const w0X = 110, w0Y = 155 - dScale / 2;
      window.Viz.roundRect(ctx, w0X, w0Y, dScale, dScale, 9);
      ctx.fillStyle = merged ? p.tealSoft : p.blueSoft;
      ctx.fill();
      ctx.strokeStyle = merged ? p.teal : p.blue;
      ctx.lineWidth = 2;
      ctx.stroke();

      // Arrow x -> W0
      window.Viz.drawArrow(ctx, inX + inW + 2, inY + inH / 2, w0X - 4, 155, p.inkSec, 1.8, 7);

      ctx.fillStyle = merged ? p.teal : p.blue;
      ctx.font = "700 15px var(--font-mono)";
      ctx.textAlign = "center";
      ctx.fillText(merged ? "W₀ + ΔW" : "W₀", w0X + dScale / 2, 155 - 14);
      ctx.fillStyle = p.ink;
      ctx.font = "600 11.5px var(--font-mono)";
      ctx.fillText(`${d} × ${d}`, w0X + dScale / 2, 155 + 6);
      ctx.fillStyle = p.inkSec;
      ctx.font = "11px var(--font-sans)";
      ctx.fillText(merged ? "已折叠 · 零延迟开销" : "🔒 冻结 (BF16)", w0X + dScale / 2, 155 + 24);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10.5px var(--font-mono)";
      ctx.fillText(`${window.Viz.fmtNum(baseParams, 2)} params`, w0X + dScale / 2, 155 + 42);

      // LoRA Bypass Path (A & B thin rectangles)
      const thick = Math.max(12, Math.min(44, Math.round(10 + (r / 64) * 34)));
      const aX = 296, aW = 128, aH = thick, aY = 72;
      const bW = thick, bH = 112, bX = 296 + (aW - bW) / 2, bY = 152;

      if (!merged) {
        // Branch arrow from x to A
        ctx.save();
        ctx.strokeStyle = p.coral;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(inX + inW / 2, inY);
        ctx.lineTo(inX + inW / 2, aY + aH / 2);
        ctx.lineTo(aX - 6, aY + aH / 2);
        ctx.stroke();
        ctx.restore();
        window.Viz.drawArrow(ctx, aX - 14, aY + aH / 2, aX - 3, aY + aH / 2, p.coral, 1.6, 7);

        // Matrix A (r x d)
        window.Viz.roundRect(ctx, aX, aY, aW, aH, 6);
        ctx.fillStyle = p.coralSoft;
        ctx.fill();
        ctx.strokeStyle = p.coral;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.fillStyle = p.coral;
        ctx.font = "700 11.5px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.fillText(`A (${r}×${d})`, aX + aW / 2, aY - 6);
        ctx.fillStyle = p.ink;
        ctx.font = "10px var(--font-sans)";
        ctx.fillText("Kaiming 随机初始化", aX + aW / 2, aY + aH / 2 + 3.5);

        // Arrow A -> B (bottleneck r)
        window.Viz.drawArrow(ctx, aX + aW / 2, aY + aH + 2, bX + bW / 2, bY - 4, p.coral, 1.7, 7);
        ctx.fillStyle = p.coral;
        ctx.font = "700 10.5px var(--font-mono)";
        ctx.textAlign = "left";
        ctx.fillText(`rank r=${r}`, aX + aW / 2 + 8, (aY + aH + bY) / 2 + 4);

        // Matrix B (d x r)
        window.Viz.roundRect(ctx, bX, bY, bW, bH, 6);
        ctx.fillStyle = p.amberSoft;
        ctx.fill();
        ctx.strokeStyle = p.amber;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.fillStyle = p.amber;
        ctx.font = "700 11.5px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.fillText(`B (${d}×${r})`, bX + bW / 2, bY + bH + 15);
        ctx.fillStyle = p.inkSec;
        ctx.font = "10px var(--font-mono)";
        ctx.fillText("B=0 初始", bX + bW / 2, bY + bH + 28);

        // Sum node (+)
        const sumX = 468, sumY = 155;
        window.Viz.drawArrow(ctx, w0X + dScale + 2, 155, sumX - 18, sumY, p.blue, 1.8, 7);
        window.Viz.drawArrow(ctx, bX + bW + 3, bY + bH / 2, sumX - 15, sumY + 10, p.amber, 1.7, 7);

        ctx.beginPath();
        ctx.arc(sumX, sumY, 15, 0, Math.PI * 2);
        ctx.fillStyle = p.surface;
        ctx.fill();
        ctx.strokeStyle = p.ink;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.fillStyle = p.ink;
        ctx.font = "700 16px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.fillText("+", sumX, sumY + 5.5);

        ctx.fillStyle = p.inkMuted;
        ctx.font = "10.5px var(--font-mono)";
        ctx.fillText("× α/r", sumX - 18, sumY + 34);
      } else {
        // Merged indicator arrow directly to output
        const sumX = 445, sumY = 155;
        window.Viz.drawArrow(ctx, w0X + dScale + 4, 155, sumX, sumY, p.teal, 2.2, 8);
        window.Viz.roundRect(ctx, 290, 96, 146, 46, 8);
        ctx.fillStyle = p.bgSubtle;
        ctx.fill();
        ctx.strokeStyle = p.teal;
        ctx.setLineDash([4, 3]);
        ctx.lineWidth = 1.4;
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = p.teal;
        ctx.font = "700 11.5px var(--font-sans)";
        ctx.textAlign = "center";
        ctx.fillText("旁路 B·A 已离线合并", 363, 116);
        ctx.fillStyle = p.inkSec;
        ctx.font = "10.5px var(--font-mono)";
        ctx.fillText("推理路径 = 标准 Linear", 363, 132);
      }

      // ── Right Panel: Training Memory Breakdown Bar Chart ───
      const panelX = 510, panelY = 44, panelW = 232, panelH = 224;
      window.Viz.roundRect(ctx, panelX, panelY, panelW, panelH, 10);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText("单层训练显存拆解 (Weights+AdamW)", panelX + 12, panelY + 22);

      const barX = panelX + 14;
      const maxBarW = panelW - 28;
      const barH = 26;

      // Bar 1: Full FT (16 bytes/param: 2B W + 2B Grad + 12B AdamW)
      const b1Y = panelY + 52;
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11px var(--font-sans)";
      ctx.fillText(`全量微调 Full FT: ${fullMemMB.toFixed(1)} MiB`, barX, b1Y - 6);

      const wFrac = 2 / 16, gFrac = 2 / 16, oFrac = 12 / 16;
      ctx.fillStyle = p.blue;
      ctx.fillRect(barX, b1Y, maxBarW * wFrac, barH);
      ctx.fillStyle = p.amber;
      ctx.fillRect(barX + maxBarW * wFrac, b1Y, maxBarW * gFrac, barH);
      ctx.fillStyle = p.coral;
      ctx.fillRect(barX + maxBarW * (wFrac + gFrac), b1Y, maxBarW * oFrac, barH);
      ctx.strokeStyle = p.border;
      ctx.strokeRect(barX, b1Y, maxBarW, barH);

      // Bar 2: LoRA (2B W0 + 16B * loraParams)
      const b2Y = panelY + 114;
      const saveTotalPct = 100 * (1 - loraMemMB / fullMemMB);
      ctx.fillStyle = p.inkSec;
      ctx.fillText(`LoRA (r=${r}): ${loraMemMB.toFixed(1)} MiB (省 ${saveTotalPct.toFixed(1)}%)`, barX, b2Y - 6);

      const loraBaseW = maxBarW * (2 / 16);
      const loraOptW = Math.max(3, maxBarW * ((loraParams * 16) / (baseParams * 16)));
      ctx.fillStyle = p.blue;
      ctx.fillRect(barX, b2Y, loraBaseW, barH);
      ctx.fillStyle = p.teal;
      ctx.fillRect(barX + loraBaseW, b2Y, loraOptW, barH);
      ctx.strokeStyle = p.border;
      ctx.strokeRect(barX, b2Y, maxBarW, barH);

      // Legend inside right panel
      const legY = panelY + 166;
      const legends = [
        { c: p.blue, t: "BF16 权重 (2B/p)" },
        { c: p.amber, t: "BF16 梯度 (2B/p)" },
        { c: p.coral, t: "Full AdamW 状态 (12B/p)" },
        { c: p.teal, t: "LoRA 适配+状态 (极小)" },
      ];
      ctx.font = "10.5px var(--font-sans)";
      legends.forEach((lg, idx) => {
        const lx = barX + (idx % 2) * 106;
        const ly = legY + Math.floor(idx / 2) * 22;
        ctx.fillStyle = lg.c;
        ctx.fillRect(lx, ly - 8, 10, 10);
        ctx.fillStyle = p.inkSec;
        ctx.fillText(lg.t, lx + 14, ly + 1);
      });
    }

    dButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        dButtons.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        d = parseInt(btn.dataset.loraD, 10);
        draw();
      });
    });

    rSlider.addEventListener("input", () => {
      r = parseInt(rSlider.value, 10);
      if (rVal) rVal.textContent = String(r);
      draw();
    });

    if (mergeToggle) {
      mergeToggle.addEventListener("click", () => {
        merged = !merged;
        mergeToggle.classList.toggle("primary", merged);
        mergeToggle.textContent = merged ? "✓ 已执行 merge_weights()（点击展开）" : "模拟 merge_weights() 零延迟合并";
        draw();
      });
    }

    draw();
    window.Viz.onThemeChange(draw);
  }

  /* ── Viz 10B: DPO Implicit Reward Margin Playground ───────── */
  function initDPOViz() {
    const root = document.getElementById("viz-dpo");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("dpo-canvas");
    const betaSlider = document.getElementById("dpo-beta");
    const dwSlider = document.getElementById("dpo-dw");
    const dlSlider = document.getElementById("dpo-dl");

    const betaVal = document.getElementById("dpo-beta-val");
    const dwVal = document.getElementById("dpo-dw-val");
    const dlVal = document.getElementById("dpo-dl-val");

    const mMargin = document.getElementById("dpo-m-margin");
    const mLoss = document.getElementById("dpo-m-loss");
    const mWeight = document.getElementById("dpo-m-weight");
    const mStatus = document.getElementById("dpo-m-status");

    let beta = 0.15;
    let dw = -2.0;
    let dl = 3.0;

    function sigmoid(x) {
      if (x >= 0) return 1 / (1 + Math.exp(-x));
      const ex = Math.exp(x);
      return ex / (1 + ex);
    }

    function softplus(x) {
      return x > 20 ? x : Math.log1p(Math.exp(x));
    }

    function drawPanel(ctx, p, box, uCur, yMin, yMax, fn, title, yLabel, lineColor, dotVal) {
      const { x, y, w, h } = box;
      const padL = 44, padR = 14, padT = 30, padB = 34;
      const pw = w - padL - padR;
      const ph = h - padT - padB;
      const uMin = -5, uMax = 5;

      const toX = (u) => x + padL + ((u - uMin) / (uMax - uMin)) * pw;
      const toY = (v) => y + padT + (1 - (v - yMin) / (yMax - yMin)) * ph;

      // Card panel background
      window.Viz.roundRect(ctx, x, y, w, h, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Title
      ctx.fillStyle = p.ink;
      ctx.font = "700 12.5px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText(title, x + 12, y + 20);

      // Shaded wrong-rank (u < 0) and right-rank (u > 0) regions
      const zeroX = toX(0);
      ctx.fillStyle = p.coralSoft;
      ctx.fillRect(x + padL, y + padT, zeroX - (x + padL), ph);
      ctx.fillStyle = p.tealSoft;
      ctx.fillRect(zeroX, y + padT, x + padL + pw - zeroX, ph);

      // Grid lines
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gy = y + padT + (i / 4) * ph;
        ctx.beginPath();
        ctx.moveTo(x + padL, gy);
        ctx.lineTo(x + padL + pw, gy);
        ctx.stroke();
        const v = yMax - (i / 4) * (yMax - yMin);
        ctx.fillStyle = p.inkMuted;
        ctx.font = "10.5px var(--font-mono)";
        ctx.textAlign = "right";
        ctx.fillText(v.toFixed(1), x + padL - 6, gy + 3.5);
      }

      // Vertical zero line (pi == pi_ref)
      ctx.save();
      ctx.strokeStyle = p.inkMuted;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(zeroX, y + padT);
      ctx.lineTo(zeroX, y + padT + ph);
      ctx.stroke();
      ctx.restore();

      // Region annotations
      ctx.font = "600 10px var(--font-sans)";
      ctx.textAlign = "center";
      ctx.fillStyle = p.coral;
      ctx.fillText("错排区 (u < 0)", (x + padL + zeroX) / 2, y + padT + 13);
      ctx.fillStyle = p.teal;
      ctx.fillText("正确区 (u > 0)", (zeroX + x + padL + pw) / 2, y + padT + 13);

      // Curve
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      const steps = 120;
      for (let i = 0; i <= steps; i++) {
        const u = uMin + (i / steps) * (uMax - uMin);
        const val = Math.max(yMin, Math.min(yMax, fn(u)));
        const px = toX(u);
        const py = toY(val);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Current point marker
      const uClamped = Math.max(uMin, Math.min(uMax, uCur));
      const vClamped = Math.max(yMin, Math.min(yMax, dotVal));
      const cx = toX(uClamped);
      const cy = toY(vClamped);

      ctx.save();
      ctx.strokeStyle = lineColor;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx, y + padT + ph);
      ctx.lineTo(cx, cy);
      ctx.lineTo(x + padL, cy);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(cx, cy, 6.5, 0, Math.PI * 2);
      ctx.fillStyle = lineColor;
      ctx.fill();
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.stroke();

      // X-axis ticks & label
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10.5px var(--font-mono)";
      ctx.textAlign = "center";
      [-4, -2, 0, 2, 4].forEach((tk) => {
        ctx.fillText(String(tk), toX(tk), y + padT + ph + 14);
      });
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 10.5px var(--font-sans)";
      ctx.fillText("隐式奖励边际 u = β(Δw − Δl)", x + padL + pw / 2, y + h - 6);

      // Y-axis title top-right badge
      ctx.fillStyle = lineColor;
      ctx.font = "700 10.5px var(--font-mono)";
      ctx.textAlign = "right";
      ctx.fillText(`${yLabel} = ${dotVal.toFixed(3)}`, x + w - 12, y + 20);
    }

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 290);

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const u = beta * (dw - dl);
      const loss = softplus(-u);
      const weight = sigmoid(-u);

      if (betaVal) betaVal.textContent = beta.toFixed(2);
      if (dwVal) dwVal.textContent = (dw >= 0 ? "+" : "") + dw.toFixed(1);
      if (dlVal) dlVal.textContent = (dl >= 0 ? "+" : "") + dl.toFixed(1);

      if (mMargin) {
        mMargin.textContent = (u >= 0 ? "+" : "") + u.toFixed(2);
        mMargin.className = "viz-metric-value " + (u < -0.05 ? "coral" : u > 0.05 ? "teal" : "accent");
      }
      if (mLoss) mLoss.textContent = loss.toFixed(4);
      if (mWeight) mWeight.textContent = `${(weight * 100).toFixed(1)}%`;
      if (mStatus) {
        if (u < -0.15) {
          mStatus.textContent = "错排 · 强梯度修正";
          mStatus.className = "viz-metric-value coral";
        } else if (u > 0.15) {
          mStatus.textContent = "对齐 · 梯度衰减";
          mStatus.className = "viz-metric-value teal";
        } else {
          mStatus.textContent = "边界 (ln 2 ≈ 0.693)";
          mStatus.className = "viz-metric-value accent";
        }
      }

      drawPanel(
        ctx,
        p,
        { x: 10, y: 12, w: 364, h: 266 },
        u,
        0,
        5.0,
        (x) => softplus(-x),
        "DPO 损失曲线: −log σ(u)",
        "Loss",
        p.coral,
        loss
      );

      drawPanel(
        ctx,
        p,
        { x: 386, y: 12, w: 364, h: 266 },
        u,
        0,
        1.0,
        (x) => sigmoid(-x),
        "梯度聚焦权重: σ(−u)",
        "Weight",
        p.blue,
        weight
      );
    }

    betaSlider.addEventListener("input", () => { beta = parseFloat(betaSlider.value); draw(); });
    dwSlider.addEventListener("input", () => { dw = parseFloat(dwSlider.value); draw(); });
    dlSlider.addEventListener("input", () => { dl = parseFloat(dlSlider.value); draw(); });

    root.querySelectorAll("[data-dpo-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = btn.dataset.dpoPreset;
        if (preset === "init") { beta = 0.15; dw = 0.0; dl = 0.0; }
        else if (preset === "wrong") { beta = 0.20; dw = -4.0; dl = 5.0; }
        else if (preset === "aligned") { beta = 0.20; dw = 6.0; dl = -5.0; }
        betaSlider.value = String(beta);
        dwSlider.value = String(dw);
        dlSlider.value = String(dl);
        draw();
      });
    });

    draw();
    window.Viz.onThemeChange(draw);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initLoRAViz();
    initDPOViz();
  });
})();
