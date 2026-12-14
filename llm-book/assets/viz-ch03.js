/* ==========================================================================
   Chapter 3 Interactive Visualizations
   3A (#viz-softmax):  Softmax Temperature & Cross-Entropy Explorer
   3B (#viz-gradflow): Deep Network Gradient Flow Simulator (Plain vs Residual+Pre-RMSNorm)
   ========================================================================== */
(function () {
  /* ========================================================================
     Viz 3A: Softmax Temperature & Cross-Entropy Explorer
     ======================================================================== */
  function initSoftmaxViz() {
    const root = document.getElementById("viz-softmax");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("canvas");
    const slTemp = root.querySelector("[data-sm='temp']");
    const valTemp = root.querySelector("[data-sm-val='temp']");
    const shiftChk = root.querySelector("[data-sm='shift1000']");
    const targetBtns = root.querySelectorAll("[data-sm-target]");
    const presetBtns = root.querySelectorAll("[data-sm-preset]");
    const logitSliders = root.querySelectorAll("[data-sm-logit]");
    const logitVals = root.querySelectorAll("[data-sm-logit-val]");

    const mLoss = root.querySelector("[data-m='loss']");
    const mPpl = root.querySelector("[data-m='ppl']");
    const mEnt = root.querySelector("[data-m='ent']");
    const mShift = root.querySelector("[data-m='shift']");
    const detailEl = root.querySelector("[data-m='detail']");

    const TOKENS = ["the", "cat", "sat", "matrix", "kernel"];
    let logits = [2.4, 3.6, 1.2, 0.5, -0.4];
    let targetIdx = 1; // "cat"
    let barRects = [];

    function syncSliders() {
      logitSliders.forEach((sl, i) => {
        sl.value = logits[i].toFixed(1);
        if (logitVals[i]) logitVals[i].textContent = logits[i].toFixed(1);
      });
      targetBtns.forEach((btn) => {
        btn.classList.toggle("active", parseInt(btn.dataset.smTarget, 10) === targetIdx);
      });
    }

    function compute() {
      const tau = parseFloat(slTemp.value);
      const offset = shiftChk && shiftChk.checked ? 1000.0 : 0.0;
      const raw = logits.map((z) => z + offset);
      const scaled = raw.map((z) => z / tau);
      const m = Math.max(...scaled);
      const shifted = scaled.map((s) => s - m); // all <= 0
      const exps = shifted.map((s) => Math.exp(s));
      const sumExp = exps.reduce((a, b) => a + b, 0);
      const probs = exps.map((e) => e / sumExp);
      const logSumExp = Math.log(sumExp);
      const logProbs = shifted.map((s) => s - logSumExp);
      const ceLoss = -logProbs[targetIdx];
      const ppl = Math.exp(ceLoss);
      const entropy = -probs.reduce((acc, pr, idx) => acc + (pr > 1e-12 ? pr * logProbs[idx] : 0), 0);
      const grads = probs.map((pr, idx) => pr - (idx === targetIdx ? 1.0 : 0.0));
      return { tau, offset, raw, scaled, m, shifted, probs, logProbs, ceLoss, ppl, entropy, grads };
    }

    function render() {
      const p = window.Viz.palette();
      const st = compute();
      valTemp.textContent = st.tau.toFixed(2);

      const W = 760, H = 282;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      const padL = 48, padR = 22, padT = 36, padB = 74;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      // Grid lines 0%, 25%, 50%, 75%, 100%
      [0, 0.25, 0.5, 0.75, 1.0].forEach((frac) => {
        const y = padT + (1 - frac) * plotH;
        ctx.strokeStyle = frac === 0 ? p.border : p.grid;
        ctx.lineWidth = frac === 0 ? 1.4 : 1;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + plotW, y);
        ctx.stroke();

        ctx.fillStyle = p.inkMuted;
        ctx.font = "500 10.5px var(--font-mono, monospace)";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`${Math.round(frac * 100)}%`, padL - 8, y);
      });

      // Header hint
      ctx.fillStyle = p.inkMuted;
      ctx.font = "500 11.5px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("Softmax 概率分布 p_i（点击任意柱子设为真实目标 Token y）", padL, 20);

      const n = TOKENS.length;
      const slotW = plotW / n;
      const barW = Math.min(78, slotW * 0.56);
      barRects = [];

      TOKENS.forEach((tok, i) => {
        const cx = padL + slotW * (i + 0.5);
        const bx = cx - barW / 2;
        const bh = Math.max(2, st.probs[i] * plotH);
        const by = padT + plotH - bh;
        const isTarget = i === targetIdx;

        barRects.push({ i, x: bx - 10, y: padT, w: barW + 20, h: plotH + 46 });

        // Soft background column hover/target highlight
        if (isTarget) {
          window.Viz.roundRect(ctx, bx - 10, padT - 4, barW + 20, plotH + 4, 8);
          ctx.fillStyle = p.tealSoft;
          ctx.fill();
        }

        // Bar
        window.Viz.roundRect(ctx, bx, by, barW, bh, 6);
        ctx.fillStyle = isTarget ? p.teal : p.blue;
        ctx.globalAlpha = isTarget ? 0.95 : 0.78;
        ctx.fill();
        ctx.globalAlpha = 1;

        // Percentage above bar
        ctx.fillStyle = isTarget ? p.teal : p.ink;
        ctx.font = "700 12.5px var(--font-mono, monospace)";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(`${(st.probs[i] * 100).toFixed(1)}%`, cx, by - 6);

        // Token name below x-axis
        ctx.fillStyle = isTarget ? p.teal : p.ink;
        ctx.font = (isTarget ? "700" : "600") + " 13px var(--font-mono, monospace)";
        ctx.textBaseline = "top";
        ctx.fillText(isTarget ? `★ "${tok}"` : `"${tok}"`, cx, padT + plotH + 8);

        // Shifted logit readout
        ctx.fillStyle = p.inkMuted;
        ctx.font = "500 10.5px var(--font-mono, monospace)";
        ctx.fillText(`z/τ−m = ${st.shifted[i].toFixed(2)}`, cx, padT + plotH + 28);

        // Gradient readout dL/dz = p_i - 1_{i=y}
        const g = st.grads[i];
        ctx.fillStyle = isTarget ? p.teal : p.coral;
        ctx.font = "700 10.5px var(--font-mono, monospace)";
        ctx.fillText(`∂L/∂z = ${g >= 0 ? "+" : ""}${g.toFixed(2)}`, cx, padT + plotH + 46);
      });

      // Metrics
      if (mLoss) mLoss.textContent = st.ceLoss.toFixed(4);
      if (mPpl) mPpl.textContent = st.ppl < 1000 ? st.ppl.toFixed(2) : st.ppl.toExponential(2);
      if (mEnt) mEnt.textContent = `${st.entropy.toFixed(3)} nats`;
      if (mShift) {
        mShift.textContent = `m = ${st.m.toFixed(1)}`;
        mShift.className = "viz-metric-value " + (st.offset > 0 ? "teal" : "accent");
      }
      if (detailEl) {
        const naiveDanger = st.offset > 0
          ? `<span style="color:var(--coral);font-weight:650;">朴素 exp(${st.scaled[targetIdx].toFixed(0)}) 会直接溢出为 Inf → NaN！</span>减去最大值 m = ${st.m.toFixed(1)} 后，所有指数输入恒 ≤ 0，结果精确不变。`
          : `目标 Token <code>"${TOKENS[targetIdx]}"</code> 概率 p(y) = <strong>${(st.probs[targetIdx] * 100).toFixed(1)}%</strong>；Softmax+CE 反向梯度极其优雅：<code>∂L/∂z = p − one_hot(y)</code>（目标被推高，其余被压低）。`;
        detailEl.innerHTML = naiveDanger;
      }
    }

    logitSliders.forEach((sl, i) => {
      sl.addEventListener("input", () => {
        logits[i] = parseFloat(sl.value);
        if (logitVals[i]) logitVals[i].textContent = logits[i].toFixed(1);
        render();
      });
    });

    slTemp?.addEventListener("input", render);
    shiftChk?.addEventListener("change", render);

    targetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        targetIdx = parseInt(btn.dataset.smTarget, 10);
        syncSliders();
        render();
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.smPreset;
        if (mode === "default") {
          logits = [2.4, 3.6, 1.2, 0.5, -0.4];
          slTemp.value = "1.00";
          if (shiftChk) shiftChk.checked = false;
        } else if (mode === "sharp") {
          slTemp.value = "0.30";
        } else if (mode === "flat") {
          slTemp.value = "2.50";
        } else if (mode === "overflow") {
          if (shiftChk) shiftChk.checked = true;
          slTemp.value = "1.00";
        }
        syncSliders();
        render();
      });
    });

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * 760;
      const py = ((e.clientY - rect.top) / rect.height) * 282;
      for (const br of barRects) {
        if (px >= br.x && px <= br.x + br.w && py >= br.y && py <= br.y + br.h) {
          targetIdx = br.i;
          syncSliders();
          render();
          break;
        }
      }
    });
    canvas.style.cursor = "pointer";

    syncSliders();
    render();
    window.Viz.onThemeChange(render);
  }

  /* ========================================================================
     Viz 3B: Deep Network Gradient Flow Simulator
     Real seeded matrix backward Jacobian across L in [4, 64] layers
     Comparing Plain MLP vs Residual + Pre-RMSNorm
     ======================================================================== */
  function initGradFlowViz() {
    const root = document.getElementById("viz-gradflow");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("canvas");
    const slDepth = root.querySelector("[data-gf='depth']");
    const slSigma = root.querySelector("[data-gf='sigma']");
    const valDepth = root.querySelector("[data-gf-val='depth']");
    const valSigma = root.querySelector("[data-gf-val='sigma']");
    const presetBtns = root.querySelectorAll("[data-gf-preset]");

    const mDepth = root.querySelector("[data-m='depth']");
    const mSigma = root.querySelector("[data-m='sigma']");
    const mPlain = root.querySelector("[data-m='plain']");
    const mRes = root.querySelector("[data-m='res']");

    // Deterministic seeded PRNG + pre-generated 64 weight matrices (width D=32)
    function mulberry32(a) {
      return function () {
        a |= 0; a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };
    }
    function randn(rng) {
      const u1 = Math.max(1e-12, rng());
      const u2 = rng();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    }

    const MAX_L = 64;
    const D = 32;
    const rng = mulberry32(1337);
    const Ws = [];
    for (let l = 0; l < MAX_L; l++) {
      const W = new Float64Array(D * D);
      for (let i = 0; i < D * D; i++) W[i] = randn(rng);
      Ws.push(W);
    }
    const x0 = new Float64Array(D);
    const v0 = new Float64Array(D);
    let vn = 0;
    for (let i = 0; i < D; i++) {
      x0[i] = randn(rng);
      v0[i] = randn(rng);
      vn += v0[i] * v0[i];
    }
    vn = Math.sqrt(vn);
    for (let i = 0; i < D; i++) v0[i] /= vn;

    function silu(x) {
      if (x > 30) return x;
      if (x < -30) return 0;
      return x / (1 + Math.exp(-x));
    }
    function dsilu(x) {
      if (x > 30) return 1;
      if (x < -30) return 0;
      const s = 1 / (1 + Math.exp(-x));
      return s * (1 + x * (1 - s));
    }

    function simulate(L, sigma) {
      // Scale factor normalized so sigma corresponds to a D=128 layer (critical sigma ~ 0.145)
      const scale = sigma * Math.sqrt(128 / D);

      // 1. Plain MLP forward & backward
      const zPlain = [];
      let h = Float64Array.from(x0);
      for (let l = 0; l < L; l++) {
        const W = Ws[l];
        const z = new Float64Array(D);
        const hn = new Float64Array(D);
        for (let i = 0; i < D; i++) {
          let s = 0;
          for (let j = 0; j < D; j++) s += W[i * D + j] * scale * h[j];
          z[i] = Math.max(-1e6, Math.min(1e6, s));
          hn[i] = silu(z[i]);
        }
        zPlain.push(z);
        h = hn;
      }

      const plainNorms = new Array(L);
      let g = Float64Array.from(v0);
      for (let l = L - 1; l >= 0; l--) {
        let n2 = 0;
        for (let i = 0; i < D; i++) n2 += g[i] * g[i];
        const norm = Math.sqrt(n2);
        plainNorms[l] = Number.isFinite(norm) ? norm : 1e30;
        const W = Ws[l], z = zPlain[l];
        const gPrev = new Float64Array(D);
        if (norm < 1e25 && norm > 1e-35) {
          for (let j = 0; j < D; j++) {
            let s = 0;
            for (let i = 0; i < D; i++) s += W[i * D + j] * scale * (g[i] * dsilu(z[i]));
            gPrev[j] = s;
          }
        } else {
          for (let j = 0; j < D; j++) gPrev[j] = norm >= 1e25 ? 1e30 : 0;
        }
        g = gPrev;
      }

      // 2. Residual + Pre-RMSNorm: h_{l+1} = h_l + (1/sqrt(L)) * silu(W_l @ RMSNorm(h_l))
      const alpha = 1 / Math.sqrt(L);
      const hCache = [], rCache = [], zRes = [];
      h = Float64Array.from(x0);
      for (let l = 0; l < L; l++) {
        hCache.push(h);
        let ms = 0;
        for (let i = 0; i < D; i++) ms += h[i] * h[i];
        const invRms = 1 / Math.sqrt(ms / D + 1e-6);
        rCache.push(invRms);
        const u = new Float64Array(D);
        for (let i = 0; i < D; i++) u[i] = h[i] * invRms;
        const W = Ws[l], z = new Float64Array(D), hn = new Float64Array(D);
        for (let i = 0; i < D; i++) {
          let s = 0;
          for (let j = 0; j < D; j++) s += W[i * D + j] * scale * u[j];
          z[i] = s;
          hn[i] = h[i] + alpha * silu(s);
        }
        zRes.push(z);
        h = hn;
      }

      const resNorms = new Array(L);
      g = Float64Array.from(v0);
      for (let l = L - 1; l >= 0; l--) {
        let n2 = 0;
        for (let i = 0; i < D; i++) n2 += g[i] * g[i];
        resNorms[l] = Math.sqrt(n2);
        const W = Ws[l], z = zRes[l], hl = hCache[l], invRms = rCache[l];
        const du = new Float64Array(D);
        for (let j = 0; j < D; j++) {
          let s = 0;
          for (let i = 0; i < D; i++) s += W[i * D + j] * scale * (alpha * g[i] * dsilu(z[i]));
          du[j] = s;
        }
        let dot = 0;
        for (let i = 0; i < D; i++) dot += du[i] * hl[i];
        const coeff = ((invRms * invRms * invRms) / D) * dot;
        const gPrev = new Float64Array(D);
        for (let i = 0; i < D; i++) {
          gPrev[i] = g[i] + invRms * du[i] - coeff * hl[i];
        }
        g = gPrev;
      }

      return { plainNorms, resNorms };
    }

    function fmtRatio(v) {
      if (!Number.isFinite(v) || v > 1e20) return "💥 >1e20 (溢出)";
      if (v < 1e-20) return "💀 <1e-20 (归零)";
      if (v >= 0.01 && v < 100) return v.toFixed(2) + "×";
      return v.toExponential(2) + "×";
    }

    function render() {
      const p = window.Viz.palette();
      const L = parseInt(slDepth.value, 10);
      const sigma = parseFloat(slSigma.value);
      valDepth.textContent = `${L} 层`;
      valSigma.textContent = sigma.toFixed(3);

      const { plainNorms, resNorms } = simulate(L, sigma);

      const W = 760, H = 310;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // Shared log10 Y-axis range: [-12, +10]
      const LOG_MIN = -12, LOG_MAX = 10;
      const padT = 40, padB = 40;
      const plotH = H - padT - padB;
      const mapY = (norm) => {
        const lg = norm <= 1e-12 ? LOG_MIN : Math.max(LOG_MIN, Math.min(LOG_MAX, Math.log10(norm)));
        return padT + ((LOG_MAX - lg) / (LOG_MAX - LOG_MIN)) * plotH;
      };

      const panels = [
        { title: "Plain MLP（无残差、无归一化）", norms: plainNorms, x0: 54, w: 322, color: p.coral, tag: "指数衰减或爆炸" },
        { title: "Residual + Pre-RMSNorm（现代 LLM）", norms: resNorms, x0: 420, w: 322, color: p.teal, tag: "恒等高速公路 ~O(1)" }
      ];

      panels.forEach((pan) => {
        // Panel frame
        window.Viz.roundRect(ctx, pan.x0, padT, pan.w, plotH, 8);
        ctx.fillStyle = p.surface;
        ctx.fill();

        ctx.save();
        window.Viz.roundRect(ctx, pan.x0, padT, pan.w, plotH, 8);
        ctx.clip();

        // Danger zones: > 10^5 (explosion) and < 10^-6 (vanishing)
        const yExp = mapY(1e5);
        const yVan = mapY(1e-6);
        ctx.fillStyle = p.coralSoft;
        ctx.fillRect(pan.x0, padT, pan.w, yExp - padT);
        ctx.fillRect(pan.x0, yVan, pan.w, padT + plotH - yVan);

        // Healthy O(1) green band [0.1, 10]
        const yHi = mapY(10);
        const yLo = mapY(0.1);
        ctx.fillStyle = p.tealSoft;
        ctx.fillRect(pan.x0, yHi, pan.w, yLo - yHi);

        // Horizontal log ticks
        [-10, -6, -3, 0, 3, 6, 9].forEach((e) => {
          const y = mapY(Math.pow(10, e));
          ctx.strokeStyle = e === 0 ? p.teal : p.grid;
          ctx.lineWidth = e === 0 ? 1.4 : 1;
          if (e === 0) ctx.setLineDash([4, 3]);
          ctx.beginPath();
          ctx.moveTo(pan.x0, y);
          ctx.lineTo(pan.x0 + pan.w, y);
          ctx.stroke();
          ctx.setLineDash([]);
        });

        // Zone labels inside panel
        ctx.font = "600 10px var(--font-sans, Inter, sans-serif)";
        ctx.textAlign = "right";
        ctx.textBaseline = "top";
        ctx.fillStyle = p.coral;
        ctx.fillText("梯度爆炸区 (>10⁵)", pan.x0 + pan.w - 8, padT + 4);
        ctx.textBaseline = "bottom";
        ctx.fillText("梯度消失区 (<10⁻⁶)", pan.x0 + pan.w - 8, padT + plotH - 4);
        ctx.fillStyle = p.teal;
        ctx.textBaseline = "middle";
        ctx.fillText("健康梯度带 ~O(1)", pan.x0 + pan.w - 8, mapY(1) - 10);

        // Curve from Layer 1 (left) to Layer L (right)
        const mapX = (idx) => pan.x0 + 12 + (idx / Math.max(1, L - 1)) * (pan.w - 24);
        ctx.strokeStyle = pan.color;
        ctx.lineWidth = 2.6;
        ctx.lineJoin = "round";
        ctx.beginPath();
        pan.norms.forEach((val, idx) => {
          const px = mapX(idx);
          const py = mapY(val);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();

        // Highlight Layer 1 (bottom) and Layer L (top) endpoints
        [0, L - 1].forEach((idx) => {
          const px = mapX(idx);
          const py = mapY(pan.norms[idx]);
          ctx.beginPath();
          ctx.arc(px, py, 4.8, 0, Math.PI * 2);
          ctx.fillStyle = pan.color;
          ctx.fill();
          ctx.strokeStyle = p.surface;
          ctx.lineWidth = 1.6;
          ctx.stroke();
        });

        ctx.restore();

        // Border
        window.Viz.roundRect(ctx, pan.x0, padT, pan.w, plotH, 8);
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // Panel title
        ctx.fillStyle = p.ink;
        ctx.font = "700 12.5px var(--font-sans, Inter, sans-serif)";
        ctx.textAlign = "left";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(pan.title, pan.x0 + 2, 24);

        // Y-axis tick labels
        [-10, -6, 0, 6].forEach((e) => {
          const y = mapY(Math.pow(10, e));
          ctx.fillStyle = e === 0 ? p.teal : p.inkMuted;
          ctx.font = "500 10px var(--font-mono, monospace)";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`10^${e}`, pan.x0 - 6, y);
        });

        // X-axis labels (Layer 1 -> Layer L, noting backward goes right -> left)
        ctx.fillStyle = p.inkMuted;
        ctx.font = "500 10.5px var(--font-mono, monospace)";
        ctx.textBaseline = "top";
        ctx.textAlign = "left";
        ctx.fillText("L1 (输入侧)", pan.x0 + 6, padT + plotH + 8);
        ctx.textAlign = "center";
        ctx.fillText(`← 反向传播方向 (共 ${L} 层)`, pan.x0 + pan.w / 2, padT + plotH + 8);
        ctx.textAlign = "right";
        ctx.fillText(`L${L} (Loss 侧)`, pan.x0 + pan.w - 6, padT + plotH + 8);
      });

      const plainRatio = plainNorms[0] / Math.max(plainNorms[L - 1], 1e-30);
      const resRatio = resNorms[0] / Math.max(resNorms[L - 1], 1e-30);

      if (mDepth) mDepth.textContent = `${L} 层`;
      if (mSigma) mSigma.textContent = sigma.toFixed(3);
      if (mPlain) {
        mPlain.textContent = fmtRatio(plainRatio);
        mPlain.className = "viz-metric-value " + (plainRatio < 0.05 || plainRatio > 20 ? "coral" : "accent");
      }
      if (mRes) {
        mRes.textContent = fmtRatio(resRatio);
        mRes.className = "viz-metric-value teal";
      }
    }

    slDepth?.addEventListener("input", render);
    slSigma?.addEventListener("input", render);

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.gfPreset;
        if (mode === "vanish") { slDepth.value = "32"; slSigma.value = "0.080"; }
        else if (mode === "explode") { slDepth.value = "32"; slSigma.value = "0.180"; }
        else if (mode === "deep64") { slDepth.value = "64"; slSigma.value = "0.095"; }
        render();
      });
    });

    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initSoftmaxViz();
    initGradFlowViz();
  });
})();
