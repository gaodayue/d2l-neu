/* ==========================================================================
   Chapter 5 Interactive Visualizations
   - Viz 5A (#viz-attention): Interactive Causal Self-Attention Heatmap & Soft-HashMap Inspector
   - Viz 5B (#viz-rope): RoPE 2D Rotation Explorer (Relative-Position Invariance)
   ========================================================================== */
(function () {
  /* ========================================================================
     Viz 5A: Causal Self-Attention Heatmap & Soft-HashMap Inspector
     ======================================================================== */
  function initAttentionViz() {
    const root = document.getElementById("viz-attention");
    if (!root || !window.Viz) return;

    const TOKENS = ["The", "kernel", "allocates", "a", "page", "for", "its", "cache"];
    const N = TOKENS.length;

    // Pedagogically structured raw scaled scores s_ij = q_i · k_j / sqrt(d_k)
    // Carefully engineered so each head exhibits a crisp, interpretable linguistic/systems pattern
    const HEADS = [
      {
        name: "Head 0: 语法主谓",
        desc: "动词与宾语（allocates / page / cache）回溯寻找主语 kernel 与核心动词 allocates。",
        scores: [
          [1.8, 0.4, 0.2, 0.1, 0.1, 0.0, 0.1, 0.1], // The
          [1.2, 2.2, 0.8, 0.1, 0.5, 0.1, 0.2, 0.7], // kernel
          [0.3, 3.2, 1.4, 0.2, 1.9, 0.1, 0.2, 0.9], // allocates -> kernel (verb->subject)
          [0.4, 0.2, 1.2, 1.5, 1.8, 0.1, 0.1, 0.3], // a
          [0.2, 1.1, 2.9, 1.4, 1.6, 0.3, 0.2, 1.3], // page -> allocates (object->verb)
          [0.1, 0.4, 1.8, 0.2, 2.1, 1.2, 0.3, 1.0], // for -> page/allocates
          [0.2, 1.5, 0.9, 0.1, 1.2, 1.1, 1.3, 1.8], // its
          [0.1, 1.4, 2.4, 0.2, 2.6, 0.9, 1.3, 1.5], // cache -> page/allocates
        ],
      },
      {
        name: "Head 1: 指代消解 (its→kernel)",
        desc: "代词 its 强烈聚焦于先行词 kernel；名词 cache 同时关联其所有格 its 与宿主 kernel。",
        scores: [
          [2.0, 0.5, 0.1, 0.2, 0.1, 0.1, 0.1, 0.1], // The
          [0.6, 2.8, 0.3, 0.1, 0.3, 0.1, 1.6, 1.2], // kernel
          [0.2, 1.8, 2.0, 0.2, 0.8, 0.2, 0.4, 0.5], // allocates
          [0.3, 0.4, 0.5, 1.8, 1.1, 0.2, 0.1, 0.2], // a
          [0.2, 0.9, 1.1, 1.2, 2.3, 0.4, 0.5, 1.1], // page
          [0.1, 0.6, 0.8, 0.2, 1.7, 1.5, 0.6, 0.9], // for
          [0.3, 3.8, 0.5, 0.1, 0.9, 0.4, 1.1, 1.4], // its -> kernel!! (coreference)
          [0.2, 2.7, 0.7, 0.1, 1.3, 0.5, 3.0, 1.5], // cache -> its & kernel
        ],
      },
      {
        name: "Head 2: 局部邻近",
        desc: "类似局部滑动窗口 / Bigram 检测器：每个位置优先关注自身与紧邻的前 1–2 个 Token。",
        scores: Array.from({ length: N }, (_, i) =>
          Array.from({ length: N }, (_, j) => {
            const dist = Math.abs(i - j);
            if (dist === 0) return 2.4;
            if (dist === 1) return 2.9;
            if (dist === 2) return 1.2;
            return Math.max(-0.5, 0.4 - 0.18 * dist);
          })
        ),
      },
    ];

    const canvas = root.querySelector("#attn-canvas");
    const inspector = root.querySelector("#attn-inspector");
    const headBtns = root.querySelectorAll("[data-attn-head]");
    const maskBtn = root.querySelector("#attn-mask-toggle");
    const headDesc = root.querySelector("#attn-head-desc");
    const mQuery = root.querySelector("#attn-m-query");
    const mKeys = root.querySelector("#attn-m-keys");
    const mTop = root.querySelector("#attn-m-top");
    const mEnt = root.querySelector("#attn-m-ent");

    let headIdx = 1; // Start on Coreference head so its->kernel shines immediately!
    let causal = true;
    let selectedRow = 6; // "its"
    let gridMeta = null;

    function rowWeights(head, r) {
      const raw = head.scores[r];
      const vals = raw.map((s, c) => (causal && c > r ? -Infinity : s));
      const finite = vals.filter((v) => Number.isFinite(v));
      const mx = Math.max(...finite);
      const exps = vals.map((v) => (Number.isFinite(v) ? Math.exp(v - mx) : 0));
      const sum = exps.reduce((a, b) => a + b, 0);
      return { raw, masked: vals, weights: exps.map((e) => e / sum) };
    }

    function render() {
      const p = window.Viz.palette();
      const head = HEADS[headIdx];
      if (headDesc) headDesc.textContent = head.desc;
      if (maskBtn) {
        maskBtn.textContent = causal ? "Causal Mask: ON (因果下三角)" : "Causal Mask: OFF (双向全可见)";
        maskBtn.classList.toggle("active", causal);
      }

      // Compute full weight matrix
      const rows = Array.from({ length: N }, (_, r) => rowWeights(head, r));

      // Draw Heatmap Canvas
      const W = 430;
      const H = 370;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      const pad = { l: 84, t: 62, r: 16, b: 20 };
      const cell = Math.min((W - pad.l - pad.r) / N, (H - pad.t - pad.b) / N);
      const gridW = cell * N;
      const gridH = cell * N;
      gridMeta = { pad, cell, W, H };

      // Axis headers
      ctx.font = "700 11px var(--font-sans), sans-serif";
      ctx.fillStyle = p.inkMuted;
      ctx.textAlign = "center";
      ctx.fillText("Keys (被检索的上下文位置 k_j)", pad.l + gridW / 2, 16);

      // Column labels (Keys)
      ctx.font = "600 11px var(--font-mono), monospace";
      for (let j = 0; j < N; j++) {
        ctx.save();
        ctx.translate(pad.l + j * cell + cell / 2, pad.t - 8);
        ctx.rotate(-Math.PI / 6);
        ctx.textAlign = "left";
        ctx.fillStyle = causal && j > selectedRow ? p.inkMuted : p.ink;
        ctx.fillText(TOKENS[j], 0, 0);
        ctx.restore();
      }

      // Row labels (Queries) + cells
      for (let i = 0; i < N; i++) {
        const y = pad.t + i * cell;
        const isSel = i === selectedRow;

        // Row label
        ctx.textAlign = "right";
        ctx.font = `${isSel ? "700" : "500"} 11.5px var(--font-mono), monospace`;
        ctx.fillStyle = isSel ? p.coral : p.inkSec;
        ctx.fillText(`${i}: ${TOKENS[i]}`, pad.l - 9, y + cell / 2 + 4);

        for (let j = 0; j < N; j++) {
          const x = pad.l + j * cell;
          const isMasked = causal && j > i;
          const w = rows[i].weights[j];

          if (isMasked) {
            ctx.fillStyle = p.bgSubtle;
            ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
            // Subtle hatch
            ctx.strokeStyle = p.grid;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(x + 4, y + cell - 4);
            ctx.lineTo(x + cell - 4, y + 4);
            ctx.stroke();
            ctx.fillStyle = p.inkMuted;
            ctx.font = "10px var(--font-mono), monospace";
            ctx.textAlign = "center";
            ctx.fillText("−∞", x + cell / 2, y + cell / 2 + 3.5);
          } else {
            ctx.fillStyle = window.Viz.heatColor(Math.pow(w, 0.72), p.dark);
            ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
            const brightText = p.dark ? w > 0.35 : w > 0.45;
            ctx.fillStyle = brightText ? "#ffffff" : p.ink;
            ctx.font = `${w > 0.25 ? "700" : "500"} 10.5px var(--font-mono), monospace`;
            ctx.textAlign = "center";
            ctx.fillText(w.toFixed(2), x + cell / 2, y + cell / 2 + 3.5);
          }
        }

        // Selected row highlight frame
        if (isSel) {
          ctx.strokeStyle = p.coral;
          ctx.lineWidth = 2.2;
          ctx.strokeRect(pad.l - 1, y, gridW + 2, cell);
        }
      }

      // Build Right-Side Soft-HashMap Inspector
      const sel = rows[selectedRow];
      let topIdx = 0;
      sel.weights.forEach((w, j) => {
        if (w > sel.weights[topIdx]) topIdx = j;
      });
      const ent = sel.weights.reduce((h, w) => (w > 1e-12 ? h - w * Math.log2(w) : h), 0);
      const visKeys = causal ? selectedRow + 1 : N;

      let html = `
        <div style="font-size:13px;font-weight:700;color:${p.ink};margin-bottom:4px;">
          Soft-HashMap 检索详情 · Query <span style="color:${p.coral};font-family:var(--font-mono);">q_${selectedRow} ("${TOKENS[selectedRow]}")</span>
        </div>
        <div style="font-size:11.5px;color:${p.inkMuted};margin-bottom:10px;">
          点击左侧任意行切换 Query；观察缩放分数 <em>s</em><sub>ij</sub> → 因果掩码 → Softmax 权重 <em>α</em><sub>ij</sub> 如何加权读取 Value。
        </div>
        <div style="display:flex;flex-direction:column;gap:6px;">
      `;
      for (let j = 0; j < N; j++) {
        const isMasked = causal && j > selectedRow;
        const w = sel.weights[j];
        const raw = sel.raw[j];
        const pct = Math.round(w * 100);
        const isMax = j === topIdx && !isMasked;
        html += `
          <div style="display:grid;grid-template-columns:68px 54px 1fr 44px;gap:8px;align-items:center;font-family:var(--font-mono);font-size:12px;opacity:${isMasked ? 0.45 : 1};">
            <span style="font-weight:${isMax ? 700 : 500};color:${isMax ? p.coral : p.ink};">k_${j} ${TOKENS[j]}</span>
            <span style="text-align:right;font-size:11px;color:${isMasked ? p.inkMuted : p.inkSec};">${isMasked ? "−∞" : raw.toFixed(1)}</span>
            <div style="height:12px;background:${p.bgSubtle};border-radius:4px;overflow:hidden;border:1px solid ${p.border};">
              <div style="width:${pct}%;height:100%;background:${isMax ? p.coral : p.blue};border-radius:3px;"></div>
            </div>
            <span style="text-align:right;font-weight:700;color:${isMax ? p.coral : p.blue};">${(w * 100).toFixed(0)}%</span>
          </div>`;
      }
      html += `</div>
        <div style="margin-top:12px;padding:8px 10px;border-radius:7px;background:${p.bgSubtle};border:1px solid ${p.border};font-family:var(--font-mono);font-size:11.5px;color:${p.inkSec};line-height:1.5;">
          <strong style="color:${p.ink};">输出向量:</strong> o_${selectedRow} =
          ${sel.weights
            .map((w, j) => ({ w, j }))
            .filter((x) => x.w >= 0.08)
            .sort((a, b) => b.w - a.w)
            .map((x) => `<span style="color:${x.j === topIdx ? p.coral : p.blue};font-weight:600;">${x.w.toFixed(2)}·v(${TOKENS[x.j]})</span>`)
            .join(" + ")} + …
        </div>`;
      inspector.innerHTML = html;

      // Metrics
      mQuery.textContent = `pos ${selectedRow}: "${TOKENS[selectedRow]}"`;
      mKeys.textContent = `${visKeys} / ${N}`;
      mTop.textContent = `"${TOKENS[topIdx]}" (${(sel.weights[topIdx] * 100).toFixed(1)}%)`;
      mEnt.textContent = `${ent.toFixed(2)} bits`;
    }

    canvas?.addEventListener("click", (ev) => {
      if (!gridMeta) return;
      const rect = canvas.getBoundingClientRect();
      const y = ((ev.clientY - rect.top) / rect.height) * gridMeta.H;
      const r = Math.floor((y - gridMeta.pad.t) / gridMeta.cell);
      if (r >= 0 && r < N) {
        selectedRow = r;
        render();
      }
    });

    headBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        headIdx = Number(btn.dataset.attnHead);
        headBtns.forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });

    maskBtn?.addEventListener("click", () => {
      causal = !causal;
      render();
    });

    render();
    window.Viz.onThemeChange(render);
  }

  /* ========================================================================
     Viz 5B: RoPE 2D Rotation Explorer (#viz-rope)
     ======================================================================== */
  function initRopeViz() {
    const root = document.getElementById("viz-rope");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("#rope-canvas");
    const slM = root.querySelector("#rope-m");
    const slN = root.querySelector("#rope-n");
    const slI = root.querySelector("#rope-i");
    const valM = root.querySelector("#rope-m-val");
    const valN = root.querySelector("#rope-n-val");
    const valI = root.querySelector("#rope-i-val");
    const btnShift = root.querySelector("#rope-shift-btn");
    const btnReset = root.querySelector("#rope-reset-btn");
    const mDist = root.querySelector("#rope-m-dist");
    const mFreq = root.querySelector("#rope-m-freq");
    const mAng = root.querySelector("#rope-m-ang");
    const mDot = root.querySelector("#rope-m-dot");

    // Base unrotated unit vectors q0 and k0 in 2D plane
    const qBaseAng = 0.35; // ~20 deg
    const kBaseAng = 0.85; // ~49 deg
    const HEAD_DIM = 16;   // 8 pairs: i = 0..7

    function thetaOf(pairIdx) {
      return Math.pow(10000.0, (-2 * pairIdx) / HEAD_DIM);
    }

    function render() {
      const p = window.Viz.palette();
      const m = Number(slM.value);
      const n = Number(slN.value);
      const pairIdx = Number(slI.value);
      const omega = thetaOf(pairIdx);

      valM.textContent = String(m);
      valN.textContent = String(n);
      valI.textContent = `${pairIdx} (2i=${2 * pairIdx}, 2i+1=${2 * pairIdx + 1})`;

      const qAng = qBaseAng + m * omega;
      const kAng = kBaseAng + n * omega;
      const qx = Math.cos(qAng), qy = Math.sin(qAng);
      const kx = Math.cos(kAng), ky = Math.sin(kAng);
      const dot = qx * kx + qy * ky;
      const relAng = (m - n) * omega;

      const W = 740;
      const H = 310;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // ── Left Panel: 2D Unit Circle for selected pair i ──
      const cx = 185, cy = 162, R = 108;

      ctx.font = "700 12.5px var(--font-sans), sans-serif";
      ctx.fillStyle = p.ink;
      ctx.textAlign = "center";
      ctx.fillText(`第 ${pairIdx} 对特征平面 (2D 子空间旋转)`, cx, 22);

      // Axes
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - R - 24, cy);
      ctx.lineTo(cx + R + 24, cy);
      ctx.moveTo(cx, cy - R - 24);
      ctx.lineTo(cx, cy + R + 24);
      ctx.stroke();

      // Unit circle
      ctx.beginPath();
      ctx.arc(cx, cy, R, 0, Math.PI * 2);
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Shaded relative angle wedge between R_m q and R_n k
      // Canvas y goes down, so negate angle for standard math CCW orientation
      const aQ = -qAng;
      const aK = -kAng;
      let diff = aQ - aK;
      while (diff > Math.PI) diff -= 2 * Math.PI;
      while (diff < -Math.PI) diff += 2 * Math.PI;
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, R * 0.48, aK, aK + diff, diff < 0);
      ctx.closePath();
      ctx.fillStyle = p.tealSoft;
      ctx.fill();
      ctx.strokeStyle = p.teal;
      ctx.lineWidth = 1.3;
      ctx.stroke();
      ctx.restore();

      // Original unrotated q0, k0 (faint dashed)
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.strokeStyle = p.inkMuted;
      ctx.lineWidth = 1.2;
      [qBaseAng, kBaseAng].forEach((ang, idx) => {
        const ex = cx + R * Math.cos(ang);
        const ey = cy - R * Math.sin(ang);
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        ctx.fillStyle = p.inkMuted;
        ctx.font = "10.5px var(--font-mono), monospace";
        ctx.textAlign = "center";
        ctx.fillText(idx === 0 ? "q₀" : "k₀", cx + (R + 14) * Math.cos(ang), cy - (R + 14) * Math.sin(ang) + 3);
      });
      ctx.restore();

      // Rotated R_m q (blue) and R_n k (coral)
      const qEx = cx + R * qx, qEy = cy - R * qy;
      const kEx = cx + R * kx, kEy = cy - R * ky;
      window.Viz.drawArrow(ctx, cx, cy, qEx, qEy, p.blue, 2.8, 10);
      window.Viz.drawArrow(ctx, cx, cy, kEx, kEy, p.coral, 2.8, 10);

      // Vector labels pushed neatly outside circle
      ctx.font = "700 12px var(--font-mono), monospace";
      ctx.textAlign = "center";
      ctx.fillStyle = p.blue;
      ctx.fillText(`R_${m} q`, cx + (R + 24) * qx, cy - (R + 20) * qy + 4);
      ctx.fillStyle = p.coral;
      ctx.fillText(`R_${n} k`, cx + (R + 24) * kx, cy - (R + 20) * ky + 4);

      // Legend at bottom of circle
      ctx.font = "11px var(--font-sans), sans-serif";
      ctx.fillStyle = p.teal;
      ctx.textAlign = "center";
      ctx.fillText("同移 m, n → 蓝红两针同步旋转，绿色夹角严格不变！", cx, H - 12);

      // ── Right Panel: 8-Pair Multi-Frequency Clock Bank (Binary Counter Analogy) ──
      const rx0 = 370;
      ctx.font = "700 12.5px var(--font-sans), sans-serif";
      ctx.fillStyle = p.ink;
      ctx.textAlign = "left";
      ctx.fillText("多尺度频率时钟组（i=0 极速秒针 → i=7 慢速时针）", rx0, 22);

      const cols = 4, rows = 2;
      const cellW = 88, cellH = 114;
      for (let idx = 0; idx < 8; idx++) {
        const col = idx % cols;
        const row = Math.floor(idx / cols);
        const bx = rx0 + col * cellW;
        const by = 40 + row * cellH;
        const isSel = idx === pairIdx;

        window.Viz.roundRect(ctx, bx, by, cellW - 8, cellH - 10, 8);
        ctx.fillStyle = isSel ? p.blueSoft : p.surface;
        ctx.fill();
        ctx.strokeStyle = isSel ? p.blue : p.border;
        ctx.lineWidth = isSel ? 2 : 1;
        ctx.stroke();

        const dcx = bx + (cellW - 8) / 2;
        const dcy = by + 48;
        const dr = 27;
        const om = thetaOf(idx);
        const aq = qBaseAng + m * om;
        const ak = kBaseAng + n * om;

        ctx.beginPath();
        ctx.arc(dcx, dcy, dr, 0, Math.PI * 2);
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        // Hands
        ctx.strokeStyle = p.blue;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(dcx, dcy);
        ctx.lineTo(dcx + dr * 0.88 * Math.cos(aq), dcy - dr * 0.88 * Math.sin(aq));
        ctx.stroke();

        ctx.strokeStyle = p.coral;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(dcx, dcy);
        ctx.lineTo(dcx + dr * 0.88 * Math.cos(ak), dcy - dr * 0.88 * Math.sin(ak));
        ctx.stroke();

        ctx.fillStyle = isSel ? p.blue : p.ink;
        ctx.font = "700 10.5px var(--font-mono), monospace";
        ctx.textAlign = "center";
        ctx.fillText(`i=${idx}`, dcx, by + 14);
        ctx.fillStyle = p.inkMuted;
        ctx.font = "9.5px var(--font-mono), monospace";
        ctx.fillText(`θ=${om >= 0.01 ? om.toFixed(2) : om.toExponential(0)}`, dcx, by + 94);
      }

      // Metrics
      mDist.textContent = `${m - n} (m=${m}, n=${n})`;
      mFreq.textContent = `${omega >= 0.001 ? omega.toFixed(4) : omega.toExponential(2)} rad`;
      mAng.textContent = `${relAng.toFixed(3)} rad (${((relAng * 180) / Math.PI).toFixed(1)}°)`;
      mDot.textContent = `${dot >= 0 ? "+" : ""}${dot.toFixed(4)}`;
    }

    [slM, slN, slI].forEach((el) => el?.addEventListener("input", render));

    btnShift?.addEventListener("click", () => {
      let m = Number(slM.value) + 3;
      let n = Number(slN.value) + 3;
      if (m > 32 || n > 32) {
        const diff = m - n;
        if (diff >= 0) {
          n = 1;
          m = 1 + diff;
        } else {
          m = 1;
          n = 1 - diff;
        }
      }
      slM.value = String(m);
      slN.value = String(n);
      render();
    });

    btnReset?.addEventListener("click", () => {
      slM.value = "8";
      slN.value = "3";
      slI.value = "1";
      render();
    });

    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initAttentionViz();
    initRopeViz();
  });
})();
