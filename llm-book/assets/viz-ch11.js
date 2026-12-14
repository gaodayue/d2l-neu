/* ==========================================================================
   Chapter 11 Interactive Visualizations
   - Viz 11A (#viz-kvcache): Prefill vs Decode & KV Cache Growth + MHA/GQA/MQA
   - Viz 11B (#viz-spec):    Speculative Decoding Branch-Prediction Stepper
   ========================================================================== */
(function () {
  /* ── Viz 11A: Prefill vs Decode & KV Cache Growth ─────────── */
  function initKVCacheViz() {
    const root = document.getElementById("viz-kvcache");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("kv-canvas");
    const playBtn = document.getElementById("kv-play-btn");
    const stepBtn = document.getElementById("kv-step-btn");
    const resetBtn = document.getElementById("kv-reset-btn");
    const tSlider = document.getElementById("kv-t-slider");
    const tVal = document.getElementById("kv-t-val");
    const archBtns = root.querySelectorAll("[data-kv-arch]");

    const mSeqLen = document.getElementById("kv-m-len");
    const mFlopRatio = document.getElementById("kv-m-ratio");
    const mReqGB = document.getElementById("kv-m-gb");
    const mMaxBatch = document.getElementById("kv-m-batch");

    const P = 8;
    const T_MAX = 64;
    let curT = 16;
    let arch = "gqa"; // mha | gqa | mqa
    let timer = null;

    // 70B-class depth L=80, d_h=128, BF16 (2B), 8K context; 80GB H100 w/ W4A16 weights (~38 GiB) -> 42 GiB KV budget
    const ARCH_SPECS = {
      mha: { name: "MHA (32 KV heads)", hKv: 32, colorKey: "coral" },
      gqa: { name: "GQA (8 KV heads)", hKv: 8, colorKey: "blue" },
      mqa: { name: "MQA (1 KV head)", hKv: 1, colorKey: "teal" },
    };

    function cumFlopsNoCache(t) {
      // Prefill processes P tokens; each decode step s=P+1..t recomputes all s tokens -> sum_{s=P}^{t} s
      // Normalized to 1 token-pass unit
      return ((t * (t + 1)) / 2) - ((P * (P - 1)) / 2);
    }

    function cumFlopsCached(t) {
      // Prefill processes P tokens once; each decode step processes 1 new token -> total t token-passes
      return t;
    }

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 320);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const spec = ARCH_SPECS[arch];
      const specColor = p[spec.colorKey];
      const kvBudgetGiB = 42.0;
      // 2 (K,V) * 2 (BF16) * 80 layers * 8192 tokens * hKv * 128 head_dim
      const gbPerReq = (2 * 2 * 80 * 8192 * spec.hKv * 128) / (1024 ** 3);
      const maxBatch = Math.floor(kvBudgetGiB / gbPerReq);

      const noCacheWork = cumFlopsNoCache(curT);
      const cachedWork = cumFlopsCached(curT);
      const ratio = noCacheWork / cachedWork;

      if (tSlider) tSlider.value = String(curT);
      if (tVal) tVal.textContent = String(curT);
      if (mSeqLen) mSeqLen.textContent = `P=${P} + D=${curT - P} (共 ${curT})`;
      if (mFlopRatio) mFlopRatio.textContent = `${ratio.toFixed(1)}×`;
      if (mReqGB) mReqGB.textContent = `${gbPerReq.toFixed(2)} GiB`;
      if (mMaxBatch) {
        mMaxBatch.textContent = `${maxBatch} reqs`;
        mMaxBatch.className = "viz-metric-value " + (arch === "mha" ? "coral" : arch === "gqa" ? "accent" : "teal");
      }

      // ── Left Top: Prefill vs Decode Token Timeline ─────────
      const leftW = 468;
      window.Viz.roundRect(ctx, 10, 12, leftW, 92, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText("1) 逐 Token 生成状态：Prefill (并行一次) → Decode (逐个写入 KV Cache)", 22, 32);

      const stripX = 22, stripY = 44, stripW = leftW - 24;
      const cellW = stripW / T_MAX;
      for (let i = 0; i < T_MAX; i++) {
        const cx = stripX + i * cellW;
        let fill = p.bgSubtle;
        if (i < P) fill = p.blue;
        else if (i < curT - 1) fill = p.teal;
        else if (i === curT - 1) fill = p.amber;
        ctx.fillStyle = fill;
        ctx.fillRect(cx + 0.5, stripY, Math.max(2, cellW - 1.5), 24);
      }

      // Legend beneath strip
      ctx.font = "10.5px var(--font-sans)";
      const items = [
        { c: p.blue, l: `Prefill 提示词 (0..${P - 1})` },
        { c: p.teal, l: `已缓存 Decode KV (${P}..${Math.max(P, curT - 1)})` },
        { c: p.amber, l: `当前步 (pos=${curT - 1})` },
      ];
      let lx = 22;
      items.forEach((it) => {
        ctx.fillStyle = it.c;
        ctx.fillRect(lx, 80, 9, 9);
        ctx.fillStyle = p.inkSec;
        ctx.fillText(it.l, lx + 13, 88.5);
        lx += ctx.measureText(it.l).width + 26;
      });

      // ── Left Bottom: Cumulative FLOPs Curve (Quadratic vs Linear) ──
      const chartBox = { x: 10, y: 114, w: leftW, h: 194 };
      window.Viz.roundRect(ctx, chartBox.x, chartBox.y, chartBox.w, chartBox.h, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.fillText("2) 累计矩阵投影工作量：无缓存 O(T²) vs KV Cache O(T)", chartBox.x + 12, chartBox.y + 20);

      const padL = 46, padR = 16, padT = 32, padB = 30;
      const pw = chartBox.w - padL - padR;
      const ph = chartBox.h - padT - padB;
      const yMax = cumFlopsNoCache(T_MAX);

      const toX = (t) => chartBox.x + padL + ((t - P) / (T_MAX - P)) * pw;
      const toY = (v) => chartBox.y + padT + (1 - v / yMax) * ph;

      // Grid
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const gy = chartBox.y + padT + (i / 4) * ph;
        ctx.beginPath();
        ctx.moveTo(chartBox.x + padL, gy);
        ctx.lineTo(chartBox.x + padL + pw, gy);
        ctx.stroke();
        const v = Math.round(yMax * (1 - i / 4));
        ctx.fillStyle = p.inkMuted;
        ctx.font = "10px var(--font-mono)";
        ctx.textAlign = "right";
        ctx.fillText(String(v), chartBox.x + padL - 6, gy + 3.5);
      }

      // No-cache curve
      ctx.strokeStyle = p.coral;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let t = P; t <= T_MAX; t++) {
        const px = toX(t), py = toY(cumFlopsNoCache(t));
        if (t === P) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // KV-cache curve
      ctx.strokeStyle = p.teal;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let t = P; t <= T_MAX; t++) {
        const px = toX(t), py = toY(cumFlopsCached(t));
        if (t === P) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Cursor line at curT
      const curX = toX(curT);
      ctx.save();
      ctx.strokeStyle = p.inkMuted;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(curX, chartBox.y + padT);
      ctx.lineTo(curX, chartBox.y + padT + ph);
      ctx.stroke();
      ctx.restore();

      // Dots at curT
      [
        { v: noCacheWork, c: p.coral },
        { v: cachedWork, c: p.teal },
      ].forEach((d) => {
        ctx.beginPath();
        ctx.arc(curX, toY(d.v), 5, 0, Math.PI * 2);
        ctx.fillStyle = d.c;
        ctx.fill();
        ctx.strokeStyle = p.bg;
        ctx.lineWidth = 1.8;
        ctx.stroke();
      });

      // Curve labels
      ctx.font = "700 10.5px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillStyle = p.coral;
      ctx.fillText(`无 KV Cache: ${noCacheWork} tok-passes`, chartBox.x + padL + 8, chartBox.y + padT + 14);
      ctx.fillStyle = p.teal;
      ctx.fillText(`开启 KV Cache: ${cachedWork} tok-passes`, chartBox.x + padL + 8, chartBox.y + padT + 30);

      // X ticks
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10px var(--font-mono)";
      ctx.textAlign = "center";
      [8, 16, 32, 48, 64].forEach((tk) => {
        ctx.fillText(`T=${tk}`, toX(tk), chartBox.y + padT + ph + 14);
      });

      // ── Right Panel: 80 GiB H100 HBM Budget (MHA / GQA / MQA) ──
      const rx = 490, ry = 12, rw = 260, rh = 296;
      window.Viz.roundRect(ctx, rx, ry, rw, rh, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText("3) 单卡 80 GiB H100 显存划分 (70B)", rx + 12, ry + 22);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10.5px var(--font-sans)";
      ctx.fillText("L=80, d_h=128, BF16 KV, 8K 上下文", rx + 12, ry + 38);

      // Stacked HBM Bar
      const bx = rx + 20, by = ry + 54, bw = 82, bh = 216;
      const wH = bh * (38 / 80); // 38 GiB W4A16 weights
      const kvH = bh - wH;       // 42 GiB KV Pool

      // Weights portion (bottom)
      ctx.fillStyle = p.bgSubtle;
      ctx.fillRect(bx, by + kvH, bw, wH);
      ctx.strokeStyle = p.border;
      ctx.strokeRect(bx, by + kvH, bw, wH);
      ctx.fillStyle = p.inkSec;
      ctx.font = "700 11px var(--font-sans)";
      ctx.textAlign = "center";
      ctx.fillText("70B W4A16", bx + bw / 2, by + kvH + wH / 2 - 4);
      ctx.font = "10px var(--font-mono)";
      ctx.fillText("38 GiB 权重", bx + bw / 2, by + kvH + wH / 2 + 11);

      // KV Pool portion (top)
      ctx.fillStyle = p.bg;
      ctx.fillRect(bx, by, bw, kvH);

      // Draw slots inside KV pool
      const shownSlots = Math.min(maxBatch, 24);
      const slotH = kvH / Math.max(1, shownSlots);
      for (let i = 0; i < shownSlots; i++) {
        ctx.fillStyle = specColor;
        ctx.globalAlpha = 0.25 + 0.55 * ((i % 2 === 0) ? 1 : 0.65);
        ctx.fillRect(bx + 2, by + i * slotH + 1, bw - 4, Math.max(1.5, slotH - 1.5));
      }
      ctx.globalAlpha = 1;
      ctx.strokeStyle = specColor;
      ctx.lineWidth = 1.8;
      ctx.strokeRect(bx, by, bw, kvH);

      // Callout annotations on the right side of the bar
      const tx = bx + bw + 14;
      ctx.textAlign = "left";
      ctx.fillStyle = specColor;
      ctx.font = "700 12.5px var(--font-sans)";
      ctx.fillText(spec.name, tx, by + 20);

      ctx.fillStyle = p.ink;
      ctx.font = "700 20px var(--font-mono)";
      ctx.fillText(`${maxBatch} 并发`, tx, by + 48);

      ctx.fillStyle = p.inkSec;
      ctx.font = "11px var(--font-sans)";
      ctx.fillText(`单请求 KV: ${gbPerReq.toFixed(2)} GiB`, tx, by + 70);
      ctx.fillText(`可用 KV 池: 42 GiB`, tx, by + 88);

      // Mini comparison bars for all 3 architectures
      const compY = by + 118;
      ctx.fillStyle = p.inkMuted;
      ctx.font = "700 10.5px var(--font-sans)";
      ctx.fillText("单请求显存对比 (相对 MHA)", tx, compY);

      [
        { key: "mha", label: "MHA (32)", frac: 1.0, c: p.coral },
        { key: "gqa", label: "GQA (8)", frac: 0.25, c: p.blue },
        { key: "mqa", label: "MQA (1)", frac: 0.04, c: p.teal },
      ].forEach((row, idx) => {
        const ryRow = compY + 18 + idx * 28;
        ctx.fillStyle = arch === row.key ? p.ink : p.inkMuted;
        ctx.font = (arch === row.key ? "700 " : "") + "10.5px var(--font-mono)";
        ctx.fillText(row.label, tx, ryRow);
        const mw = 124;
        ctx.fillStyle = p.bgSubtle;
        ctx.fillRect(tx, ryRow + 5, mw, 8);
        ctx.fillStyle = row.c;
        ctx.fillRect(tx, ryRow + 5, Math.max(4, mw * row.frac), 8);
      });
    }

    function stopPlay() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (playBtn) {
        playBtn.textContent = "▶ 播放 Decode";
        playBtn.classList.remove("primary");
      }
    }

    playBtn?.addEventListener("click", () => {
      if (timer) {
        stopPlay();
      } else {
        if (curT >= T_MAX) curT = P;
        playBtn.textContent = "⏸ 暂停";
        playBtn.classList.add("primary");
        timer = setInterval(() => {
          if (curT < T_MAX) {
            curT += 1;
            draw();
          } else {
            stopPlay();
          }
        }, 140);
      }
    });

    stepBtn?.addEventListener("click", () => {
      stopPlay();
      curT = curT < T_MAX ? curT + 1 : P;
      draw();
    });

    resetBtn?.addEventListener("click", () => {
      stopPlay();
      curT = P;
      draw();
    });

    tSlider?.addEventListener("input", () => {
      stopPlay();
      curT = parseInt(tSlider.value, 10);
      draw();
    });

    archBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        archBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        arch = btn.dataset.kvArch;
        draw();
      });
    });

    draw();
    window.Viz.onThemeChange(draw);
  }

  /* ── Viz 11B: Speculative Decoding Branch-Prediction Stepper ── */
  function initSpecViz() {
    const root = document.getElementById("viz-spec");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("spec-canvas");
    const nextBtn = document.getElementById("spec-next-btn");
    const autoBtn = document.getElementById("spec-auto-btn");
    const resetBtn = document.getElementById("spec-reset-btn");

    const alphaSlider = document.getElementById("spec-alpha");
    const kSlider = document.getElementById("spec-k");
    const cSlider = document.getElementById("spec-c");
    const alphaVal = document.getElementById("spec-alpha-val");
    const kVal = document.getElementById("spec-k-val");
    const cVal = document.getElementById("spec-c-val");

    const mEN = document.getElementById("spec-m-en");
    const mSpeedup = document.getElementById("spec-m-speedup");
    const mRound = document.getElementById("spec-m-round");
    const mAvg = document.getElementById("spec-m-avg");

    const SAMPLE_TOKENS = [
      "def", "fast", "_decode", "(", "kv", ",", "pos", ")", ":", "return",
      "attn", "(", "q", ",", "k", ",", "v", ")", "#", "O(T)",
      "cache", "hit", "->", "tok", "batch", "free", "page", "table",
    ];
    const ALT_TOKENS = ["async", "fused", "paged", "block", "scale", "norm", "warp", "tile"];

    let alpha = 0.80;
    let k = 4;
    let costRatio = 0.10;
    // stage: 0=drafted, 1=target verifying, 2=resolved (accept/reject/bonus)
    let stage = 2;
    let roundIdx = 1;
    let totalEmitted = 0;
    let totalRounds = 0;
    let committed = ["def", "fast", "_decode"];
    let curDraft = [];
    let curRejectIdx = -1; // -1 means all k accepted (+1 bonus)
    let curBonusOrResample = "";
    let autoTimer = null;

    // Deterministic-friendly pseudo-random so stepping feels crisp and varied
    let rngState = 1337;
    function nextRand() {
      rngState = (rngState * 1664525 + 1013904223) >>> 0;
      return rngState / 4294967296;
    }

    function expectedTokens(a, lookahead) {
      if (Math.abs(1 - a) < 1e-6) return lookahead + 1;
      return (1 - Math.pow(a, lookahead + 1)) / (1 - a);
    }

    function expectedSpeedup(a, lookahead, c) {
      return expectedTokens(a, lookahead) / (lookahead * c + 1);
    }

    function prepareNewRound() {
      curDraft = [];
      const basePos = committed.length;
      for (let i = 0; i < k; i++) {
        curDraft.push(SAMPLE_TOKENS[(basePos + i) % SAMPLE_TOKENS.length]);
      }
      curRejectIdx = -1;
      for (let i = 0; i < k; i++) {
        if (nextRand() > alpha) {
          curRejectIdx = i;
          break;
        }
      }
      if (curRejectIdx === -1) {
        curBonusOrResample = SAMPLE_TOKENS[(basePos + k) % SAMPLE_TOKENS.length];
      } else {
        curBonusOrResample = ALT_TOKENS[(roundIdx + curRejectIdx) % ALT_TOKENS.length];
      }
    }

    function commitCurrentRound() {
      if (curRejectIdx === -1) {
        committed.push(...curDraft, curBonusOrResample);
        totalEmitted += k + 1;
      } else {
        committed.push(...curDraft.slice(0, curRejectIdx), curBonusOrResample);
        totalEmitted += curRejectIdx + 1;
      }
      totalRounds += 1;
      if (committed.length > 14) {
        committed = committed.slice(committed.length - 6);
      }
    }

    function advance() {
      if (stage === 0) {
        stage = 1;
      } else if (stage === 1) {
        stage = 2;
        commitCurrentRound();
      } else {
        roundIdx += 1;
        prepareNewRound();
        stage = 0;
      }
      draw();
    }

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 326);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const en = expectedTokens(alpha, k);
      const sp = expectedSpeedup(alpha, k, costRatio);
      const roundEmitted = curRejectIdx === -1 ? k + 1 : curRejectIdx + 1;

      if (alphaVal) alphaVal.textContent = alpha.toFixed(2);
      if (kVal) kVal.textContent = String(k);
      if (cVal) cVal.textContent = costRatio.toFixed(2);

      if (mEN) mEN.textContent = `${en.toFixed(2)} tok/轮`;
      if (mSpeedup) {
        mSpeedup.textContent = `${sp.toFixed(2)}×`;
        mSpeedup.className = "viz-metric-value " + (sp >= 1.0 ? "teal" : "coral");
      }
      if (mRound) {
        mRound.textContent = stage === 2
          ? (curRejectIdx === -1 ? `+${k + 1} (全中 + Bonus!)` : `+${roundEmitted} (第 ${curRejectIdx + 1} 格回滚重采)`)
          : `进行中 (k=${k})`;
      }
      if (mAvg) {
        mAvg.textContent = totalRounds > 0 ? `${(totalEmitted / totalRounds).toFixed(2)} tok/轮` : "—";
      }

      // ── Top: 4-Stage Pipeline Pills ────────────────────────
      const stages = [
        "1. Draft 串行起草 k 个",
        "2. Target 单次并行验证",
        "3. 接受 / 拒绝重采样",
        "4. 提交并进入下一轮",
      ];
      const pillW = 172, pillH = 28, gap = 12;
      stages.forEach((label, idx) => {
        const px = 14 + idx * (pillW + gap);
        const active = (stage === idx) || (stage === 2 && idx === 3);
        window.Viz.roundRect(ctx, px, 12, pillW, pillH, 6);
        ctx.fillStyle = active ? (idx === 0 ? p.amberSoft : idx === 1 ? p.indigoSoft : p.tealSoft) : p.surface;
        ctx.fill();
        ctx.strokeStyle = active ? (idx === 0 ? p.amber : idx === 1 ? p.indigo : p.teal) : p.border;
        ctx.lineWidth = active ? 1.8 : 1.1;
        ctx.stroke();
        ctx.fillStyle = active ? p.ink : p.inkMuted;
        ctx.font = (active ? "700 " : "500 ") + "11px var(--font-sans)";
        ctx.textAlign = "center";
        ctx.fillText(label, px + pillW / 2, 30);
      });

      // ── Middle: Interactive Token Strip ────────────────────
      window.Viz.roundRect(ctx, 14, 50, 732, 126, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.inkSec;
      ctx.font = "700 11.5px var(--font-sans)";
      ctx.textAlign = "left";
      const statusText =
        stage === 0 ? `第 ${roundIdx} 轮 · Draft 小模型廉价起草 ${k} 个候选 Token (耗时 ≈ ${k}×c = ${(k * costRatio).toFixed(2)}× Target)`
        : stage === 1 ? `第 ${roundIdx} 轮 · Target 大模型单次前向并行计算全部 ${k + 1} 个位置的条件分布 p(·|x)`
        : curRejectIdx === -1
          ? `第 ${roundIdx} 轮 · 全部 ${k} 个分支预测命中！额外白嫖 1 个 Target Bonus Token (共 +${k + 1})`
          : `第 ${roundIdx} 轮 · 前 ${curRejectIdx} 个命中，第 ${curRejectIdx + 1} 个被拒 → 从残差分布 norm(max(0, p−q)) 无偏重采样并冲刷后续`;
      ctx.fillText(statusText, 26, 70);

      // Prefix + k draft slots + bonus slot
      const prefixShown = stage === 2
        ? committed.slice(Math.max(0, committed.length - roundEmitted - 2), committed.length - roundEmitted)
        : committed.slice(-2);

      const boxW = 76, boxH = 38, boxGap = 8;
      let bx = 26, by = 88;

      // Draw prefix tokens
      prefixShown.forEach((tok) => {
        window.Viz.roundRect(ctx, bx, by, boxW, boxH, 6);
        ctx.fillStyle = p.bgSubtle;
        ctx.fill();
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1.2;
        ctx.stroke();
        ctx.fillStyle = p.inkSec;
        ctx.font = "600 12px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.fillText(tok, bx + boxW / 2, by + 23);
        ctx.fillStyle = p.inkMuted;
        ctx.font = "9.5px var(--font-sans)";
        ctx.fillText("已确认前缀", bx + boxW / 2, by + boxH + 13);
        bx += boxW + boxGap;
      });

      // Parallel target verification bracket during stage 1 & 2
      const draftStartX = bx;
      const verifySpanW = (k + 1) * boxW + k * boxGap;
      if (stage >= 1) {
        ctx.save();
        ctx.strokeStyle = p.indigo;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(draftStartX, by - 8);
        ctx.lineTo(draftStartX, by - 13);
        ctx.lineTo(draftStartX + verifySpanW, by - 13);
        ctx.lineTo(draftStartX + verifySpanW, by - 8);
        ctx.stroke();
        ctx.restore();
      }

      // Draw k draft slots
      for (let i = 0; i < k; i++) {
        let fill = p.amberSoft, stroke = p.amber, txtColor = p.ink, sub = `Draft d${i + 1}`;
        let struck = false;

        if (stage === 1) {
          fill = p.indigoSoft;
          stroke = p.indigo;
          sub = `验证 p/q`;
        } else if (stage === 2) {
          if (curRejectIdx === -1 || i < curRejectIdx) {
            fill = p.greenSoft;
            stroke = p.green;
            sub = "✓ 接受";
          } else if (i === curRejectIdx) {
            fill = p.coralSoft;
            stroke = p.coral;
            sub = "✗ 拒绝→重采";
          } else {
            fill = p.bgSubtle;
            stroke = p.border;
            txtColor = p.inkMuted;
            sub = "冲刷回滚";
            struck = true;
          }
        }

        window.Viz.roundRect(ctx, bx, by, boxW, boxH, 6);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = stage === 0 ? 1.5 : 1.8;
        if (stage === 0) ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = txtColor;
        ctx.font = "700 12px var(--font-mono)";
        ctx.textAlign = "center";
        const displayTok = (stage === 2 && i === curRejectIdx) ? curBonusOrResample : curDraft[i];
        ctx.fillText(displayTok, bx + boxW / 2, by + (stage === 2 && i === curRejectIdx ? 29 : 23));

        if (stage === 2 && i === curRejectIdx) {
          ctx.fillStyle = p.coral;
          ctx.font = "9.5px var(--font-mono)";
          ctx.fillText(`✗ ${curDraft[i]}`, bx + boxW / 2, by + 13);
        }
        if (struck) {
          ctx.strokeStyle = p.inkMuted;
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(bx + 10, by + boxH / 2);
          ctx.lineTo(bx + boxW - 10, by + boxH / 2);
          ctx.stroke();
        }

        ctx.fillStyle = stage === 2 && i === curRejectIdx ? p.coral : (stage === 2 && (curRejectIdx === -1 || i < curRejectIdx) ? p.green : p.inkMuted);
        ctx.font = "600 9.5px var(--font-sans)";
        ctx.fillText(sub, bx + boxW / 2, by + boxH + 13);
        bx += boxW + boxGap;
      }

      // Bonus slot (k+1)
      const bonusActive = stage === 2 && curRejectIdx === -1;
      window.Viz.roundRect(ctx, bx, by, boxW, boxH, 6);
      ctx.fillStyle = bonusActive ? p.tealSoft : p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = bonusActive ? p.teal : p.border;
      ctx.lineWidth = bonusActive ? 2 : 1.1;
      ctx.stroke();
      ctx.fillStyle = bonusActive ? p.teal : p.inkMuted;
      ctx.font = "700 12px var(--font-mono)";
      ctx.textAlign = "center";
      ctx.fillText(bonusActive ? curBonusOrResample : "+Bonus", bx + boxW / 2, by + 23);
      ctx.font = "600 9.5px var(--font-sans)";
      ctx.fillText(bonusActive ? "★ 白嫖 +1" : "全中触发", bx + boxW / 2, by + boxH + 13);

      // ── Bottom: Expected Speedup S(alpha, k, c) Curve ──────
      const cb = { x: 14, y: 186, w: 732, h: 128 };
      window.Viz.roundRect(ctx, cb.x, cb.y, cb.w, cb.h, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 11.5px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText(`端到端加速比曲线 S(α) = (1 − α^(k+1)) / ((1 − α)(k·c + 1))   [当前 k=${k}, c=${costRatio.toFixed(2)}]`, cb.x + 12, cb.y + 19);

      const padL = 44, padR = 20, padT = 28, padB = 24;
      const pw = cb.w - padL - padR;
      const ph = cb.h - padT - padB;
      const aMin = 0.30, aMax = 0.95;
      const sMax = Math.max(3.5, Math.ceil(expectedSpeedup(0.95, k, costRatio) + 0.4));

      const toX = (a) => cb.x + padL + ((a - aMin) / (aMax - aMin)) * pw;
      const toY = (s) => cb.y + padT + (1 - s / sMax) * ph;

      // 1.0x break-even line
      const y1 = toY(1.0);
      ctx.save();
      ctx.strokeStyle = p.coral;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(cb.x + padL, y1);
      ctx.lineTo(cb.x + padL + pw, y1);
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = p.coral;
      ctx.font = "600 10px var(--font-mono)";
      ctx.textAlign = "right";
      ctx.fillText("1.0×", cb.x + padL - 6, y1 + 3.5);
      ctx.textAlign = "left";
      ctx.fillText("盈亏线 (S=1.0×，低于此线反降速)", cb.x + padL + 8, y1 - 5);

      // Speedup curve
      ctx.strokeStyle = p.teal;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i <= 80; i++) {
        const a = aMin + (i / 80) * (aMax - aMin);
        const px = toX(a), py = toY(expectedSpeedup(a, k, costRatio));
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Current marker dot
      const dotX = toX(alpha), dotY = toY(sp);
      ctx.beginPath();
      ctx.arc(dotX, dotY, 6, 0, Math.PI * 2);
      ctx.fillStyle = sp >= 1.0 ? p.teal : p.coral;
      ctx.fill();
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 11px var(--font-mono)";
      ctx.textAlign = dotX > cb.x + padL + pw - 90 ? "right" : "left";
      ctx.fillText(`α=${alpha.toFixed(2)} → ${sp.toFixed(2)}×`, dotX + (dotX > cb.x + padL + pw - 90 ? -10 : 10), dotY + 4);

      // X ticks
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10px var(--font-mono)";
      ctx.textAlign = "center";
      [0.3, 0.5, 0.7, 0.8, 0.9, 0.95].forEach((tk) => {
        ctx.fillText(`α=${tk}`, toX(tk), cb.y + padT + ph + 14);
      });
    }

    function stopAuto() {
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
      }
      if (autoBtn) {
        autoBtn.textContent = "▶ 自动演示";
        autoBtn.classList.remove("primary");
      }
    }

    nextBtn?.addEventListener("click", () => { stopAuto(); advance(); });
    autoBtn?.addEventListener("click", () => {
      if (autoTimer) stopAuto();
      else {
        autoBtn.textContent = "⏸ 暂停";
        autoBtn.classList.add("primary");
        autoTimer = setInterval(advance, 850);
      }
    });
    resetBtn?.addEventListener("click", () => {
      stopAuto();
      rngState = 1337;
      roundIdx = 1;
      totalEmitted = 0;
      totalRounds = 0;
      committed = ["def", "fast", "_decode"];
      prepareNewRound();
      stage = 0;
      draw();
    });

    alphaSlider?.addEventListener("input", () => { alpha = parseFloat(alphaSlider.value); draw(); });
    kSlider?.addEventListener("input", () => {
      k = parseInt(kSlider.value, 10);
      prepareNewRound();
      stage = 0;
      draw();
    });
    cSlider?.addEventListener("input", () => { costRatio = parseFloat(cSlider.value); draw(); });

    prepareNewRound();
    stage = 2;
    commitCurrentRound();
    draw();
    window.Viz.onThemeChange(draw);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initKVCacheViz();
    initSpecViz();
  });
})();
