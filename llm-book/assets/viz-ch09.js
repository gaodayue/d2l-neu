/* ==========================================================================
   Chapter 9 Interactive Visualization
   - Viz 9A (#viz-parallel): 3D Parallelism Sharding & Collective Comm Explorer
     Modes: DDP | FSDP / ZeRO-3 | Tensor Parallel (Megatron) | Pipeline (GPipe vs 1F1B)
   ========================================================================== */
(function () {
  function initParallelExplorer() {
    const root = document.getElementById("viz-parallel");
    if (!root || !window.Viz) return;

    const modeBtns = root.querySelectorAll("[data-par-mode]");
    const wBtns = root.querySelectorAll("[data-par-w]");
    const mControlWrap = document.getElementById("par-m-wrap");
    const mInput = document.getElementById("par-m");
    const mVal = document.getElementById("par-m-val");
    const animBtn = document.getElementById("par-anim");
    const canvas = document.getElementById("par-canvas");

    const mLabel1 = document.getElementById("par-ml-1");
    const mVal1 = document.getElementById("par-mv-1");
    const mLabel2 = document.getElementById("par-ml-2");
    const mVal2 = document.getElementById("par-mv-2");
    const mLabel3 = document.getElementById("par-ml-3");
    const mVal3 = document.getElementById("par-mv-3");
    const mLabel4 = document.getElementById("par-ml-4");
    const mVal4 = document.getElementById("par-mv-4");

    let mode = "ddp";
    let W = 4;
    let M = 8;
    let phase = 0;
    let playing = false;
    let timer = null;

    function stopAnim() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      playing = false;
      animBtn.textContent = "▶ 演示通信/流水线";
      animBtn.classList.remove("active");
    }

    function drawGpuCards(ctx, p, w, h, opts) {
      const count = W;
      const marginX = 24;
      const gap = count === 8 ? 8 : 14;
      const cardW = (w - marginX * 2 - gap * (count - 1)) / count;
      const cardY = opts.cardY || 56;
      const cardH = opts.cardH || 190;

      // Top title banner
      ctx.fillStyle = p.ink;
      ctx.font = "700 13px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(opts.title, marginX, 26);
      ctx.fillStyle = p.inkMuted;
      ctx.font = "11.5px var(--font-sans), sans-serif";
      ctx.fillText(opts.subtitle, marginX, 43);

      const cards = [];
      for (let r = 0; r < count; r++) {
        const x = marginX + r * (cardW + gap);
        window.Viz.roundRect(ctx, x, cardY, cardW, cardH, 9);
        ctx.fillStyle = p.surface;
        ctx.fill();
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1.4;
        ctx.stroke();

        // Card header
        ctx.fillStyle = p.bgSubtle;
        window.Viz.roundRect(ctx, x + 1, cardY + 1, cardW - 2, 24, 8);
        ctx.fill();
        ctx.fillStyle = p.ink;
        ctx.font = count === 8 ? "700 10.5px JetBrains Mono, monospace" : "700 12px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`GPU ${r}`, x + cardW / 2, cardY + 17);

        cards.push({ x, y: cardY, w: cardW, h: cardH, cx: x + cardW / 2 });
      }
      return cards;
    }

    function drawMemBlock(ctx, x, y, bw, bh, fill, label, textColor, dashed, borderCol) {
      ctx.save();
      if (dashed) ctx.setLineDash([4, 3]);
      window.Viz.roundRect(ctx, x, y, bw, bh, 5);
      ctx.fillStyle = fill;
      ctx.fill();
      if (borderCol) {
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
      ctx.restore();
      if (label && bh >= 16) {
        ctx.fillStyle = textColor;
        ctx.font = bw < 74 ? "600 9.5px JetBrains Mono, monospace" : "600 11px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(label, x + bw / 2, y + bh / 2 + 4);
      }
    }

    function renderDDP(ctx, p, w, h) {
      const cards = drawGpuCards(ctx, p, w, h, {
        title: `DDP（数据并行 · W=${W}）：全量复制模型态，反向结束执行 Ring AllReduce 同步梯度`,
        subtitle: "优点：通信可与反向计算重叠；致命短板：每张卡必须装下 100% 权重 + 梯度 + 优化器状态 (16P 字节)",
        cardY: 58,
        cardH: 196,
      });

      const activeRingEdge = phase % W;
      cards.forEach((c, r) => {
        const ix = c.x + 7, iw = c.w - 14;
        drawMemBlock(ctx, ix, c.y + 34, iw, 30, p.blue, W === 8 ? "W 100%" : "Weights (100%)", "#fff");
        drawMemBlock(ctx, ix, c.y + 70, iw, 30, p.indigo, W === 8 ? "G 100%" : "Grads (100%)", "#fff");
        drawMemBlock(ctx, ix, c.y + 106, iw, 44, p.amber, W === 8 ? "Opt 100%" : "AdamW (100%)", p.dark ? "#111827" : "#1a1d24");
        drawMemBlock(ctx, ix, c.y + 156, iw, 28, p.tealSoft, W === 8 ? `Act 1/${W}` : `Data Shard ${r}`, p.teal, false, p.teal);
      });

      // Ring AllReduce bus at bottom
      const busY = 286;
      window.Viz.roundRect(ctx, 24, busY - 12, w - 48, 88, 10);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText("集合通信原语：Ring AllReduce = ReduceScatter + AllGather", 38, busY + 10);

      for (let r = 0; r < W; r++) {
        const from = cards[r];
        const to = cards[(r + 1) % W];
        const isHi = playing && r === activeRingEdge;
        const col = isHi ? p.coral : p.blue;
        if (r < W - 1) {
          window.Viz.drawArrow(ctx, from.cx + 12, busY + 34, to.cx - 12, busY + 34, col, isHi ? 3 : 2, 8);
        } else {
          // Wrap-around return arc from last GPU back to GPU 0
          ctx.save();
          ctx.strokeStyle = col;
          ctx.lineWidth = isHi ? 2.8 : 1.8;
          ctx.beginPath();
          ctx.moveTo(from.cx, busY + 42);
          ctx.lineTo(from.cx, busY + 56);
          ctx.lineTo(to.cx, busY + 56);
          ctx.lineTo(to.cx, busY + 42);
          ctx.stroke();
          ctx.restore();
          window.Viz.drawArrow(ctx, to.cx, busY + 48, to.cx, busY + 39, col, isHi ? 2.8 : 1.8, 7);
        }
        ctx.fillStyle = p.inkSec;
        ctx.font = "600 10.5px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`R${r}`, from.cx, busY + 38);
      }

      const ringCoeff = (2 * (W - 1)) / W;
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11.5px JetBrains Mono, monospace";
      ctx.textAlign = "right";
      ctx.fillText(`每卡流量 = 2(W-1)/W · 2P = ${ringCoeff.toFixed(2)} × 2P`, w - 38, busY + 10);

      // Update metrics (7B model reference: 16P = 112 GB, 2P = 14 GB)
      mLabel1.textContent = "7B 单卡常驻态 (16P)";
      mVal1.textContent = "112.0 GB (无缩减)";
      mVal1.className = "viz-metric-value coral";
      mLabel2.textContent = "每步梯度通信量";
      mVal2.textContent = `${(ringCoeff * 14).toFixed(1)} GB/卡`;
      mVal2.className = "viz-metric-value accent";
      mLabel3.textContent = "通信公式";
      mVal3.textContent = `2(W-1)/W · 2P`;
      mVal3.className = "viz-metric-value";
      mLabel4.textContent = "最佳适用域";
      mVal4.textContent = "跨机 / 机内 (模型能装下)";
      mVal4.className = "viz-metric-value teal";
    }

    function renderFSDP(ctx, p, w, h) {
      const isGatherPhase = phase % 2 === 0;
      const cards = drawGpuCards(ctx, p, w, h, {
        title: `FSDP / ZeRO-3（全分片数据并行 · W=${W}）：权重、梯度、优化器全部 1/${W} 分片`,
        subtitle: "前向/反向按层 AllGather 临时拼装权重，算完即释；反向 ReduceScatter 仅保留本地 1/W 梯度",
        cardY: 58,
        cardH: 196,
      });

      cards.forEach((c, r) => {
        const ix = c.x + 7, iw = c.w - 14;
        // Transient AllGather buffer
        drawMemBlock(
          ctx,
          ix,
          c.y + 34,
          iw,
          36,
          isGatherPhase ? p.tealSoft : p.bgSubtle,
          W === 8 ? "L_i Temp" : isGatherPhase ? "AllGather 层权重" : "算完已释放",
          isGatherPhase ? p.teal : p.inkMuted,
          true,
          isGatherPhase ? p.teal : p.border
        );

        // Sharded persistent state (shrunk visually!)
        const shardH = Math.max(18, Math.round(48 / Math.sqrt(W / 2)));
        drawMemBlock(ctx, ix, c.y + 82, iw, 22, p.blue, W === 8 ? `W_${r}` : `W Shard 1/${W}`, "#fff");
        drawMemBlock(ctx, ix, c.y + 110, iw, 22, p.indigo, W === 8 ? `G_${r}` : `G Shard 1/${W}`, "#fff");
        drawMemBlock(ctx, ix, c.y + 138, iw, shardH, p.amber, W === 8 ? `Opt_${r}` : `AdamW 1/${W}`, p.dark ? "#111827" : "#1a1d24");

        ctx.fillStyle = p.green;
        ctx.font = "700 10px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`省 ${W}× 静态显存`, c.cx, c.y + c.h - 10);
      });

      // Two-phase collective bus
      const busY = 286;
      window.Viz.roundRect(ctx, 24, busY - 12, w - 48, 88, 10);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = isGatherPhase ? p.teal : p.coral;
      ctx.font = "700 12px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(
        isGatherPhase
          ? "阶段 ① AllGather (前向 & 反向各 1 次)：从各卡拉取本层 1/W 权重分片 → 拼装完整层"
          : "阶段 ② ReduceScatter (反向 1 次)：归约本层全量梯度，每卡只收回属于自己的 1/W 分片",
        38,
        busY + 12
      );

      for (let r = 0; r < W - 1; r++) {
        const c1 = cards[r], c2 = cards[r + 1];
        const col = isGatherPhase ? p.teal : p.coral;
        window.Viz.drawArrow(ctx, c1.cx + 8, busY + 42, c2.cx - 8, busY + 42, col, 2.2, 8);
        window.Viz.drawArrow(ctx, c2.cx - 8, busY + 56, c1.cx + 8, busY + 56, col, 2.2, 8);
      }

      const fsdpCoeff = (3 * (W - 1)) / W; // 2 AllGather (fwd+bwd) + 1 ReduceScatter = 3(W-1)/W * 2P
      const staticPerGpu = 112 / W;

      mLabel1.textContent = "7B 单卡常驻态 (16P/W)";
      mVal1.textContent = `${staticPerGpu.toFixed(1)} GB (${W}× 缩减)`;
      mVal1.className = "viz-metric-value teal";
      mLabel2.textContent = "每步总通信量 (重分片)";
      mVal2.textContent = `${(fsdpCoeff * 14).toFixed(1)} GB (1.5× DDP)`;
      mVal2.className = "viz-metric-value accent";
      mLabel3.textContent = "单层预取隐藏条件";
      mVal3.textContent = "T ≥ T* (大 Batch 重叠)";
      mVal3.className = "viz-metric-value";
      mLabel4.textContent = "通信原语拆解";
      mVal4.textContent = "2×AllGather + 1×RS";
      mVal4.className = "viz-metric-value";
    }

    function renderTP(ctx, p, w, h) {
      const isFwd = phase % 2 === 0;
      const cards = drawGpuCards(ctx, p, w, h, {
        title: `Megatron Tensor Parallelism（张量并行 · t=${W}）：切分单层权重矩阵，激活实时同步`,
        subtitle: "ColumnParallel(按列切 W₁) → 本地 GeLU(零通信!) → RowParallel(按行切 W₂) → 仅需 1 次前向 AllReduce",
        cardY: 58,
        cardH: 196,
      });

      cards.forEach((c, r) => {
        const ix = c.x + 7, iw = c.w - 14;
        drawMemBlock(ctx, ix, c.y + 32, iw, 24, p.bgSubtle, W === 8 ? "X 复制" : "输入 X (广播 f)", p.inkSec, false, p.border);
        drawMemBlock(ctx, ix, c.y + 62, iw, 34, p.blue, W === 8 ? `Col W₁/${W}` : `Col W₁[:, ${r}]`, "#fff");
        drawMemBlock(ctx, ix, c.y + 102, iw, 24, p.tealSoft, W === 8 ? "SiLU ✓" : "GeLU/SiLU (0 通信)", p.teal, false, p.teal);
        drawMemBlock(ctx, ix, c.y + 132, iw, 34, p.indigo, W === 8 ? `Row W₂/${W}` : `Row W₂[${r}, :]`, "#fff");
        ctx.fillStyle = p.inkMuted;
        ctx.font = "600 10px JetBrains Mono, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`Partial Y_${r}`, c.cx, c.y + 183);
      });

      // NVLink AllReduce Fabric
      const busY = 286;
      window.Viz.roundRect(ctx, 24, busY - 8, w - 48, 86, 10);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = isFwd ? p.blue : p.coral;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      // Draw dense NVLink AllReduce bar cleanly ABOVE the caption text so vertical arrows never cross text!
      const lineY = busY + 18;
      ctx.strokeStyle = isFwd ? p.blue : p.coral;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(cards[0].cx, lineY);
      ctx.lineTo(cards[W - 1].cx, lineY);
      ctx.stroke();

      cards.forEach((c) => {
        if (isFwd) {
          window.Viz.drawArrow(ctx, c.cx, c.y + c.h + 2, c.cx, lineY - 3, p.blue, 2, 7);
        } else {
          window.Viz.drawArrow(ctx, c.cx, lineY - 3, c.cx, c.y + c.h + 2, p.coral, 2, 7);
        }
      });

      ctx.fillStyle = isFwd ? p.blue : p.coral;
      ctx.font = "700 11.5px var(--font-sans), sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(
        isFwd
          ? "前向算子 g：RowParallel 后仅需 1 次 AllReduce(Y₀ + … + Y_{t-1}) — 走机内 NVLink!"
          : "反向共轭算子 f：进入 ColumnParallel 前对 dX 执行 1 次 AllReduce — 每层共 4 次 AllReduce",
        w / 2,
        busY + 44
      );

      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11px JetBrains Mono, monospace";
      ctx.textAlign = "center";
      ctx.fillText("NVLink / NVSwitch 高速域 (450 GB/s 单向 · 切忌跨 IB 网络)", w / 2, busY + 64);

      // Compute exact rho_TP for 7B layer on NVLink vs IB
      const P_L = 200e6, D = 4096, e = 2, effF = 400e12;
      const rhoNV = (4 / 3) * (W - 1) * D * e * effF / (P_L * 450e9);
      const rhoIB = (4 / 3) * (W - 1) * D * e * effF / (P_L * 50e9);

      mLabel1.textContent = "每卡权重与计算";
      mVal1.textContent = `严格 1/${W} (${(100 / W).toFixed(0)}%)`;
      mVal1.className = "viz-metric-value teal";
      mLabel2.textContent = "每层 AllReduce 次数";
      mVal2.textContent = "4 次 (Attn 2 + MLP 2)";
      mVal2.className = "viz-metric-value accent";
      mLabel3.textContent = "机内 NVLink 通信比 ρ";
      mVal3.textContent = `${rhoNV.toFixed(2)}× (高效)`;
      mVal3.className = "viz-metric-value teal";
      mLabel4.textContent = "若跨机 IB 通信比 ρ";
      mVal4.textContent = `${rhoIB.toFixed(2)}× (阻塞!)`;
      mVal4.className = "viz-metric-value coral";
    }

    function renderPipeline(ctx, p, w, h) {
      const P = W;
      // Forward = 1 unit, Backward = 2 units (realistic B ≈ 2F)
      const F_T = 1, B_T = 2;
      const totalSlots = (M + P - 1) * (F_T + B_T);
      const bubbleFrac = (P - 1) / (P - 1 + M);

      // Build GPipe schedule: each stage s runs F_0..F_{M-1}, then B_0..B_{M-1}
      const gpipe = Array.from({ length: P }, () => []);
      for (let s = 0; s < P; s++) {
        for (let m = 0; m < M; m++) {
          const tF = s * F_T + m * F_T;
          gpipe[s].push({ type: "F", m, start: tF, dur: F_T });
        }
        const bStartBase = (P - 1) * F_T + M * F_T;
        for (let m = 0; m < M; m++) {
          const tB = bStartBase + (P - 1 - s) * B_T + m * B_T;
          gpipe[s].push({ type: "B", m, start: tB, dur: B_T });
        }
      }

      // Build exact 1F1B schedule:
      // Stage s runs warmup of (P - 1 - s) forwards, then enters steady 1F1B, then cooldown backwards.
      // Dependency-respecting discrete event schedule (F_m on s needs F_m on s-1; B_m on s needs B_m on s+1 & F_m on s)
      const onef1b = Array.from({ length: P }, () => []);
      const fEnd = Array.from({ length: P }, () => Array(M).fill(0));
      const bEnd = Array.from({ length: P }, () => Array(M).fill(0));
      const stageBusy = Array(P).fill(0);
      const nextF = Array(P).fill(0);
      const nextB = Array(P).fill(0);

      // Greedy dependency-driven 1F1B simulator (exact non-overlapping timeline)
      let scheduled = 0;
      const totalOps = 2 * P * M;
      for (let guard = 0; guard < 1000 && scheduled < totalOps; guard++) {
        let progressed = false;
        // Pick earliest ready operation across stages; on ties prefer B if warmup completed
        let best = null;
        for (let s = 0; s < P; s++) {
          const warmupCount = Math.min(M, P - s); // number of F before first B
          const fIdx = nextF[s];
          const bIdx = nextB[s];

          // Can run B[bIdx] on stage s?
          let canB = false, bReady = Infinity;
          if (bIdx < M && bIdx < fIdx) {
            const depF = fEnd[s][bIdx];
            const depNextStage = s === P - 1 ? depF : (bEnd[s + 1][bIdx] || Infinity);
            if (depNextStage < Infinity) {
              canB = true;
              bReady = Math.max(stageBusy[s], depF, depNextStage);
            }
          }

          // Can run F[fIdx] on stage s?
          let canF = false, fReady = Infinity;
          const inFlight = fIdx - bIdx;
          if (fIdx < M && inFlight < warmupCount) {
            const depPrev = s === 0 ? 0 : (fEnd[s - 1][fIdx] || Infinity);
            if (depPrev < Infinity) {
              canF = true;
              fReady = Math.max(stageBusy[s], depPrev);
            }
          }

          // Choose between B and F for stage s
          let choice = null;
          if (canB && (!canF || bReady <= fReady)) {
            choice = { s, type: "B", m: bIdx, start: bReady, dur: B_T };
          } else if (canF) {
            choice = { s, type: "F", m: fIdx, start: fReady, dur: F_T };
          }
          if (choice && (!best || choice.start < best.start || (choice.start === best.start && choice.type === "B" && best.type === "F"))) {
            best = choice;
          }
        }
        if (!best) break;
        onef1b[best.s].push(best);
        stageBusy[best.s] = best.start + best.dur;
        if (best.type === "F") {
          fEnd[best.s][best.m] = best.start + best.dur;
          nextF[best.s]++;
        } else {
          bEnd[best.s][best.m] = best.start + best.dur;
          nextB[best.s]++;
        }
        scheduled++;
        progressed = true;
        if (!progressed) break;
      }

      const maxTime = Math.max(
        totalSlots,
        ...gpipe.flat().map((o) => o.start + o.dur),
        ...onef1b.flat().map((o) => o.start + o.dur)
      );

      const padL = 74, padR = 92;
      const trackW = w - padL - padR;
      const pxPerUnit = trackW / maxTime;
      const playCursor = playing ? (phase % (maxTime + 1)) : maxTime;

      ctx.fillStyle = p.ink;
      ctx.font = "700 13px var(--font-sans), sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(`Pipeline Parallelism (P=${P} 阶段, M=${M} 微批次)：GPipe vs 1F1B 甘特图对比`, 20, 24);

      // Legend
      const legY = 40;
      const legItems = [
        [p.blue, "Forward (F, 1t)"],
        [p.coral, "Backward (B, 2t)"],
        [p.bgSubtle, "Bubble 空转气泡"],
      ];
      let lx = 20;
      legItems.forEach(([col, txt]) => {
        window.Viz.roundRect(ctx, lx, legY - 9, 12, 11, 3);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = p.border;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = p.inkSec;
        ctx.font = "600 11px var(--font-sans), sans-serif";
        ctx.fillText(txt, lx + 16, legY);
        lx += ctx.measureText(txt).width + 32;
      });

      function drawGantt(yTop, title, sched, memFn, accentCol) {
        const rowH = P === 8 ? 14 : P === 4 ? 26 : 36;
        const rowGap = P === 8 ? 3 : 5;
        ctx.fillStyle = accentCol;
        ctx.font = "700 12px var(--font-sans), sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(title, 20, yTop);

        ctx.fillStyle = p.inkMuted;
        ctx.font = "600 10.5px var(--font-sans), sans-serif";
        ctx.textAlign = "right";
        ctx.fillText("峰值在途激活", w - 18, yTop);

        for (let s = 0; s < P; s++) {
          const ry = yTop + 8 + s * (rowH + rowGap);
          // Bubble track background
          window.Viz.roundRect(ctx, padL, ry, trackW, rowH, 4);
          ctx.fillStyle = p.bgSubtle;
          ctx.fill();
          ctx.strokeStyle = p.grid;
          ctx.lineWidth = 1;
          ctx.stroke();

          // Stage label
          ctx.fillStyle = p.inkSec;
          ctx.font = P === 8 ? "600 10px JetBrains Mono, monospace" : "600 11px JetBrains Mono, monospace";
          ctx.textAlign = "right";
          ctx.fillText(`Stage ${s}`, padL - 8, ry + rowH / 2 + 4);

          // Draw F / B blocks
          sched[s].forEach((op) => {
            if (op.start >= playCursor) return;
            const visDur = Math.min(op.dur, playCursor - op.start);
            const bx = padL + op.start * pxPerUnit;
            const bw = Math.max(2, visDur * pxPerUnit - 1.2);
            window.Viz.roundRect(ctx, bx, ry + 1, bw, rowH - 2, 3);
            ctx.fillStyle = op.type === "F" ? p.blue : p.coral;
            ctx.fill();
            if (bw >= 12 && rowH >= 16) {
              ctx.fillStyle = "#ffffff";
              ctx.font = bw < 18 || P === 8 ? "700 8.5px JetBrains Mono, monospace" : "700 10px JetBrains Mono, monospace";
              ctx.textAlign = "center";
              ctx.fillText(`${op.type}${op.m}`, bx + bw / 2, ry + rowH / 2 + 3.5);
            }
          });

          // Peak activation memory badge on right
          const memCount = memFn(s);
          ctx.fillStyle = memCount === M && M > P ? p.coral : p.teal;
          ctx.font = P === 8 ? "700 9.5px JetBrains Mono, monospace" : "700 11px JetBrains Mono, monospace";
          ctx.textAlign = "right";
          ctx.fillText(`${memCount} 份`, w - 18, ry + rowH / 2 + 4);
        }
      }

      drawGantt(64, "① GPipe：先跑完所有 M 个 Forward，再跑所有 Backward（Stage 0 必须缓存全部 M 份激活）", gpipe, () => M, p.coral);
      drawGantt(224, "② 1F1B：预热后严格一前向一反向交替（气泡完全相同，但 Stage s 峰值激活仅 P - s 份！）", onef1b, (s) => Math.min(M, P - s), p.teal);

      // Update metrics
      mLabel1.textContent = "气泡率 (P-1)/(P-1+M)";
      mVal1.textContent = `${(bubbleFrac * 100).toFixed(1)}% (两者相同!)`;
      mVal1.className = "viz-metric-value accent";
      mLabel2.textContent = "GPipe 峰值激活 (Stage 0)";
      mVal2.textContent = `${M} 份微批次`;
      mVal2.className = "viz-metric-value coral";
      mLabel3.textContent = "1F1B 峰值激活 (Stage 0)";
      mVal3.textContent = `${Math.min(M, P)} 份 (${(M / Math.min(M, P)).toFixed(1)}× 节省)`;
      mVal3.className = "viz-metric-value teal";
      mLabel4.textContent = "每步总时间跨度";
      mVal4.textContent = `${maxTime} 单位 (F=1, B=2)`;
      mVal4.className = "viz-metric-value";
    }

    function render() {
      const p = window.Viz.palette();
      M = parseInt(mInput.value, 10) || 8;
      mVal.textContent = String(M);
      mControlWrap.style.display = mode === "pp" ? "inline-flex" : "none";

      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 385);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      if (mode === "ddp") renderDDP(ctx, p, w, h);
      else if (mode === "fsdp") renderFSDP(ctx, p, w, h);
      else if (mode === "tp") renderTP(ctx, p, w, h);
      else renderPipeline(ctx, p, w, h);
    }

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAnim();
        modeBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        mode = btn.dataset.parMode;
        phase = 0;
        render();
      });
    });

    wBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAnim();
        wBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        W = parseInt(btn.dataset.parW, 10) || 4;
        phase = 0;
        render();
      });
    });

    mInput.addEventListener("input", () => {
      phase = 0;
      render();
    });

    animBtn.addEventListener("click", () => {
      if (playing) {
        stopAnim();
        render();
        return;
      }
      playing = true;
      phase = 0;
      animBtn.textContent = "⏸ 暂停演示";
      animBtn.classList.add("active");
      const intervalMs = mode === "pp" ? 180 : 900;
      timer = setInterval(() => {
        phase++;
        render();
      }, intervalMs);
      render();
    });

    window.Viz.onThemeChange(render);
    render();
  }

  document.addEventListener("DOMContentLoaded", initParallelExplorer);
})();
