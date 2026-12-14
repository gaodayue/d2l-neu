/* ==========================================================================
   Chapter 12 Interactive Visualizations
   - Viz 12A (#viz-batching): Static vs Iteration-Level Continuous Batching
   - Viz 12B (#viz-paged):    PagedAttention Virtual-to-Physical KV Allocator
   ========================================================================== */
(function () {
  /* ── Viz 12A: Static vs Continuous Batching Timeline ──────── */
  function initBatchingViz() {
    const root = document.getElementById("viz-batching");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("batch-canvas");
    const playBtn = document.getElementById("batch-play-btn");
    const stepBtn = document.getElementById("batch-step-btn");
    const resetBtn = document.getElementById("batch-reset-btn");

    const mTps = document.getElementById("batch-m-tps");
    const mLat = document.getElementById("batch-m-lat");
    const mUtil = document.getElementById("batch-m-util");
    const mSteps = document.getElementById("batch-m-steps");

    const NUM_SLOTS = 4;
    const STEP_MS = 25; // 25ms per iteration
    // 8 heterogeneous requests (lengths 3..18 tokens)
    const REQS = [
      { id: "R0", len: 4, colorIdx: 0 },
      { id: "R1", len: 17, colorIdx: 1 },
      { id: "R2", len: 6, colorIdx: 2 },
      { id: "R3", len: 10, colorIdx: 3 },
      { id: "R4", len: 14, colorIdx: 4 },
      { id: "R5", len: 3, colorIdx: 5 },
      { id: "R6", len: 18, colorIdx: 0 },
      { id: "R7", len: 8, colorIdx: 2 },
    ];

    function buildSchedule(mode) {
      // Returns slotSegments[slot] = [{ reqId, start, end, len, colorIdx, isBubble }]
      const segs = Array.from({ length: NUM_SLOTS }, () => []);
      const finishTimes = [];
      let totalSteps = 0;
      let activeCells = 0;

      if (mode === "static") {
        let t = 0;
        for (let b = 0; b < REQS.length; b += NUM_SLOTS) {
          const group = REQS.slice(b, b + NUM_SLOTS);
          const maxLen = Math.max(...group.map((r) => r.len));
          group.forEach((r, s) => {
            segs[s].push({ reqId: r.id, start: t, end: t + r.len, colorIdx: r.colorIdx, isBubble: false });
            if (r.len < maxLen) {
              segs[s].push({ reqId: "BUBBLE", start: t + r.len, end: t + maxLen, colorIdx: -1, isBubble: true });
            }
            activeCells += r.len;
            // In non-streaming/batch-barrier static batching, request waits until batch completes or finishes at t+r.len
            finishTimes.push(t + maxLen);
          });
          t += maxLen;
        }
        totalSteps = t;
      } else {
        const slotFreeAt = Array(NUM_SLOTS).fill(0);
        REQS.forEach((r) => {
          // Pick earliest available slot
          let bestS = 0;
          for (let s = 1; s < NUM_SLOTS; s++) {
            if (slotFreeAt[s] < slotFreeAt[bestS]) bestS = s;
          }
          const st = slotFreeAt[bestS];
          segs[bestS].push({ reqId: r.id, start: st, end: st + r.len, colorIdx: r.colorIdx, isBubble: false });
          slotFreeAt[bestS] = st + r.len;
          activeCells += r.len;
          finishTimes.push(st + r.len);
        });
        totalSteps = Math.max(...slotFreeAt);
        // Trailing idle slots only at very end drain
        for (let s = 0; s < NUM_SLOTS; s++) {
          if (slotFreeAt[s] < totalSteps) {
            segs[s].push({ reqId: "DRAIN", start: slotFreeAt[s], end: totalSteps, colorIdx: -1, isBubble: true });
          }
        }
      }

      const totalTokens = REQS.reduce((acc, r) => acc + r.len, 0);
      const utilPct = (100 * activeCells) / (totalSteps * NUM_SLOTS);
      const tps = totalTokens / ((totalSteps * STEP_MS) / 1000);
      const avgLatMs = (finishTimes.reduce((a, b) => a + b, 0) / finishTimes.length) * STEP_MS;
      return { segs, totalSteps, utilPct, tps, avgLatMs };
    }

    const schedStatic = buildSchedule("static");
    const schedCont = buildSchedule("continuous");
    const MAX_T = schedStatic.totalSteps;

    let curT = MAX_T;
    let timer = null;

    function drawTimeline(ctx, p, box, title, badgeText, badgeColor, sched, tNow) {
      const colors = [p.blue, p.indigo, p.teal, p.amber, p.coral, p.purple];
      const { x, y, w, h } = box;
      window.Viz.roundRect(ctx, x, y, w, h, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12.5px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText(title, x + 12, y + 21);

      ctx.fillStyle = badgeColor;
      ctx.font = "700 11px var(--font-mono)";
      ctx.textAlign = "right";
      ctx.fillText(badgeText, x + w - 12, y + 21);

      const padL = 56, padR = 16, padT = 32, padB = 22;
      const pw = w - padL - padR;
      const ph = h - padT - padB;
      const rowH = ph / NUM_SLOTS;
      const cellW = pw / MAX_T;

      // Vertical grid lines every 5 steps
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      for (let t = 0; t <= MAX_T; t += 5) {
        const gx = x + padL + t * cellW;
        ctx.beginPath();
        ctx.moveTo(gx, y + padT);
        ctx.lineTo(gx, y + padT + ph);
        ctx.stroke();
        ctx.fillStyle = p.inkMuted;
        ctx.font = "10px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.fillText(`t=${t}`, gx, y + padT + ph + 14);
      }

      // Rows
      for (let s = 0; s < NUM_SLOTS; s++) {
        const ry = y + padT + s * rowH;
        ctx.fillStyle = p.inkSec;
        ctx.font = "600 10.5px var(--font-mono)";
        ctx.textAlign = "right";
        ctx.fillText(`Slot ${s}`, x + padL - 8, ry + rowH / 2 + 4);

        sched.segs[s].forEach((seg) => {
          const visEnd = Math.min(seg.end, tNow);
          if (visEnd <= seg.start) return;
          const sx = x + padL + seg.start * cellW + 1;
          const sw = Math.max(2, (visEnd - seg.start) * cellW - 2);
          const sy = ry + 3;
          const sh = rowH - 6;

          window.Viz.roundRect(ctx, sx, sy, sw, sh, 4);
          if (seg.isBubble) {
            ctx.fillStyle = p.dark ? "rgba(111,124,148,0.22)" : "rgba(148,163,184,0.28)";
            ctx.fill();
            ctx.strokeStyle = p.border;
            ctx.setLineDash([3, 2]);
            ctx.stroke();
            ctx.setLineDash([]);
            if (sw > 44) {
              ctx.fillStyle = p.inkMuted;
              ctx.font = "600 9.5px var(--font-mono)";
              ctx.textAlign = "center";
              ctx.fillText("IDLE BUBBLE", sx + sw / 2, sy + sh / 2 + 3.5);
            }
          } else {
            ctx.fillStyle = colors[seg.colorIdx % colors.length];
            ctx.globalAlpha = 0.88;
            ctx.fill();
            ctx.globalAlpha = 1;
            if (sw > 26) {
              ctx.fillStyle = "#ffffff";
              ctx.font = "700 10.5px var(--font-mono)";
              ctx.textAlign = "center";
              ctx.fillText(`${seg.reqId} (${seg.end - seg.start})`, sx + sw / 2, sy + sh / 2 + 3.5);
            }
          }
        });
      }

      // Completion finish line
      const finX = x + padL + sched.totalSteps * cellW;
      ctx.save();
      ctx.strokeStyle = badgeColor;
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(finX, y + padT - 4);
      ctx.lineTo(finX, y + padT + ph + 2);
      ctx.stroke();
      ctx.restore();

      // Current playhead
      const headX = x + padL + Math.min(tNow, MAX_T) * cellW;
      ctx.strokeStyle = p.ink;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(headX, y + padT - 3);
      ctx.lineTo(headX, y + padT + ph + 3);
      ctx.stroke();
    }

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 344);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      drawTimeline(
        ctx,
        p,
        { x: 10, y: 10, w: 740, h: 156 },
        "Static Batching (请求级静态批处理：木桶效应产生大量灰色 GPU 气泡)",
        `完成=${schedStatic.totalSteps} 步 · 利用率 ${schedStatic.utilPct.toFixed(1)}%`,
        p.coral,
        schedStatic,
        curT
      );

      drawTimeline(
        ctx,
        p,
        { x: 10, y: 178, w: 740, h: 156 },
        "Continuous Batching (迭代级连续批处理：槽位释放即刻无缝插队)",
        `完成=${schedCont.totalSteps} 步 · 利用率 ${schedCont.utilPct.toFixed(1)}%`,
        p.teal,
        schedCont,
        curT
      );

      if (mTps) mTps.textContent = `${schedStatic.tps.toFixed(0)} → ${schedCont.tps.toFixed(0)} tok/s`;
      if (mLat) mLat.textContent = `${schedStatic.avgLatMs.toFixed(0)} → ${schedCont.avgLatMs.toFixed(0)} ms`;
      if (mUtil) mUtil.textContent = `${schedStatic.utilPct.toFixed(1)}% → ${schedCont.utilPct.toFixed(1)}%`;
      if (mSteps) mSteps.textContent = `t=${curT} (${schedStatic.totalSteps} vs ${schedCont.totalSteps} 步)`;
    }

    function stopPlay() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (playBtn) {
        playBtn.textContent = "▶ 播放对比";
        playBtn.classList.remove("primary");
      }
    }

    playBtn?.addEventListener("click", () => {
      if (timer) stopPlay();
      else {
        if (curT >= MAX_T) curT = 0;
        playBtn.textContent = "⏸ 暂停";
        playBtn.classList.add("primary");
        timer = setInterval(() => {
          if (curT < MAX_T) {
            curT += 1;
            draw();
          } else {
            stopPlay();
          }
        }, 160);
      }
    });

    stepBtn?.addEventListener("click", () => {
      stopPlay();
      curT = curT < MAX_T ? curT + 1 : 0;
      draw();
    });

    resetBtn?.addEventListener("click", () => {
      stopPlay();
      curT = 0;
      draw();
    });

    draw();
    window.Viz.onThemeChange(draw);
  }

  /* ── Viz 12B: PagedAttention Virtual-to-Physical KV Allocator ─ */
  function initPagedViz() {
    const root = document.getElementById("viz-paged");
    if (!root || !window.Viz) return;

    const canvas = document.getElementById("paged-canvas");
    const addBtn = document.getElementById("paged-add-btn");
    const decodeBtn = document.getElementById("paged-decode-btn");
    const freeBtn = document.getElementById("paged-free-btn");
    const cowBtn = document.getElementById("paged-cow-btn");
    const resetBtn = document.getElementById("paged-reset-btn");

    const mUsed = document.getElementById("paged-m-used");
    const mSaved = document.getElementById("paged-m-saved");
    const mContigWaste = document.getElementById("paged-m-cwaste");
    const mPagedWaste = document.getElementById("paged-m-pwaste");

    const POOL_SIZE = 24;
    const BLOCK_SIZE = 4; // 4 tokens per visual KV block so allocations happen visibly
    const MAX_RESERVE = 24; // contiguous reservation tokens per request

    let prefixCaching = true;
    let nextReqLetter = 0;
    let statusBanner = "已启用 Prefix Caching (CoW)：所有共享 System Prompt 的请求指向同一物理块 P0、P1";

    // Physical block state: { ref: int, owner: string|null, shared: bool, filled: int }
    let pool = [];
    let freeList = [];
    let sharedPrefixBlocks = []; // [bid0, bid1] when prefixCaching enabled
    let requests = []; // [{ name, colorIdx, tokens, pageTable: [bid...] }]

    function resetState() {
      pool = Array.from({ length: POOL_SIZE }, () => ({ ref: 0, owner: null, shared: false, filled: 0 }));
      // Slight non-contiguous free order to show OS-style physical frame assignment
      freeList = [0, 1, 5, 2, 9, 14, 3, 7, 11, 4, 6, 8, 10, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23];
      sharedPrefixBlocks = [];
      requests = [];
      nextReqLetter = 0;

      // Seed 2 active requests so page opens richly populated
      addRequest(true);
      addRequest(true);
      statusBanner = prefixCaching
        ? "Prefix Caching 已开启：Req A 与 Req B 零拷贝共享物理块 P0、P1 (ref=2)"
        : "Prefix Caching 已关闭：每个请求独立拷贝 System Prompt 物理块";
      draw();
    }

    function allocBlock(owner, shared, filled) {
      if (!freeList.length) return -1;
      const bid = freeList.shift();
      pool[bid] = { ref: 1, owner, shared, filled };
      return bid;
    }

    function freeBlock(bid) {
      if (pool[bid].ref <= 0) return;
      pool[bid].ref -= 1;
      if (pool[bid].ref === 0) {
        pool[bid] = { ref: 0, owner: null, shared: false, filled: 0 };
        freeList.unshift(bid);
        const sIdx = sharedPrefixBlocks.indexOf(bid);
        if (sIdx >= 0) sharedPrefixBlocks.splice(sIdx, 1);
      }
    }

    function addRequest(silent) {
      if (requests.length >= 4) {
        statusBanner = "当前演示视图上限为 4 个并发请求（请先点击“释放最早请求”）";
        if (!silent) draw();
        return;
      }
      const name = `Req ${String.fromCharCode(65 + (nextReqLetter % 26))}`;
      const colorIdx = nextReqLetter % 4;
      nextReqLetter += 1;

      const pt = [];
      // System prompt = 2 full blocks (8 tokens) + 2 user prompt tokens (total 10 tokens)
      if (prefixCaching) {
        if (sharedPrefixBlocks.length === 2 && pool[sharedPrefixBlocks[0]].ref > 0 && pool[sharedPrefixBlocks[1]].ref > 0) {
          sharedPrefixBlocks.forEach((bid) => {
            pool[bid].ref += 1;
            pt.push(bid);
          });
        } else {
          if (freeList.length < 3) {
            statusBanner = "GPU 物理块池不足 (OOM)！请先释放旧请求";
            if (!silent) draw();
            return;
          }
          const b0 = allocBlock("SYS", true, BLOCK_SIZE);
          const b1 = allocBlock("SYS", true, BLOCK_SIZE);
          sharedPrefixBlocks = [b0, b1];
          pt.push(b0, b1);
        }
        if (freeList.length < 1) {
          pt.forEach(freeBlock);
          statusBanner = "GPU 物理块池不足 (OOM)！请先释放旧请求";
          if (!silent) draw();
          return;
        }
        pt.push(allocBlock(name, false, 2)); // 2 user tokens in 3rd block
      } else {
        if (freeList.length < 3) {
          statusBanner = "GPU 物理块池不足 (OOM)！开启 Prefix Caching 可大幅节省块数";
          if (!silent) draw();
          return;
        }
        pt.push(allocBlock(name, false, BLOCK_SIZE));
        pt.push(allocBlock(name, false, BLOCK_SIZE));
        pt.push(allocBlock(name, false, 2));
      }

      requests.push({ name, colorIdx, tokens: 10, pageTable: pt });
      statusBanner = prefixCaching
        ? `已接入 ${name}：零拷贝复用共享 System Prompt 物理块 [${pt[0]}, ${pt[1]}]，仅新分配 1 个私有块 P${pt[2]}`
        : `已接入 ${name}（未共享前缀）：独占分配 3 个物理块 [${pt.join(", ")}]`;
      if (!silent) draw();
    }

    function decodeStep() {
      if (!requests.length) {
        statusBanner = "暂无活跃请求，请先点击“+ 新请求”";
        draw();
        return;
      }
      let newAllocs = [];
      let oom = false;
      requests.forEach((req) => {
        if (req.tokens >= MAX_RESERVE) return;
        const blkIdx = Math.floor(req.tokens / BLOCK_SIZE);
        const off = req.tokens % BLOCK_SIZE;
        if (blkIdx >= req.pageTable.length) {
          const bid = allocBlock(req.name, false, 1);
          if (bid === -1) {
            oom = true;
            return;
          }
          req.pageTable.push(bid);
          newAllocs.push(`${req.name}→P${bid}`);
        } else {
          const bid = req.pageTable[blkIdx];
          if (pool[bid].ref > 1) {
            // Copy-on-Write split
            const nbid = allocBlock(req.name, false, off + 1);
            if (nbid === -1) { oom = true; return; }
            freeBlock(bid);
            req.pageTable[blkIdx] = nbid;
            newAllocs.push(`CoW:${req.name}→P${nbid}`);
          } else {
            pool[bid].filled = off + 1;
          }
        }
        req.tokens += 1;
      });
      if (oom) {
        statusBanner = "⚠ 物理块池已满 (24/24)！部分请求等待抢占或释放旧请求";
      } else if (newAllocs.length) {
        statusBanner = `推进 Decode (+1 Token)：跨页按需分配新物理块 [${newAllocs.join(", ")}]`;
      } else {
        statusBanner = "推进 Decode (+1 Token)：写入各自尾块剩余槽位，零新增物理块开销";
      }
      draw();
    }

    function freeOldest() {
      if (!requests.length) {
        statusBanner = "已无活跃请求可释放";
        draw();
        return;
      }
      const req = requests.shift();
      req.pageTable.forEach(freeBlock);
      statusBanner = `已释放 ${req.name}：私有物理块立即可重用；若共享前缀块 ref > 0 则继续保留给其他请求`;
      draw();
    }

    function draw() {
      const p = window.Viz.palette();
      const { ctx, w, h } = window.Viz.setupCanvas(canvas, 760, 368);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, w, h);

      const reqColors = [p.blue, p.teal, p.amber, p.coral];
      const reqSoft = [p.blueSoft, p.tealSoft, p.amberSoft, p.coralSoft];

      // Compute metrics
      const usedBlocks = pool.filter((b) => b.ref > 0).length;
      const totalLogicalBlocks = requests.reduce((acc, r) => acc + r.pageTable.length, 0);
      const savedBlocks = Math.max(0, totalLogicalBlocks - usedBlocks);
      const totalTokens = requests.reduce((acc, r) => acc + r.tokens, 0);
      const contigReserve = requests.length * MAX_RESERVE;
      const contigWastePct = contigReserve > 0 ? 100 * (1 - totalTokens / contigReserve) : 0;
      const logicalCap = totalLogicalBlocks * BLOCK_SIZE;
      // Scale note: at production B=16, avg len=256 -> internal waste = 7.5/256 = 2.9% (<4%); show live pool waste too
      const livePagedWastePct = logicalCap > 0 ? 100 * (1 - totalTokens / logicalCap) : 0;
      const prodPagedWastePct = requests.length > 0 ? (7.5 / 256) * 100 : 0;

      if (mUsed) mUsed.textContent = `${usedBlocks} / ${POOL_SIZE} 块`;
      if (mSaved) mSaved.textContent = `${savedBlocks} 块 (${prefixCaching ? "CoW 生效" : "未开启"})`;
      if (mContigWaste) mContigWaste.textContent = `${contigWastePct.toFixed(1)}%`;
      if (mPagedWaste) mPagedWaste.textContent = `${livePagedWastePct.toFixed(1)}% (生产 <${Math.max(3.5, prodPagedWastePct).toFixed(1)}%)`;

      // Top status bar
      window.Viz.roundRect(ctx, 10, 10, 740, 28, 6);
      ctx.fillStyle = p.bgSubtle;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = p.inkSec;
      ctx.font = "600 11px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText(`状态: ${statusBanner}`, 20, 28);

      // ── Left Panel: Logical KV Blocks + Page Tables ────────
      const lx = 10, ly = 48, lw = 356, lh = 310;
      window.Viz.roundRect(ctx, lx, ly, lw, lh, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.fillText("逻辑视图 (每请求连续虚拟 KV 块 + Page Table)", lx + 12, ly + 21);

      // ── Right Panel: Physical GPU HBM Pool (24 blocks, 6×4) ─
      const rx = 384, ry = 48, rw = 366, rh = 310;
      window.Viz.roundRect(ctx, rx, ry, rw, rh, 9);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.ink;
      ctx.font = "700 12px var(--font-sans)";
      ctx.fillText("物理 GPU HBM 块池 (24 Physical Blocks, B=4 tok/块)", rx + 12, ry + 21);

      // Draw physical block grid (6 cols x 4 rows) and record center coordinates for arrows
      const cols = 6, rows = 4;
      const cellW = 52, cellH = 56, gapX = 7, gapY = 10;
      const gridX = rx + 12, gridY = ry + 36;
      const physCoords = {};

      for (let bid = 0; bid < POOL_SIZE; bid++) {
        const c = bid % cols;
        const r = Math.floor(bid / cols);
        const bx = gridX + c * (cellW + gapX);
        const by = gridY + r * (cellH + gapY);
        physCoords[bid] = { x: bx, y: by + cellH / 2 };

        const blk = pool[bid];
        window.Viz.roundRect(ctx, bx, by, cellW, cellH, 6);

        if (blk.ref === 0) {
          ctx.fillStyle = p.bgSubtle;
          ctx.fill();
          ctx.strokeStyle = p.border;
          ctx.lineWidth = 1;
          ctx.stroke();
          ctx.fillStyle = p.inkMuted;
          ctx.font = "600 10.5px var(--font-mono)";
          ctx.textAlign = "center";
          ctx.fillText(`P${bid}`, bx + cellW / 2, by + 23);
          ctx.font = "9.5px var(--font-sans)";
          ctx.fillText("FREE", bx + cellW / 2, by + 40);
        } else if (blk.shared) {
          ctx.fillStyle = p.indigoSoft;
          ctx.fill();
          ctx.strokeStyle = p.indigo;
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.fillStyle = p.indigo;
          ctx.font = "700 10.5px var(--font-mono)";
          ctx.textAlign = "center";
          ctx.fillText(`P${bid}`, bx + cellW / 2, by + 16);
          ctx.fillStyle = p.ink;
          ctx.font = "700 9.5px var(--font-sans)";
          ctx.fillText("SYS共享", bx + cellW / 2, by + 31);
          // Refcount badge
          window.Viz.roundRect(ctx, bx + 6, by + 37, cellW - 12, 14, 4);
          ctx.fillStyle = p.indigo;
          ctx.fill();
          ctx.fillStyle = "#ffffff";
          ctx.font = "700 9.5px var(--font-mono)";
          ctx.fillText(`ref=${blk.ref}`, bx + cellW / 2, by + 47);
        } else {
          const ownerReq = requests.find((rq) => rq.name === blk.owner);
          const ci = ownerReq ? ownerReq.colorIdx : 0;
          ctx.fillStyle = reqSoft[ci];
          ctx.fill();
          ctx.strokeStyle = reqColors[ci];
          ctx.lineWidth = 1.6;
          ctx.stroke();

          ctx.fillStyle = reqColors[ci];
          ctx.font = "700 10.5px var(--font-mono)";
          ctx.textAlign = "center";
          ctx.fillText(`P${bid}`, bx + cellW / 2, by + 16);
          ctx.fillStyle = p.ink;
          ctx.font = "600 9.5px var(--font-mono)";
          ctx.fillText(blk.owner || "", bx + cellW / 2, by + 30);

          // Internal token fill bar
          const fBarW = cellW - 12;
          ctx.fillStyle = p.bg;
          ctx.fillRect(bx + 6, by + 38, fBarW, 7);
          ctx.fillStyle = reqColors[ci];
          ctx.fillRect(bx + 6, by + 38, (fBarW * blk.filled) / BLOCK_SIZE, 7);
          ctx.fillStyle = p.inkMuted;
          ctx.font = "8.5px var(--font-mono)";
          ctx.fillText(`${blk.filled}/${BLOCK_SIZE}`, bx + cellW / 2, by + 53);
        }
      }

      // Draw each request's Logical Blocks & Page Table on the left
      if (!requests.length) {
        ctx.fillStyle = p.inkMuted;
        ctx.font = "12px var(--font-sans)";
        ctx.textAlign = "center";
        ctx.fillText("点击“+ 新请求”向 GPU 显存池分配 KV 块", lx + lw / 2, ly + lh / 2);
      } else {
        requests.forEach((req, idx) => {
          const ryCard = ly + 36 + idx * 66;
          const col = reqColors[req.colorIdx];
          window.Viz.roundRect(ctx, lx + 10, ryCard, lw - 20, 58, 7);
          ctx.fillStyle = p.bg;
          ctx.fill();
          ctx.strokeStyle = col;
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.fillStyle = col;
          ctx.font = "700 11.5px var(--font-mono)";
          ctx.textAlign = "left";
          ctx.fillText(`${req.name} (${req.tokens} tok)`, lx + 18, ryCard + 17);

          ctx.fillStyle = p.inkMuted;
          ctx.font = "10px var(--font-mono)";
          ctx.textAlign = "right";
          ctx.fillText(`PageTable: [${req.pageTable.map((b) => "P" + b).join(", ")}]`, lx + lw - 18, ryCard + 17);

          // Logical blocks strip
          req.pageTable.forEach((bid, lIdx) => {
            const lbX = lx + 18 + lIdx * 52;
            const lbY = ryCard + 25;
            const lbW = 46, lbH = 26;
            const isShared = pool[bid].shared;
            window.Viz.roundRect(ctx, lbX, lbY, lbW, lbH, 4);
            ctx.fillStyle = isShared ? p.indigoSoft : reqSoft[req.colorIdx];
            ctx.fill();
            ctx.strokeStyle = isShared ? p.indigo : col;
            ctx.lineWidth = 1.2;
            ctx.stroke();
            ctx.fillStyle = isShared ? p.indigo : p.ink;
            ctx.font = "700 9.5px var(--font-mono)";
            ctx.textAlign = "center";
            ctx.fillText(`L${lIdx}→P${bid}`, lbX + lbW / 2, lbY + 16);
          });

          // Subtle mapping curve from rightmost edge of request card to its latest private block
          const lastBid = req.pageTable[req.pageTable.length - 1];
          const target = physCoords[lastBid];
          if (target) {
            ctx.save();
            ctx.strokeStyle = col;
            ctx.globalAlpha = 0.45;
            ctx.lineWidth = 1.4;
            ctx.beginPath();
            ctx.moveTo(lx + lw - 10, ryCard + 30);
            ctx.bezierCurveTo(lx + lw + 12, ryCard + 30, rx - 14, target.y, rx + 2, target.y);
            ctx.stroke();
            ctx.restore();
          }
        });
      }

      // Legend at bottom of right panel
      ctx.fillStyle = p.inkMuted;
      ctx.font = "10px var(--font-sans)";
      ctx.textAlign = "left";
      ctx.fillText("提示：物理块可非连续离散分布，仅在最后一页存在平均 (B−1)/2 内部碎片。", rx + 12, ry + rh - 10);
    }

    addBtn?.addEventListener("click", () => addRequest(false));
    decodeBtn?.addEventListener("click", decodeStep);
    freeBtn?.addEventListener("click", freeOldest);
    cowBtn?.addEventListener("click", () => {
      prefixCaching = !prefixCaching;
      cowBtn.classList.toggle("primary", prefixCaching);
      cowBtn.textContent = prefixCaching ? "Prefix Caching (CoW): 开" : "Prefix Caching (CoW): 关";
      resetState();
    });
    resetBtn?.addEventListener("click", resetState);

    resetState();
    window.Viz.onThemeChange(draw);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initBatchingViz();
    initPagedViz();
  });
})();
