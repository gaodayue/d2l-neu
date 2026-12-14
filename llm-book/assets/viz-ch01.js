/* ==========================================================================
   Chapter 1 Interactive Visualizations
   1A (#viz-stride): Stride & Memory Layout Explorer (2D Logical <-> 1D RAM)
   1B (#viz-float):  IEEE Float Bit Inspector (FP32 / FP16 / BF16)
   ========================================================================== */
(function () {
  /* ========================================================================
     Viz 1A: Stride & Memory Layout Explorer
     ======================================================================== */
  function initStrideViz() {
    const root = document.getElementById("viz-stride");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("canvas");
    const modeBtns = root.querySelectorAll("[data-stride-mode]");
    const mShape = root.querySelector("[data-m='shape']");
    const mStride = root.querySelector("[data-m='stride']");
    const mContig = root.querySelector("[data-m='contiguous']");
    const mCopy = root.querySelector("[data-m='copy']");
    const formulaEl = root.querySelector("[data-m='formula']");

    const MODES = {
      rowmajor: {
        label: "Row-Major (4×4)",
        rows: 4, cols: 4, stride: [4, 1], offset: 0,
        contiguous: true, copyBytes: 0, ramUsed: 16,
        note: "连续行主序：同行相邻元素物理地址 +4B，单条 64B Cache Line 一次载入全部 16 个 float32。"
      },
      transpose: {
        label: "Transpose (4×4)",
        rows: 4, cols: 4, stride: [1, 4], offset: 0,
        contiguous: false, copyBytes: 0, ramUsed: 16,
        note: "零拷贝转置：仅交换 stride=(4,1) → (1,4)，不搬运 1 字节内存；但按行遍历时跳步访问，破坏空间局部性。"
      },
      reshape: {
        label: "Reshape (2×8)",
        rows: 2, cols: 8, stride: [8, 1], offset: 0,
        contiguous: true, copyBytes: 0, ramUsed: 16,
        note: "零拷贝视图重塑：底层仍是连续 16 个 float32，仅改变行步长 s₀=8，无需任何内存复制。"
      },
      slice: {
        label: "Slice [::2, 1:]",
        rows: 2, cols: 3, stride: [8, 1], offset: 1,
        contiguous: false, copyBytes: 0, ramUsed: 16,
        note: "零拷贝切片：storage_offset=1 (+4B)，行步长 s₀ 翻倍为 8，跳过奇数行与第 0 列。"
      },
      broadcast: {
        label: "Broadcast (4×4 from 1×4)",
        rows: 4, cols: 4, stride: [0, 1], offset: 0,
        contiguous: false, copyBytes: 0, ramUsed: 4,
        note: "零拷贝广播魔法：行步长 s₀=0！全部 4 行逻辑坐标都映射到物理 RAM[0..3] 的同一份 16 字节。"
      }
    };

    let currentMode = "rowmajor";
    let hoverCell = { r: 1, c: 2 }; // default selected logical cell
    let lockedCell = null;
    let logicalBoxes = [];
    let ramBoxes = [];

    function activeCell() {
      const m = MODES[currentMode];
      const cell = lockedCell || hoverCell;
      if (!cell) return { r: 0, c: 0 };
      return {
        r: Math.min(cell.r, m.rows - 1),
        c: Math.min(cell.c, m.cols - 1)
      };
    }

    function addrOf(m, r, c) {
      return m.offset + r * m.stride[0] + c * m.stride[1];
    }

    function updateMetrics(m, cell, addr) {
      if (mShape) mShape.textContent = `(${m.rows}, ${m.cols})`;
      if (mStride) mStride.textContent = `(${m.stride[0]}, ${m.stride[1]})`;
      if (mContig) {
        mContig.textContent = m.contiguous ? "True" : "False";
        mContig.className = "viz-metric-value " + (m.contiguous ? "teal" : "coral");
      }
      if (mCopy) mCopy.textContent = `${m.copyBytes} B (零拷贝)`;
      if (formulaEl) {
        formulaEl.innerHTML =
          `<code>offset + i·s₀ + j·s₁ = ${m.offset} + ${cell.r}×${m.stride[0]} + ${cell.c}×${m.stride[1]} = <strong>${addr}</strong></code> ` +
          `<span style="color:var(--ink-muted)">(物理偏移 +${addr * 4}B / 0x${(addr * 4).toString(16).padStart(2, "0").toUpperCase()})</span> — ${m.note}`;
      }
    }

    function render() {
      const p = window.Viz.palette();
      const m = MODES[currentMode];
      const W = 760, H = 344;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);

      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      const sel = activeCell();
      const selAddr = addrOf(m, sel.r, sel.c);
      updateMetrics(m, sel, selAddr);

      // Compute which RAM addresses are referenced by this view
      const usedAddrs = new Set();
      const aliasCells = [];
      for (let r = 0; r < m.rows; r++) {
        for (let c = 0; c < m.cols; c++) {
          const a = addrOf(m, r, c);
          usedAddrs.add(a);
          if (a === selAddr) aliasCells.push({ r, c });
        }
      }

      // ---- TOP-LEFT: Logical 2D Tensor View ----
      ctx.fillStyle = p.ink;
      ctx.font = "700 13px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText(`逻辑视图 Tensor  shape=(${m.rows}, ${m.cols})`, 22, 26);

      ctx.fillStyle = p.inkMuted;
      ctx.font = "500 11.5px var(--font-sans, Inter, sans-serif)";
      ctx.fillText("悬停或点击任意单元格查看物理内存映射", 22, 44);

      const gridAreaX = 52;
      const gridAreaY = 68;
      const maxGridW = 430;
      const maxGridH = 148;
      const gap = 6;
      const cellW = Math.min(72, Math.floor((maxGridW - gap * (m.cols - 1)) / m.cols));
      const cellH = Math.min(34, Math.floor((maxGridH - gap * (m.rows - 1)) / m.rows));
      const totalGW = m.cols * cellW + (m.cols - 1) * gap;
      const totalGH = m.rows * cellH + (m.rows - 1) * gap;
      const gx0 = gridAreaX + Math.floor((maxGridW - totalGW) / 2);
      const gy0 = gridAreaY + Math.floor((maxGridH - totalGH) / 2);

      // Column headers j
      ctx.fillStyle = p.inkMuted;
      ctx.font = "600 11px var(--font-mono, monospace)";
      ctx.textAlign = "center";
      for (let c = 0; c < m.cols; c++) {
        ctx.fillText(`j=${c}`, gx0 + c * (cellW + gap) + cellW / 2, gy0 - 8);
      }
      // Row headers i
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let r = 0; r < m.rows; r++) {
        ctx.fillText(`i=${r}`, gx0 - 10, gy0 + r * (cellH + gap) + cellH / 2);
      }

      logicalBoxes = [];
      let selCenter = null;

      for (let r = 0; r < m.rows; r++) {
        for (let c = 0; c < m.cols; c++) {
          const x = gx0 + c * (cellW + gap);
          const y = gy0 + r * (cellH + gap);
          const addr = addrOf(m, r, c);
          const isSel = r === sel.r && c === sel.c;
          const isAlias = !isSel && addr === selAddr;

          logicalBoxes.push({ r, c, x, y, w: cellW, h: cellH, addr });

          window.Viz.roundRect(ctx, x, y, cellW, cellH, 6);
          if (isSel) {
            ctx.fillStyle = p.blue;
            ctx.fill();
            ctx.strokeStyle = p.blue;
            ctx.lineWidth = 2;
            ctx.stroke();
            selCenter = { x: x + cellW / 2, y: y + cellH };
          } else if (isAlias) {
            ctx.fillStyle = p.amberSoft;
            ctx.fill();
            ctx.strokeStyle = p.amber;
            ctx.lineWidth = 1.8;
            ctx.setLineDash([4, 2]);
            ctx.stroke();
            ctx.setLineDash([]);
          } else {
            ctx.fillStyle = p.surface;
            ctx.fill();
            ctx.strokeStyle = p.border;
            ctx.lineWidth = 1.2;
            ctx.stroke();
          }

          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.font = isSel ? "700 13px var(--font-mono, monospace)" : "600 12.5px var(--font-mono, monospace)";
          ctx.fillStyle = isSel ? "#ffffff" : p.ink;
          ctx.fillText(`v${addr}`, x + cellW / 2, y + cellH / 2 - (cellH >= 32 ? 4 : 0));

          if (cellH >= 32 && cellW >= 46) {
            ctx.font = "500 9.5px var(--font-mono, monospace)";
            ctx.fillStyle = isSel ? "rgba(255,255,255,0.85)" : p.inkMuted;
            ctx.fillText(`(${r},${c})`, x + cellW / 2, y + cellH / 2 + 10);
          }
        }
      }

      // ---- TOP-RIGHT: Metadata Descriptor Struct Card (C-style) ----
      const cardX = 508, cardY = 26, cardW = 232, cardH = 186;
      window.Viz.roundRect(ctx, cardX, cardY, cardW, cardH, 10);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.fillStyle = p.indigo;
      ctx.font = "700 11.5px var(--font-mono, monospace)";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("struct TensorImpl {", cardX + 14, cardY + 24);

      const fields = [
        ["data_ptr", m.offset ? `base + ${m.offset * 4}B` : "base (0x00)", p.teal],
        ["shape", `(${m.rows}, ${m.cols})`, p.ink],
        ["stride", `(${m.stride[0]}, ${m.stride[1]})`, p.blue],
        ["offset", `${m.offset} elems`, p.inkSec],
        ["contiguous", m.contiguous ? "true" : "false", m.contiguous ? p.teal : p.coral],
        ["nbytes_ram", `${m.ramUsed * 4} B (共享)`, p.amber]
      ];
      fields.forEach(([k, v, col], idx) => {
        const fy = cardY + 48 + idx * 21;
        ctx.font = "500 11.5px var(--font-mono, monospace)";
        ctx.fillStyle = p.inkMuted;
        ctx.fillText(`  ${k}:`, cardX + 14, fy);
        ctx.fillStyle = col;
        ctx.font = "700 11.5px var(--font-mono, monospace)";
        ctx.fillText(v, cardX + 108, fy);
      });
      ctx.fillStyle = p.indigo;
      ctx.font = "700 11.5px var(--font-mono, monospace)";
      ctx.fillText("};", cardX + 14, cardY + 174);

      // ---- BOTTOM: Contiguous 1D Physical RAM (16 x float32 = 64 Bytes = 1 Cache Line) ----
      const ramY = 258;
      const ramX0 = 22;
      const ramSlotGap = 3;
      const ramSlotW = Math.floor((W - 44 - 15 * ramSlotGap) / 16);
      const ramSlotH = 44;

      ctx.fillStyle = p.ink;
      ctx.font = "700 12.5px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "left";
      ctx.textBaseline = "alphabetic";
      ctx.fillText("物理 1D 连续内存（UntypedStorage · 16 × float32 = 64 Bytes = 1 条 CPU L1 Cache Line）", ramX0, ramY - 12);

      ramBoxes = [];
      let ramTarget = null;

      for (let k = 0; k < 16; k++) {
        const rx = ramX0 + k * (ramSlotW + ramSlotGap);
        const isHit = k === selAddr;
        const isUsed = usedAddrs.has(k);
        const isUnusedAlloc = k >= m.ramUsed;

        ramBoxes.push({ k, x: rx, y: ramY, w: ramSlotW, h: ramSlotH });

        window.Viz.roundRect(ctx, rx, ramY, ramSlotW, ramSlotH, 5);
        if (isHit) {
          ctx.fillStyle = p.coral;
          ctx.fill();
          ctx.strokeStyle = p.coral;
          ctx.lineWidth = 2;
          ctx.stroke();
          ramTarget = { x: rx + ramSlotW / 2, y: ramY };
        } else if (isUnusedAlloc) {
          ctx.fillStyle = p.bgSubtle;
          ctx.fill();
          ctx.strokeStyle = p.grid;
          ctx.lineWidth = 1;
          ctx.setLineDash([2, 2]);
          ctx.stroke();
          ctx.setLineDash([]);
        } else if (isUsed) {
          ctx.fillStyle = p.tealSoft;
          ctx.fill();
          ctx.strokeStyle = p.teal;
          ctx.lineWidth = 1.2;
          ctx.stroke();
        } else {
          ctx.fillStyle = p.bgSubtle;
          ctx.fill();
          ctx.strokeStyle = p.border;
          ctx.lineWidth = 1;
          ctx.stroke();
        }

        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.font = isHit ? "700 12px var(--font-mono, monospace)" : "600 11.5px var(--font-mono, monospace)";
        ctx.fillStyle = isHit ? "#ffffff" : (isUnusedAlloc ? p.inkMuted : (isUsed ? p.ink : p.inkMuted));
        ctx.fillText(isUnusedAlloc ? "—" : `v${k}`, rx + ramSlotW / 2, ramY + 16);

        ctx.font = "500 9.5px var(--font-mono, monospace)";
        ctx.fillStyle = isHit ? "rgba(255,255,255,0.88)" : p.inkMuted;
        ctx.fillText(`[${k}]`, rx + ramSlotW / 2, ramY + 32);

        // Byte offset tick below
        if (k % 2 === 0 || isHit) {
          ctx.font = "500 9.5px var(--font-mono, monospace)";
          ctx.fillStyle = isHit ? p.coral : p.inkMuted;
          ctx.fillText(`+${k * 4}B`, rx + ramSlotW / 2, ramY + ramSlotH + 14);
        }
      }

      // ---- Curved mapping arrow from logical cell to RAM slot ----
      if (selCenter && ramTarget) {
        const sx = selCenter.x;
        const sy = selCenter.y + 2;
        const ex = ramTarget.x;
        const ey = ramTarget.y - 4;
        const midY = (sy + ey) / 2;

        ctx.save();
        ctx.strokeStyle = p.coral;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.bezierCurveTo(sx, midY + 8, ex, midY - 8, ex, ey - 5);
        ctx.stroke();

        // Arrowhead
        ctx.fillStyle = p.coral;
        ctx.beginPath();
        ctx.moveTo(ex, ey);
        ctx.lineTo(ex - 5, ey - 9);
        ctx.lineTo(ex + 5, ey - 9);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      // Broadcast alias callout badge placed cleanly below TensorImpl card
      if (aliasCells.length > 1) {
        const txt = `虚线框：${aliasCells.length} 个逻辑位置共享 RAM[${selAddr}]`;
        ctx.font = "600 11px var(--font-sans, Inter, sans-serif)";
        const tw = Math.min(242, ctx.measureText(txt).width + 18);
        const bx = cardX;
        const by = cardY + 190;
        window.Viz.roundRect(ctx, bx, by, tw, 22, 11);
        ctx.fillStyle = p.amberSoft;
        ctx.fill();
        ctx.strokeStyle = p.amber;
        ctx.lineWidth = 1;
        ctx.stroke();
        ctx.fillStyle = p.amber;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(txt, bx + 9, by + 11);
      }
    }

    function canvasPos(evt) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: ((evt.clientX - rect.left) / rect.width) * 760,
        y: ((evt.clientY - rect.top) / rect.height) * 344
      };
    }

    function hitTest(pos) {
      for (const b of logicalBoxes) {
        if (pos.x >= b.x && pos.x <= b.x + b.w && pos.y >= b.y && pos.y <= b.y + b.h) {
          return { type: "logical", r: b.r, c: b.c };
        }
      }
      for (const rb of ramBoxes) {
        if (pos.x >= rb.x && pos.x <= rb.x + rb.w && pos.y >= rb.y && pos.y <= rb.y + rb.h) {
          // Find first logical cell pointing to this RAM slot
          const match = logicalBoxes.find((b) => b.addr === rb.k);
          if (match) return { type: "logical", r: match.r, c: match.c };
        }
      }
      return null;
    }

    canvas.addEventListener("mousemove", (e) => {
      const hit = hitTest(canvasPos(e));
      canvas.style.cursor = hit ? "pointer" : "default";
      if (hit && !lockedCell) {
        if (!hoverCell || hoverCell.r !== hit.r || hoverCell.c !== hit.c) {
          hoverCell = { r: hit.r, c: hit.c };
          render();
        }
      }
    });

    canvas.addEventListener("click", (e) => {
      const hit = hitTest(canvasPos(e));
      if (hit) {
        if (lockedCell && lockedCell.r === hit.r && lockedCell.c === hit.c) {
          lockedCell = null;
        } else {
          lockedCell = { r: hit.r, c: hit.c };
          hoverCell = { r: hit.r, c: hit.c };
        }
        render();
      } else {
        lockedCell = null;
        render();
      }
    });

    modeBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentMode = btn.dataset.strideMode;
        lockedCell = null;
        const m = MODES[currentMode];
        hoverCell = { r: Math.min(1, m.rows - 1), c: Math.min(1, m.cols - 1) };
        modeBtns.forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });

    render();
    window.Viz.onThemeChange(render);
  }

  /* ========================================================================
     Viz 1B: IEEE Float Bit Inspector (FP32 / FP16 / BF16)
     ======================================================================== */
  function initFloatViz() {
    const root = document.getElementById("viz-float");
    if (!root || !window.Viz) return;

    const fmtBtns = root.querySelectorAll("[data-float-fmt]");
    const presetBtns = root.querySelectorAll("[data-float-preset]");
    const bitsHost = root.querySelector("[data-float-bits]");
    const canvas = root.querySelector("canvas");
    const mVal = root.querySelector("[data-m='val']");
    const mRange = root.querySelector("[data-m='range']");
    const mEps = root.querySelector("[data-m='eps']");
    const mStatus = root.querySelector("[data-m='status']");
    const decodeLine = root.querySelector("[data-m='decode']");

    const FORMATS = {
      fp32: { name: "FP32", total: 32, expBits: 8, manBits: 23, bias: 127, maxStr: "3.40 × 10³⁸", epsStr: "1.19 × 10⁻⁷", maxVal: 3.4028235e38 },
      fp16: { name: "FP16", total: 16, expBits: 5, manBits: 10, bias: 15,  maxStr: "65,504",       epsStr: "9.77 × 10⁻⁴", maxVal: 65504 },
      bf16: { name: "BF16", total: 16, expBits: 8, manBits: 7,  bias: 127, maxStr: "3.39 × 10³⁸", epsStr: "7.81 × 10⁻³", maxVal: 3.3895314e38 }
    };

    const f32Buf = new ArrayBuffer(4);
    const f32View = new Float32Array(f32Buf);
    const u32View = new Uint32Array(f32Buf);

    function encodeFP32(x) {
      f32View[0] = x;
      return u32View[0] >>> 0;
    }

    function encodeBF16(x) {
      f32View[0] = x;
      const u = u32View[0] >>> 0;
      // Preserve NaN
      if ((u & 0x7fffffff) > 0x7f800000) return ((u >>> 16) | 0x0040) & 0xffff;
      // Round-to-nearest-even
      const lsb = (u >>> 16) & 1;
      const rounded = (u + 0x7fff + lsb) >>> 0;
      return (rounded >>> 16) & 0xffff;
    }

    function encodeFP16(x) {
      f32View[0] = x;
      const u = u32View[0] >>> 0;
      const sign = (u >>> 16) & 0x8000;
      const exp = (u >>> 23) & 0xff;
      const mant = u & 0x7fffff;

      if (exp === 0xff) {
        // Inf or NaN
        return sign | 0x7c00 | (mant ? 0x0200 : 0);
      }
      const unbiased = exp - 127;
      if (unbiased > 15) {
        return sign | 0x7c00; // Overflow -> Inf
      }
      if (unbiased < -14) {
        // Subnormal or underflow
        if (unbiased < -25) return sign;
        const fullMant = 0x800000 | mant;
        const shift = -14 - unbiased + 13; // shift from 24-bit significand to 10-bit
        const half = 1 << (shift - 1);
        const rem = fullMant & ((1 << shift) - 1);
        let m10 = fullMant >>> shift;
        if (rem > half || (rem === half && (m10 & 1))) m10++;
        return sign | m10;
      }
      const e5 = unbiased + 15;
      // Round mantissa 23 -> 10 bits (shift 13)
      const rem = mant & 0x1fff;
      let m10 = mant >>> 13;
      if (rem > 0x1000 || (rem === 0x1000 && (m10 & 1))) {
        m10++;
        if (m10 === 0x400) {
          m10 = 0;
          if (e5 + 1 >= 31) return sign | 0x7c00;
          return sign | ((e5 + 1) << 10);
        }
      }
      return sign | (e5 << 10) | m10;
    }

    function encode(fmt, x) {
      if (fmt === "fp32") return encodeFP32(x);
      if (fmt === "bf16") return encodeBF16(x);
      return encodeFP16(x);
    }

    function decode(fmt, bits) {
      const f = FORMATS[fmt];
      const sign = (bits >>> (f.total - 1)) & 1;
      const expMask = (1 << f.expBits) - 1;
      const manMask = (1 << f.manBits) - 1;
      const expRaw = (bits >>> f.manBits) & expMask;
      const manRaw = bits & manMask;

      let value, kind, formula;
      const sgnStr = sign ? "-1" : "+1";
      const sgnChar = sign ? "-" : "";

      if (expRaw === expMask) {
        if (manRaw === 0) {
          value = sign ? -Infinity : Infinity;
          kind = "Infinity";
          formula = `E = ${expRaw} (全 1), M = 0 → ${sign ? "-∞" : "+∞"} (上溢 Overflow!)`;
        } else {
          value = NaN;
          kind = "NaN";
          formula = `E = ${expRaw} (全 1), M ≠ 0 → NaN (非法算术结果)`;
        }
      } else if (expRaw === 0) {
        if (manRaw === 0) {
          value = sign ? -0 : 0;
          kind = "Zero";
          formula = `E = 0, M = 0 → ${sign ? "-0.0" : "+0.0"}`;
        } else {
          const frac = manRaw / Math.pow(2, f.manBits);
          value = (sign ? -1 : 1) * Math.pow(2, 1 - f.bias) * frac;
          kind = "Subnormal";
          formula = `(${sgnStr}) × 2^(1−${f.bias}) × (0 + ${manRaw}/2^${f.manBits})  [次正规数 Subnormal]`;
        }
      } else {
        const eVal = expRaw - f.bias;
        const frac = manRaw / Math.pow(2, f.manBits);
        value = (sign ? -1 : 1) * Math.pow(2, eVal) * (1 + frac);
        kind = "Normal";
        formula = `(${sgnStr}) × 2^(${expRaw}−${f.bias}=${eVal}) × (1 + ${manRaw}/2^${f.manBits}) = ${sgnChar}2^${eVal} × ${(1 + frac).toFixed(5)}`;
      }
      return { sign, expRaw, manRaw, value, kind, formula };
    }

    function formatDecoded(v) {
      if (Number.isNaN(v)) return "NaN";
      if (!Number.isFinite(v)) return v > 0 ? "+Infinity" : "-Infinity";
      if (v === 0) return Object.is(v, -0) ? "-0.0" : "0.0";
      const abs = Math.abs(v);
      if (abs >= 1e6 || abs < 1e-3) return v.toExponential(5);
      return Number(v.toPrecision(7)).toString();
    }

    let currentFmt = "bf16";
    let targetFloat = 1.0;
    let currentBits = encode(currentFmt, targetFloat);

    function renderRangeCanvas(dec) {
      if (!canvas) return;
      const p = window.Viz.palette();
      const W = 720, H = 138;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // Log10 magnitude bar from 10^-45 to 10^+40
      const minExp = -45, maxExp = 40;
      const leftX = 96, rightX = W - 26;
      const barW = rightX - leftX;
      const mapX = (log10v) => {
        const t = (Math.max(minExp, Math.min(maxExp, log10v)) - minExp) / (maxExp - minExp);
        return leftX + t * barW;
      };

      // Grid ticks
      const ticks = [-40, -30, -20, -10, -5, 0, 5, 10, 20, 38];
      ctx.strokeStyle = p.grid;
      ctx.lineWidth = 1;
      ticks.forEach((e) => {
        const x = mapX(e);
        ctx.beginPath();
        ctx.moveTo(x, 18);
        ctx.lineTo(x, H - 26);
        ctx.stroke();
        ctx.fillStyle = p.inkMuted;
        ctx.font = "500 10px var(--font-mono, monospace)";
        ctx.textAlign = "center";
        ctx.textBaseline = "alphabetic";
        ctx.fillText(`10^${e}`, x, H - 9);
      });

      const rows = [
        { key: "fp32", label: "FP32 (8e/23m)", normalMin: -37.93, subMin: -44.85, max: 38.53, col: p.blue },
        { key: "bf16", label: "BF16 (8e/7m)",  normalMin: -37.93, subMin: -40.04, max: 38.53, col: p.teal },
        { key: "fp16", label: "FP16 (5e/10m)", normalMin: -4.21,  subMin: -7.22,  max: 4.816, col: p.coral }
      ];

      rows.forEach((row, idx) => {
        const y = 26 + idx * 29;
        const isCur = row.key === currentFmt;

        ctx.fillStyle = isCur ? p.ink : p.inkSec;
        ctx.font = (isCur ? "700" : "500") + " 11px var(--font-mono, monospace)";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(row.label, leftX - 10, y + 8);

        // Subnormal tail
        const xSub = mapX(row.subMin);
        const xNorm = mapX(row.normalMin);
        const xMax = mapX(row.max);

        ctx.fillStyle = p.amberSoft;
        ctx.fillRect(xSub, y + 1, xNorm - xSub, 14);

        window.Viz.roundRect(ctx, xNorm, y, xMax - xNorm, 16, 4);
        ctx.fillStyle = row.col;
        ctx.globalAlpha = isCur ? 0.9 : 0.32;
        ctx.fill();
        ctx.globalAlpha = 1;

        if (isCur) {
          ctx.strokeStyle = row.col;
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      });

      // Marker for targetFloat magnitude (and current decoded if finite & nonzero)
      const valToPlot = Number.isFinite(dec.value) && dec.value !== 0 ? Math.abs(dec.value) : Math.abs(targetFloat);
      if (valToPlot > 0 && Number.isFinite(valToPlot)) {
        const logV = Math.log10(valToPlot);
        const mx = mapX(logV);
        ctx.save();
        ctx.strokeStyle = p.amber;
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(mx, 12);
        ctx.lineTo(mx, H - 24);
        ctx.stroke();
        ctx.setLineDash([]);

        const tag = Number.isFinite(dec.value) ? `当前 |x| ≈ 10^${logV.toFixed(1)}` : `目标 10^${logV.toFixed(1)} → 溢出!`;
        ctx.font = "700 10.5px var(--font-mono, monospace)";
        const tw = ctx.measureText(tag).width + 12;
        const bx = Math.min(Math.max(mx - tw / 2, leftX), rightX - tw);
        window.Viz.roundRect(ctx, bx, 2, tw, 17, 4);
        ctx.fillStyle = p.amber;
        ctx.fill();
        ctx.fillStyle = "#111827";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(tag, bx + tw / 2, 10.5);
        ctx.restore();
      }
    }

    function render() {
      const f = FORMATS[currentFmt];
      const dec = decode(currentFmt, currentBits);
      const p = window.Viz.palette();

      // Build clickable bit grid HTML
      let html = `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:10px;font-size:12px;">
        <span style="display:inline-flex;align-items:center;gap:5px;"><i style="width:10px;height:10px;border-radius:3px;background:${p.coral};display:inline-block;"></i>Sign (1 bit)</span>
        <span style="display:inline-flex;align-items:center;gap:5px;"><i style="width:10px;height:10px;border-radius:3px;background:${p.blue};display:inline-block;"></i>Exponent (${f.expBits} bits, bias=${f.bias})</span>
        <span style="display:inline-flex;align-items:center;gap:5px;"><i style="width:10px;height:10px;border-radius:3px;background:${p.teal};display:inline-block;"></i>Mantissa (${f.manBits} bits)</span>
        <span style="margin-left:auto;font-family:var(--font-mono);color:var(--ink-muted);">点击任意位 0↔1 翻转 · Hex: 0x${currentBits.toString(16).toUpperCase().padStart(f.total / 4, "0")}</span>
      </div>`;

      html += `<div style="display:flex;flex-wrap:wrap;gap:4px;align-items:flex-end;">`;
      for (let i = f.total - 1; i >= 0; i--) {
        const bit = (currentBits >>> i) & 1;
        let bg, border, role;
        if (i === f.total - 1) {
          bg = bit ? p.coral : p.coralSoft;
          border = p.coral;
          role = "Sign";
        } else if (i >= f.manBits) {
          bg = bit ? p.blue : p.blueSoft;
          border = p.blue;
          role = `Exp bit ${i - f.manBits}`;
        } else {
          bg = bit ? p.teal : p.tealSoft;
          border = p.teal;
          role = `Mantissa bit ${i}`;
        }
        const fg = bit ? "#ffffff" : p.ink;
        const extraGap = (i === f.total - 1 || i === f.manBits) ? "margin-right:8px;" : "";
        const w = f.total === 32 ? "20px" : "34px";
        const h = f.total === 32 ? "28px" : "34px";
        const fs = f.total === 32 ? "12px" : "14px";
        html += `<button type="button" data-bit-idx="${i}" title="bit ${i} (${role})" style="${extraGap}width:${w};height:${h};border-radius:5px;border:1.5px solid ${border};background:${bg};color:${fg};font-family:var(--font-mono);font-size:${fs};font-weight:700;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;padding:0;transition:transform 0.08s ease;">${bit}</button>`;
      }
      html += `</div>`;
      bitsHost.innerHTML = html;

      bitsHost.querySelectorAll("[data-bit-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = parseInt(btn.dataset.bitIdx, 10);
          currentBits = (currentBits ^ (1 << idx)) >>> 0;
          const nextDec = decode(currentFmt, currentBits);
          if (Number.isFinite(nextDec.value)) targetFloat = nextDec.value;
          render();
        });
      });

      if (mVal) {
        mVal.textContent = formatDecoded(dec.value);
        mVal.className = "viz-metric-value " + (dec.kind === "Infinity" || dec.kind === "NaN" ? "coral" : "accent");
      }
      if (mRange) mRange.textContent = `±${f.maxStr}`;
      if (mEps) mEps.textContent = f.epsStr;

      if (mStatus) {
        let txt, cls = "teal";
        if (dec.kind === "Infinity") {
          txt = "💥 溢出 → Inf";
          cls = "coral";
        } else if (dec.kind === "NaN") {
          txt = "💥 NaN 非法值";
          cls = "coral";
        } else if (dec.kind === "Subnormal") {
          txt = "⚠ Subnormal 精度退化";
          cls = "coral";
        } else if (currentFmt === "bf16") {
          txt = "✓ 同 FP32 动态范围";
          cls = "teal";
        } else if (currentFmt === "fp16") {
          txt = "窄范围 (易溢出/下溢)";
          cls = "accent";
        } else {
          txt = "✓ 全精度基准";
          cls = "teal";
        }
        mStatus.textContent = txt;
        mStatus.className = "viz-metric-value " + cls;
      }

      if (decodeLine) {
        decodeLine.innerHTML = `<code>${dec.formula}</code>`;
      }

      renderRangeCanvas(dec);
    }

    fmtBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        currentFmt = btn.dataset.floatFmt;
        currentBits = encode(currentFmt, targetFloat);
        fmtBtns.forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        targetFloat = parseFloat(btn.dataset.floatPreset);
        currentBits = encode(currentFmt, targetFloat);
        render();
      });
    });

    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initStrideViz();
    initFloatViz();
  });
})();
