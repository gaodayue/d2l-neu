/* ==========================================================================
   Chapter 2 Interactive Visualizations
   2A (#viz-autograd): Interactive Computation Graph & Backprop Stepper
   2B (#viz-optim):    2D Optimization Landscape Playground (SGD / Momentum / AdamW)
   ========================================================================== */
(function () {
  /* ========================================================================
     Viz 2A: Interactive Computation Graph & Backprop Stepper
     DAG: L = (w * x + b - y)^2
     ======================================================================== */
  function initAutogradViz() {
    const root = document.getElementById("viz-autograd");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("canvas");
    const slW = root.querySelector("[data-ag='w']");
    const slX = root.querySelector("[data-ag='x']");
    const slB = root.querySelector("[data-ag='b']");
    const slY = root.querySelector("[data-ag='y']");
    const valW = root.querySelector("[data-ag-val='w']");
    const valX = root.querySelector("[data-ag-val='x']");
    const valB = root.querySelector("[data-ag-val='b']");
    const valY = root.querySelector("[data-ag-val='y']");

    const btnFwd = root.querySelector("[data-ag-btn='fwd']");
    const btnBwd = root.querySelector("[data-ag-btn='bwd']");
    const btnPlay = root.querySelector("[data-ag-btn='play']");
    const btnReset = root.querySelector("[data-ag-btn='reset']");

    const mStage = root.querySelector("[data-m='stage']");
    const mLoss = root.querySelector("[data-m='loss']");
    const mDw = root.querySelector("[data-m='dw']");
    const mDb = root.querySelector("[data-m='db']");
    const explainEl = root.querySelector("[data-m='explain']");

    // Steps:
    // 0: Leaves initialized
    // 1: Fwd p = w * x
    // 2: Fwd u = p + b
    // 3: Fwd d = u - y
    // 4: Fwd L = d^2
    // 5: Bwd dL/dL = 1 -> dL/dd = 2*d
    // 6: Bwd dL/du = +1*dL/dd, dL/dy = -1*dL/dd
    // 7: Bwd dL/dp = 1*dL/du, dL/db = 1*dL/du
    // 8: Bwd dL/dw = x*dL/dp, dL/dx = w*dL/dp
    let step = 8; // start fully computed so readers immediately see values + grads, then can step!
    let playTimer = null;

    function getInputs() {
      return {
        w: parseFloat(slW.value),
        x: parseFloat(slX.value),
        b: parseFloat(slB.value),
        y: parseFloat(slY.value)
      };
    }

    function computeGraph(inp) {
      const p = inp.w * inp.x;
      const u = p + inp.b;
      const d = u - inp.y;
      const L = d * d;

      const gL = 1.0;
      const gd = 2.0 * d * gL;
      const gu = 1.0 * gd;
      const gy = -1.0 * gd;
      const gp = 1.0 * gu;
      const gb = 1.0 * gu;
      const gw = inp.x * gp;
      const gx = inp.w * gp;

      return {
        w: { val: inp.w, grad: gw },
        x: { val: inp.x, grad: gx },
        b: { val: inp.b, grad: gb },
        y: { val: inp.y, grad: gy },
        p: { val: p, grad: gp },
        u: { val: u, grad: gu },
        d: { val: d, grad: gd },
        L: { val: L, grad: gL }
      };
    }

    // Node layout in 760x310 canvas
    const LAYOUT = {
      w: { x: 24,  y: 28,  w: 96,  h: 56, label: "w (参数)",  op: "leaf", fwdAt: 0, bwdAt: 8 },
      x: { x: 24,  y: 112, w: 96,  h: 56, label: "x (输入)",  op: "leaf", fwdAt: 0, bwdAt: 8 },
      b: { x: 184, y: 214, w: 96,  h: 56, label: "b (偏置)",  op: "leaf", fwdAt: 0, bwdAt: 7 },
      y: { x: 356, y: 214, w: 96,  h: 56, label: "y (目标)",  op: "leaf", fwdAt: 0, bwdAt: 6 },
      p: { x: 184, y: 70,  w: 112, h: 62, label: "p = w·x",   op: "Mul",  fwdAt: 1, bwdAt: 7 },
      u: { x: 356, y: 70,  w: 112, h: 62, label: "u = p+b",   op: "Add",  fwdAt: 2, bwdAt: 6 },
      d: { x: 520, y: 70,  w: 108, h: 62, label: "d = u−y",   op: "Sub",  fwdAt: 3, bwdAt: 5 },
      L: { x: 656, y: 70,  w: 88,  h: 62, label: "L = d²",    op: "Pow",  fwdAt: 4, bwdAt: 5 }
    };

    const EDGES = [
      { from: "w", to: "p", fwdAt: 1, bwdAt: 8, local: (g) => `× x (${g.x.val.toFixed(2)})` },
      { from: "x", to: "p", fwdAt: 1, bwdAt: 8, local: (g) => `× w (${g.w.val.toFixed(2)})` },
      { from: "p", to: "u", fwdAt: 2, bwdAt: 7, local: () => `× 1` },
      { from: "b", to: "u", fwdAt: 2, bwdAt: 7, local: () => `× 1` },
      { from: "u", to: "d", fwdAt: 3, bwdAt: 6, local: () => `× (+1)` },
      { from: "y", to: "d", fwdAt: 3, bwdAt: 6, local: () => `× (−1)` },
      { from: "d", to: "L", fwdAt: 4, bwdAt: 5, local: (g) => `× 2d (${(2 * g.d.val).toFixed(2)})` }
    ];

    function stageNarrative(s, g) {
      switch (s) {
        case 0: return "就绪：叶节点 w, x, b, y 已加载。点击「前向单步」沿拓扑序计算激活值（蓝），并把中间值缓存到计算图。";
        case 1: return `前向 1/4（Mul）：计算 p = w·x = ${g.w.val.toFixed(2)} × ${g.x.val.toFixed(2)} = <strong>${g.p.val.toFixed(3)}</strong>，缓存 w, x 供反向使用。`;
        case 2: return `前向 2/4（Add）：计算预测值 u = p + b = ${g.p.val.toFixed(2)} + (${g.b.val.toFixed(2)}) = <strong>${g.u.val.toFixed(3)}</strong>。`;
        case 3: return `前向 3/4（Sub）：计算预测残差 d = u − y = ${g.u.val.toFixed(2)} − ${g.y.val.toFixed(2)} = <strong>${g.d.val.toFixed(3)}</strong>。`;
        case 4: return `前向 4/4（Pow）：计算标量损失 L = d² = <strong>${g.L.val.toFixed(3)}</strong>。前向完成！现在点击「反向单步」启动 Backpropagation。`;
        case 5: return `反向 1/4（Pow 逆序）：起点 ∂L/∂L = 1.0 → 乘以局部导数 2d 得 ∂L/∂d = 2 × (${g.d.val.toFixed(2)}) × 1 = <strong>${g.d.grad.toFixed(3)}</strong>。`;
        case 6: return `反向 2/4（Sub 逆序）：减法将上游梯度原样传给 u（∂L/∂u = <strong>${g.u.grad.toFixed(3)}</strong>），取反传给 y（∂L/∂y = <strong>${g.y.grad.toFixed(3)}</strong>）。`;
        case 7: return `反向 3/4（Add 逆序）：加法是梯度路由器，等额分发至两支路：∂L/∂p = <strong>${g.p.grad.toFixed(3)}</strong>，∂L/∂b = <strong>${g.b.grad.toFixed(3)}</strong>。`;
        case 8: return `反向 4/4（Mul 逆序）：乘法交叉乘以另一输入缓存值：∂L/∂w = ∂L/∂p · x = <strong>${g.w.grad.toFixed(3)}</strong>，∂L/∂x = ∂L/∂p · w = <strong>${g.x.grad.toFixed(3)}</strong>。全部完成！`;
      }
      return "";
    }

    function fmtS(v) {
      return (v >= 0 ? "+" : "") + v.toFixed(2);
    }

    function render() {
      const p = window.Viz.palette();
      const inp = getInputs();
      const g = computeGraph(inp);

      valW.textContent = inp.w.toFixed(1);
      valX.textContent = inp.x.toFixed(1);
      valB.textContent = inp.b.toFixed(1);
      valY.textContent = inp.y.toFixed(1);

      const W = 760, H = 296;
      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // Legend bar top-right
      ctx.font = "600 11.5px var(--font-sans, Inter, sans-serif)";
      ctx.textBaseline = "middle";
      ctx.textAlign = "left";
      ctx.fillStyle = p.blue;
      ctx.fillRect(508, 14, 10, 10);
      ctx.fillStyle = p.inkSec;
      ctx.fillText("前向激活值 (Forward)", 524, 19);
      ctx.fillStyle = p.coral;
      ctx.fillRect(644, 14, 10, 10);
      ctx.fillStyle = p.inkSec;
      ctx.fillText("反向梯度 ∂L/∂v", 660, 19);

      // Draw edges (Forward blue, Backward coral)
      EDGES.forEach((e) => {
        const A = LAYOUT[e.from];
        const B = LAYOUT[e.to];
        const isVertical = A.y > B.y + 40;
        const sx = isVertical ? A.x + A.w / 2 : A.x + A.w;
        const sy = isVertical ? A.y : A.y + A.h / 2;
        const ex = isVertical ? B.x + B.w / 2 : B.x;
        const ey = isVertical ? B.y + B.h : B.y + B.h / 2;

        const fwdDone = step >= e.fwdAt;
        const fwdActive = step === e.fwdAt;
        const bwdDone = step >= e.bwdAt;
        const bwdActive = step === e.bwdAt;

        // Forward arrow
        const fwdCol = fwdActive ? p.blue : (fwdDone ? p.blue : p.border);
        const fwdW = fwdActive ? 2.6 : (fwdDone ? 1.7 : 1.2);
        const off = isVertical ? -6 : -6;
        ctx.save();
        ctx.globalAlpha = fwdDone ? 1 : 0.45;
        if (isVertical) {
          window.Viz.drawArrow(ctx, sx + off, sy - 2, ex + off, ey + 2, fwdCol, fwdW, 7);
        } else {
          window.Viz.drawArrow(ctx, sx + 2, sy + off, ex - 2, ey + off, fwdCol, fwdW, 7);
        }
        ctx.restore();

        // Backward arrow (coral, reverse direction!)
        if (bwdDone) {
          const bwdCol = bwdActive ? p.coral : p.coral;
          const bwdW = bwdActive ? 2.8 : 1.8;
          const boff = isVertical ? 8 : 8;
          ctx.save();
          ctx.globalAlpha = bwdActive ? 1 : 0.72;
          if (isVertical) {
            window.Viz.drawArrow(ctx, ex + boff, ey + 2, sx + boff, sy - 2, bwdCol, bwdW, 7);
          } else {
            window.Viz.drawArrow(ctx, ex - 2, ey + boff, sx + 2, sy + boff, bwdCol, bwdW, 7);
          }
          ctx.restore();

          // Local derivative tag along active backward edge
          if (bwdActive) {
            const mx = (sx + ex) / 2 + (isVertical ? 36 : 0);
            const my = (sy + ey) / 2 + (isVertical ? 0 : 22);
            const tag = e.local(g);
            ctx.font = "700 10.5px var(--font-mono, monospace)";
            const tw = ctx.measureText(tag).width + 10;
            window.Viz.roundRect(ctx, mx - tw / 2, my - 9, tw, 18, 4);
            ctx.fillStyle = p.coralSoft;
            ctx.fill();
            ctx.strokeStyle = p.coral;
            ctx.lineWidth = 1;
            ctx.stroke();
            ctx.fillStyle = p.coral;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(tag, mx, my);
          }
        }
      });

      // Draw nodes
      Object.entries(LAYOUT).forEach(([key, box]) => {
        const st = g[key];
        const fwdDone = step >= box.fwdAt;
        const fwdActive = step === box.fwdAt && step > 0;
        const bwdDone = step >= box.bwdAt;
        const bwdActive = step === box.bwdAt;

        const isParam = key === "w" || key === "b";

        // Outer active glow
        if (fwdActive || bwdActive) {
          window.Viz.roundRect(ctx, box.x - 4, box.y - 4, box.w + 8, box.h + 8, 12);
          ctx.fillStyle = bwdActive ? p.coralSoft : p.blueSoft;
          ctx.fill();
        }

        window.Viz.roundRect(ctx, box.x, box.y, box.w, box.h, 9);
        ctx.fillStyle = p.surface;
        ctx.fill();
        ctx.strokeStyle = bwdActive ? p.coral : (fwdActive ? p.blue : (isParam ? p.indigo : p.border));
        ctx.lineWidth = (fwdActive || bwdActive) ? 2.2 : (isParam ? 1.6 : 1.2);
        ctx.stroke();

        // Header strip inside node
        ctx.fillStyle = p.ink;
        ctx.font = "700 11.5px var(--font-mono, monospace)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(box.label, box.x + box.w / 2, box.y + 14);

        // Divider line
        ctx.strokeStyle = p.grid;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(box.x + 8, box.y + 25);
        ctx.lineTo(box.x + box.w - 8, box.y + 25);
        ctx.stroke();

        // Forward value (Blue)
        ctx.font = "700 11.5px var(--font-mono, monospace)";
        ctx.fillStyle = fwdDone ? p.blue : p.inkMuted;
        ctx.fillText(fwdDone ? `val: ${st.val.toFixed(2)}` : "val: —", box.x + box.w / 2, box.y + 37);

        // Backward gradient (Coral)
        ctx.font = "700 11px var(--font-mono, monospace)";
        ctx.fillStyle = bwdDone ? p.coral : p.inkMuted;
        ctx.fillText(bwdDone ? `grad: ${fmtS(st.grad)}` : "grad: —", box.x + box.w / 2, box.y + 51);
      });

      // Update metrics
      if (mStage) {
        if (step === 0) mStage.textContent = "0 / 8 (待运行)";
        else if (step <= 4) mStage.textContent = `Forward ${step}/4`;
        else mStage.textContent = `Backward ${step - 4}/4`;
        mStage.className = "viz-metric-value " + (step <= 4 ? "accent" : "coral");
      }
      if (mLoss) mLoss.textContent = step >= 4 ? g.L.val.toFixed(3) : "—";
      if (mDw) mDw.textContent = step >= 8 ? fmtS(g.w.grad) : "—";
      if (mDb) mDb.textContent = step >= 7 ? fmtS(g.b.grad) : "—";
      if (explainEl) explainEl.innerHTML = stageNarrative(step, g);
    }

    function stopPlay() {
      if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
        if (btnPlay) btnPlay.textContent = "▶ 自动演示";
      }
    }

    btnFwd?.addEventListener("click", () => {
      stopPlay();
      if (step < 4) step++;
      else if (step >= 4) step = 1;
      render();
    });

    btnBwd?.addEventListener("click", () => {
      stopPlay();
      if (step < 4) step = 5;
      else if (step < 8) step++;
      else step = 5;
      render();
    });

    btnReset?.addEventListener("click", () => {
      stopPlay();
      step = 0;
      render();
    });

    btnPlay?.addEventListener("click", () => {
      if (playTimer) {
        stopPlay();
        return;
      }
      if (step >= 8) step = 0;
      render();
      btnPlay.textContent = "⏸ 暂停";
      playTimer = setInterval(() => {
        if (step < 8) {
          step++;
          render();
        } else {
          stopPlay();
        }
      }, 900);
    });

    [slW, slX, slB, slY].forEach((sl) => {
      sl?.addEventListener("input", () => {
        render();
      });
    });

    render();
    window.Viz.onThemeChange(render);
  }

  /* ========================================================================
     Viz 2B: 2D Optimization Landscape Playground
     f(x, y) = 0.05 x^2 + 2.5 y^2  (Condition Number kappa = 50)
     Comparing SGD vs SGD+Momentum vs AdamW simultaneously
     ======================================================================== */
  function initOptimViz() {
    const root = document.getElementById("viz-optim");
    if (!root || !window.Viz) return;

    const canvas = root.querySelector("canvas");
    const slLr = root.querySelector("[data-op='lr']");
    const slBeta = root.querySelector("[data-op='beta']");
    const valLr = root.querySelector("[data-op-val='lr']");
    const valBeta = root.querySelector("[data-op-val='beta']");
    const btnPlay = root.querySelector("[data-op-btn='play']");
    const btnStep = root.querySelector("[data-op-btn='step']");
    const btnReset = root.querySelector("[data-op-btn='reset']");

    const mStep = root.querySelector("[data-m='step']");
    const mSgd = root.querySelector("[data-m='sgd']");
    const mMom = root.querySelector("[data-m='mom']");
    const mAdam = root.querySelector("[data-m='adam']");

    const XMIN = -5.2, XMAX = 5.2;
    const YMIN = -2.4, YMAX = 2.4;
    const MAX_STEPS = 60;

    let startPt = { x: -4.2, y: 1.45 };
    let curStep = 28; // Start partway in so the user sees the dramatic difference immediately
    let rafId = null;
    let lastTick = 0;

    function lossFn(x, y) {
      return 0.05 * x * x + 2.5 * y * y;
    }
    function gradFn(x, y) {
      return [0.1 * x, 5.0 * y];
    }

    function simulateAll(nSteps, lr, beta) {
      const sgdPath = [{ x: startPt.x, y: startPt.y }];
      const momPath = [{ x: startPt.x, y: startPt.y }];
      const adamPath = [{ x: startPt.x, y: startPt.y }];

      let sx = startPt.x, sy = startPt.y;
      let mx = startPt.x, my = startPt.y, mvx = 0, mvy = 0;
      let ax = startPt.x, ay = startPt.y, amx = 0, amy = 0, avx = 0, avy = 0;
      const b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.01;

      for (let t = 1; t <= nSteps; t++) {
        // 1. SGD
        if (Math.abs(sx) < 50 && Math.abs(sy) < 50) {
          const [gx, gy] = gradFn(sx, sy);
          sx -= lr * gx;
          sy -= lr * gy;
        }
        sgdPath.push({ x: sx, y: sy });

        // 2. SGD + Momentum
        if (Math.abs(mx) < 50 && Math.abs(my) < 50) {
          const [gx, gy] = gradFn(mx, my);
          mvx = beta * mvx + gx;
          mvy = beta * mvy + gy;
          mx -= lr * mvx;
          my -= lr * mvy;
        }
        momPath.push({ x: mx, y: my });

        // 3. AdamW
        if (Math.abs(ax) < 50 && Math.abs(ay) < 50) {
          const [gx, gy] = gradFn(ax, ay);
          ax *= (1 - lr * wd);
          ay *= (1 - lr * wd);
          amx = b1 * amx + (1 - b1) * gx;
          amy = b1 * amy + (1 - b1) * gy;
          avx = b2 * avx + (1 - b2) * gx * gx;
          avy = b2 * avy + (1 - b2) * gy * gy;
          const mhx = amx / (1 - Math.pow(b1, t));
          const mhy = amy / (1 - Math.pow(b1, t));
          const vhx = avx / (1 - Math.pow(b2, t));
          const vhy = avy / (1 - Math.pow(b2, t));
          ax -= lr * mhx / (Math.sqrt(vhx) + eps);
          ay -= lr * mhy / (Math.sqrt(vhy) + eps);
        }
        adamPath.push({ x: ax, y: ay });
      }
      return { sgdPath, momPath, adamPath };
    }

    function render() {
      const p = window.Viz.palette();
      const lr = parseFloat(slLr.value);
      const beta = parseFloat(slBeta.value);
      valLr.textContent = lr.toFixed(2);
      valBeta.textContent = beta.toFixed(2);

      const W = 760, H = 340;
      const padL = 44, padR = 18, padT = 18, padB = 30;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const toPxX = (x) => padL + ((x - XMIN) / (XMAX - XMIN)) * plotW;
      const toPxY = (y) => padT + ((YMAX - y) / (YMAX - YMIN)) * plotH;

      const { ctx } = window.Viz.setupCanvas(canvas, W, H);
      ctx.fillStyle = p.bg;
      ctx.fillRect(0, 0, W, H);

      // Clip inside plot box
      ctx.save();
      window.Viz.roundRect(ctx, padL, padT, plotW, plotH, 8);
      ctx.fillStyle = p.surface;
      ctx.fill();
      ctx.clip();

      // Draw elliptical contour lines for f(x, y) = 0.05 x^2 + 2.5 y^2 = C
      // Semi-axes: rx = sqrt(C / 0.05), ry = sqrt(C / 2.5)
      const cx0 = toPxX(0), cy0 = toPxY(0);
      const scaleX = plotW / (XMAX - XMIN);
      const scaleY = plotH / (YMAX - YMIN);

      const levels = [0.03, 0.1, 0.25, 0.55, 1.1, 2.0, 3.5, 5.5, 8.5, 13.0];
      levels.slice().reverse().forEach((c, revIdx) => {
        const rx = Math.sqrt(c / 0.05) * scaleX;
        const ry = Math.sqrt(c / 2.5) * scaleY;
        ctx.beginPath();
        ctx.ellipse(cx0, cy0, rx, ry, 0, 0, Math.PI * 2);
        const alpha = p.dark ? 0.045 : 0.035;
        ctx.fillStyle = p.dark
          ? `rgba(96, 165, 250, ${alpha + revIdx * 0.008})`
          : `rgba(37, 99, 235, ${alpha + revIdx * 0.006})`;
        ctx.fill();
        ctx.strokeStyle = p.grid;
        ctx.lineWidth = 1;
        ctx.stroke();
      });

      // Axes through (0, 0)
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, cy0); ctx.lineTo(padL + plotW, cy0);
      ctx.moveTo(cx0, padT); ctx.lineTo(cx0, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Optimum star at (0, 0)
      ctx.fillStyle = p.ink;
      ctx.font = "700 14px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("★", cx0, cy0);
      ctx.font = "600 10.5px var(--font-mono, monospace)";
      ctx.fillStyle = p.inkMuted;
      ctx.fillText("min (0,0)", cx0, cy0 + 16);

      // Simulate & draw 3 trajectories
      const { sgdPath, momPath, adamPath } = simulateAll(curStep, lr, beta);

      function drawPath(pts, color, dash = []) {
        if (!pts.length) return;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.4;
        ctx.setLineDash(dash);
        ctx.lineJoin = "round";
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const px = toPxX(pt.x), py = toPxY(pt.y);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        // Step dots
        ctx.fillStyle = color;
        pts.forEach((pt, idx) => {
          if (idx === 0) return;
          const px = toPxX(pt.x), py = toPxY(pt.y);
          ctx.beginPath();
          ctx.arc(px, py, idx === pts.length - 1 ? 5.2 : 2.2, 0, Math.PI * 2);
          ctx.fill();
        });
        // Current endpoint white core ring
        const last = pts[pts.length - 1];
        ctx.beginPath();
        ctx.arc(toPxX(last.x), toPxY(last.y), 5.2, 0, Math.PI * 2);
        ctx.strokeStyle = p.bg;
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.restore();
      }

      drawPath(sgdPath, p.coral);
      drawPath(momPath, p.amber);
      drawPath(adamPath, p.teal);

      // Start marker
      const sx0 = toPxX(startPt.x), sy0 = toPxY(startPt.y);
      ctx.beginPath();
      ctx.arc(sx0, sy0, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = p.ink;
      ctx.fill();
      ctx.strokeStyle = p.bg;
      ctx.lineWidth = 2;
      ctx.stroke();

      // In-plot legend pill
      window.Viz.roundRect(ctx, padL + 10, padT + 10, 314, 28, 6);
      ctx.fillStyle = p.dark ? "rgba(18, 23, 33, 0.88)" : "rgba(255, 255, 255, 0.90)";
      ctx.fill();
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1;
      ctx.stroke();

      const legends = [
        ["SGD", p.coral, 20],
        ["SGD + Momentum", p.amber, 84],
        ["AdamW", p.teal, 224]
      ];
      ctx.font = "700 11.5px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      legends.forEach(([lbl, col, dx]) => {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(padL + 10 + dx, padT + 24, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = p.ink;
        ctx.fillText(lbl, padL + 19 + dx, padT + 24);
      });

      // Hint top-right
      ctx.fillStyle = p.inkMuted;
      ctx.font = "500 11px var(--font-sans, Inter, sans-serif)";
      ctx.textAlign = "right";
      ctx.fillText("点击画布任意位置重设起点 (x₀, y₀)", padL + plotW - 10, padT + 24);

      ctx.restore();

      // Plot border
      window.Viz.roundRect(ctx, padL, padT, plotW, plotH, 8);
      ctx.strokeStyle = p.border;
      ctx.lineWidth = 1.2;
      ctx.stroke();

      // Axis ticks
      ctx.fillStyle = p.inkMuted;
      ctx.font = "500 10.5px var(--font-mono, monospace)";
      ctx.textAlign = "center";
      ctx.textBaseline = "alphabetic";
      [-4, -2, 0, 2, 4].forEach((xv) => {
        ctx.fillText(xv.toString(), toPxX(xv), H - 10);
      });
      ctx.fillText("x (平缓方向, 曲率 0.1)", padL + plotW - 74, H - 10);

      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      [-2, -1, 0, 1, 2].forEach((yv) => {
        ctx.fillText(yv.toString(), padL - 8, toPxY(yv));
      });

      // Metrics readout
      const sLast = sgdPath[sgdPath.length - 1];
      const mLast = momPath[momPath.length - 1];
      const aLast = adamPath[adamPath.length - 1];
      const fmtLoss = (pt) => {
        const l = lossFn(pt.x, pt.y);
        if (!Number.isFinite(l) || l > 500) return "💥 发散!";
        return l < 0.001 ? l.toExponential(1) : l.toFixed(4);
      };

      if (mStep) mStep.textContent = `${curStep} / ${MAX_STEPS}`;
      if (mSgd) mSgd.textContent = fmtLoss(sLast);
      if (mMom) mMom.textContent = fmtLoss(mLast);
      if (mAdam) mAdam.textContent = fmtLoss(aLast);
    }

    function stopAnim() {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
        if (btnPlay) btnPlay.textContent = "▶ 播放";
      }
    }

    function tick(ts) {
      if (ts - lastTick >= 95) {
        lastTick = ts;
        if (curStep < MAX_STEPS) {
          curStep++;
          render();
        } else {
          stopAnim();
          return;
        }
      }
      rafId = requestAnimationFrame(tick);
    }

    btnPlay?.addEventListener("click", () => {
      if (rafId !== null) {
        stopAnim();
        return;
      }
      if (curStep >= MAX_STEPS) curStep = 0;
      btnPlay.textContent = "⏸ 暂停";
      lastTick = 0;
      rafId = requestAnimationFrame(tick);
    });

    btnStep?.addEventListener("click", () => {
      stopAnim();
      if (curStep < MAX_STEPS) curStep++;
      render();
    });

    btnReset?.addEventListener("click", () => {
      stopAnim();
      curStep = 0;
      render();
    });

    [slLr, slBeta].forEach((sl) => {
      sl?.addEventListener("input", () => {
        render();
      });
    });

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * 760;
      const py = ((e.clientY - rect.top) / rect.height) * 340;
      const padL = 44, padR = 18, padT = 18, padB = 30;
      const plotW = 760 - padL - padR;
      const plotH = 340 - padT - padB;
      if (px >= padL && px <= padL + plotW && py >= padT && py <= padT + plotH) {
        startPt = {
          x: XMIN + ((px - padL) / plotW) * (XMAX - XMIN),
          y: YMAX - ((py - padT) / plotH) * (YMAX - YMIN)
        };
        stopAnim();
        curStep = Math.max(curStep, 18);
        render();
      }
    });

    canvas.style.cursor = "crosshair";
    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initAutogradViz();
    initOptimViz();
  });
})();
