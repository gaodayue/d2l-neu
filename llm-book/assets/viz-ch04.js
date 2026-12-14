/* ==========================================================================
   Chapter 4 Interactive Visualizations
   - Viz 4A (#viz-bpe): Step-by-Step Byte-Level BPE Merge Simulator
   - Viz 4B (#viz-decoding): Interactive Temperature / Top-k / Top-p Sampler
   ========================================================================== */
(function () {
  const utf8Enc = new TextEncoder();
  const utf8Dec = new TextDecoder("utf-8", { fatal: false });

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function bytesLabel(bytesArr) {
    const raw = utf8Dec.decode(new Uint8Array(bytesArr));
    return raw
      .replace(/ /g, "␣")
      .replace(/\n/g, "↵")
      .replace(/\t/g, "⇥");
  }

  /* ========================================================================
     Viz 4A: Step-by-Step BPE Tokenizer Merge Simulator (#viz-bpe)
     ======================================================================== */
  function initBPEViz() {
    const root = document.getElementById("viz-bpe");
    if (!root || !window.Viz) return;

    const PRESETS = [
      { label: "malloc_free_malloc_buffer", text: "malloc_free_malloc_buffer" },
      { label: "low lower lowest newer", text: "low lower lowest newer" },
      { label: "def attention(q, k, v):", text: "def attention(q, k, v): return attention(q, k, v)" },
    ];

    const inputEl = root.querySelector("#bpe-input");
    const btnStep = root.querySelector("#bpe-step");
    const btnAuto = root.querySelector("#bpe-auto");
    const btnReset = root.querySelector("#bpe-reset");
    const presetBtns = root.querySelectorAll("[data-bpe-preset]");
    const tokensHost = root.querySelector("#bpe-tokens");
    const pairsHost = root.querySelector("#bpe-pairs");
    const vocabHost = root.querySelector("#bpe-vocab");
    const mBytes = root.querySelector("#bpe-m-bytes");
    const mTokens = root.querySelector("#bpe-m-tokens");
    const mRatio = root.querySelector("#bpe-m-ratio");
    const mSteps = root.querySelector("#bpe-m-steps");

    let state = null;
    let timer = null;

    function stopAuto() {
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (btnAuto) {
        btnAuto.textContent = "▶ 自动演示";
        btnAuto.classList.remove("active");
      }
    }

    function resetFromText(text) {
      stopAuto();
      const rawBytes = Array.from(utf8Enc.encode(text || "malloc_free_malloc_buffer"));
      const vocab = new Map();
      for (let i = 0; i < 256; i++) vocab.set(i, [i]);
      state = {
        rawLen: rawBytes.length,
        ids: rawBytes.slice(),
        vocab,
        merges: [], // { newId, a, b, freq, label }
        lastNewId: null,
      };
      render();
    }

    function computePairStats(ids) {
      const counts = new Map();
      for (let i = 0; i + 1 < ids.length; i++) {
        const key = `${ids[i]},${ids[i + 1]}`;
        counts.set(key, (counts.get(key) || 0) + 1);
      }
      const list = Array.from(counts.entries()).map(([k, freq]) => {
        const [a, b] = k.split(",").map(Number);
        return { a, b, freq, key: k };
      });
      list.sort((x, y) => y.freq - x.freq || x.a - y.a || x.b - y.b);
      return list;
    }

    function stepOnce() {
      if (!state) return false;
      const pairs = computePairStats(state.ids);
      if (!pairs.length || pairs[0].freq < 2) {
        stopAuto();
        render();
        return false;
      }
      const best = pairs[0];
      const newId = 256 + state.merges.length;
      const mergedBytes = [...state.vocab.get(best.a), ...state.vocab.get(best.b)];
      state.vocab.set(newId, mergedBytes);

      const nextIds = [];
      for (let i = 0; i < state.ids.length; ) {
        if (i + 1 < state.ids.length && state.ids[i] === best.a && state.ids[i + 1] === best.b) {
          nextIds.push(newId);
          i += 2;
        } else {
          nextIds.push(state.ids[i]);
          i += 1;
        }
      }
      state.ids = nextIds;
      state.lastNewId = newId;
      state.merges.push({
        newId,
        a: best.a,
        b: best.b,
        aLabel: bytesLabel(state.vocab.get(best.a)),
        bLabel: bytesLabel(state.vocab.get(best.b)),
        label: bytesLabel(mergedBytes),
        freq: best.freq,
      });
      render();
      return true;
    }

    function render() {
      if (!state) return;
      const p = window.Viz.palette();
      const pairs = computePairStats(state.ids);
      const best = pairs.length && pairs[0].freq >= 2 ? pairs[0] : null;

      // Mark indices participating in the next highest-frequency pair (non-overlapping greedy)
      const hiPair = new Set();
      if (best) {
        for (let i = 0; i + 1 < state.ids.length; ) {
          if (state.ids[i] === best.a && state.ids[i + 1] === best.b) {
            hiPair.add(i);
            hiPair.add(i + 1);
            i += 2;
          } else {
            i += 1;
          }
        }
      }

      // 1. Token pill strip
      let pillsHtml = `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">`;
      state.ids.forEach((id, idx) => {
        const lbl = escapeHtml(bytesLabel(state.vocab.get(id)));
        const isBest = hiPair.has(idx);
        const isNew = id === state.lastNewId;
        const isMerged = id >= 256;
        let bg = p.bgSubtle;
        let border = p.border;
        let color = p.ink;
        let idColor = p.inkMuted;
        if (isBest) {
          bg = p.coralSoft;
          border = p.coral;
          color = p.coral;
          idColor = p.coral;
        } else if (isNew) {
          bg = p.tealSoft;
          border = p.teal;
          color = p.teal;
          idColor = p.teal;
        } else if (isMerged) {
          bg = p.blueSoft;
          border = p.blue;
          color = p.ink;
          idColor = p.blue;
        }
        pillsHtml += `<span style="display:inline-flex;flex-direction:column;align-items:center;padding:4px 8px;border-radius:6px;border:1.5px solid ${border};background:${bg};font-family:var(--font-mono);line-height:1.25;min-width:30px;">
          <span style="font-size:13px;font-weight:700;color:${color};">${lbl}</span>
          <span style="font-size:10px;color:${idColor};">#${id}</span>
        </span>`;
      });
      pillsHtml += `</div>`;

      const hintHtml = best
        ? `<div style="margin-top:10px;font-size:12.5px;color:${p.inkSec};">
             下一步将合并高频相邻对 <strong style="color:${p.coral};font-family:var(--font-mono);">(${escapeHtml(bytesLabel(state.vocab.get(best.a)))} + ${escapeHtml(bytesLabel(state.vocab.get(best.b)))})</strong>
             （出现 <strong>${best.freq}</strong> 次）→ 新 Token ID <strong style="font-family:var(--font-mono);color:${p.teal};">#${256 + state.merges.length}</strong>
           </div>`
        : `<div style="margin-top:10px;font-size:12.5px;color:${p.teal};font-weight:600;">
             ✓ 所有相邻对频次均 &lt; 2，合并收敛！可点击「重置」或切换样本继续实验。
           </div>`;
      tokensHost.innerHTML = pillsHtml + hintHtml;

      // 2. Top pair frequency mini bars
      const topPairs = pairs.slice(0, 6);
      const maxF = topPairs.length ? topPairs[0].freq : 1;
      let pairHtml = `<div style="font-size:12px;font-weight:700;color:${p.ink};margin-bottom:8px;">当前最高频相邻字节/Token 对</div>`;
      if (!topPairs.length) {
        pairHtml += `<div style="font-size:12px;color:${p.inkMuted};">序列仅剩 1 个 Token</div>`;
      } else {
        topPairs.forEach((pr, idx) => {
          const la = escapeHtml(bytesLabel(state.vocab.get(pr.a)));
          const lb = escapeHtml(bytesLabel(state.vocab.get(pr.b)));
          const pct = Math.max(8, (pr.freq / maxF) * 100);
          const col = idx === 0 && pr.freq >= 2 ? p.coral : p.blue;
          pairHtml += `<div style="display:grid;grid-template-columns:110px 1fr 30px;gap:8px;align-items:center;margin-bottom:5px;font-family:var(--font-mono);font-size:12px;">
            <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:${idx === 0 && pr.freq >= 2 ? p.coral : p.inkSec};">${la} + ${lb}</span>
            <div style="height:10px;background:${p.bgSubtle};border-radius:4px;overflow:hidden;">
              <div style="width:${pct}%;height:100%;background:${col};border-radius:4px;"></div>
            </div>
            <span style="text-align:right;font-weight:700;color:${col};">${pr.freq}</span>
          </div>`;
        });
      }
      pairsHost.innerHTML = pairHtml;

      // 3. Learned Merge Table
      let vocabHtml = `<div style="font-size:12px;font-weight:700;color:${p.ink};margin-bottom:8px;">已学习的合并规则表（基础 256 Bytes + 新增）</div>`;
      if (!state.merges.length) {
        vocabHtml += `<div style="font-size:12px;color:${p.inkMuted};">尚未执行合并，点击「单步合并」开始压缩。</div>`;
      } else {
        vocabHtml += `<div style="max-height:142px;overflow-y:auto;display:flex;flex-direction:column;gap:4px;">`;
        state.merges
          .slice()
          .reverse()
          .forEach((m) => {
            const isLatest = m.newId === state.lastNewId;
            vocabHtml += `<div style="display:flex;align-items:center;justify-content:space-between;padding:4px 8px;border-radius:5px;font-family:var(--font-mono);font-size:12px;background:${isLatest ? p.tealSoft : p.bgSubtle};border:1px solid ${isLatest ? p.teal : p.border};">
              <span><strong style="color:${isLatest ? p.teal : p.blue};">#${m.newId}</strong> ← ${escapeHtml(m.aLabel)} + ${escapeHtml(m.bLabel)}</span>
              <span style="font-weight:700;color:${p.ink};">"${escapeHtml(m.label)}" <span style="color:${p.inkMuted};font-weight:400;">(×${m.freq})</span></span>
            </div>`;
          });
        vocabHtml += `</div>`;
      }
      vocabHost.innerHTML = vocabHtml;

      // 4. Metrics
      mBytes.textContent = `${state.rawLen} B`;
      mTokens.textContent = `${state.ids.length} tok`;
      const ratio = state.ids.length > 0 ? state.rawLen / state.ids.length : 1;
      mRatio.textContent = `${ratio.toFixed(2)}×`;
      mSteps.textContent = `${state.merges.length} / ${256 + state.merges.length}`;

      if (btnStep) btnStep.disabled = !best;
    }

    btnStep?.addEventListener("click", () => {
      stopAuto();
      stepOnce();
    });
    btnReset?.addEventListener("click", () => resetFromText(inputEl.value));
    btnAuto?.addEventListener("click", () => {
      if (timer) {
        stopAuto();
        return;
      }
      btnAuto.textContent = "⏸ 暂停演示";
      btnAuto.classList.add("active");
      if (!stepOnce()) return;
      timer = setInterval(() => {
        if (!stepOnce()) stopAuto();
      }, 650);
    });
    inputEl?.addEventListener("input", () => resetFromText(inputEl.value));

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.bpePreset);
        const preset = PRESETS[idx];
        if (!preset) return;
        presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
        inputEl.value = preset.text;
        resetFromText(preset.text);
      });
    });

    resetFromText(inputEl ? inputEl.value : PRESETS[0].text);
    window.Viz.onThemeChange(render);
  }

  /* ========================================================================
     Viz 4B: Interactive Decoding Strategy Visualizer (#viz-decoding)
     ======================================================================== */
  function initDecodingViz() {
    const root = document.getElementById("viz-decoding");
    if (!root || !window.Viz) return;

    const CONTEXTS = {
      sharp: {
        prompt: 'void *p = malloc(n); if (p == ',
        tokens: ["NULL", "nullptr", "0", "buf", "err", "ptr", "size", "void", "free", "exit"],
        logits: [4.6, 3.8, 3.1, 1.9, 1.4, 0.9, 0.2, -0.3, -0.8, -1.5],
      },
      flat: {
        prompt: "// Next subsystem to optimize: ",
        tokens: ["cache", "alloc", "lock", "sched", "io", "net", "rpc", "gc", "simd", "jit"],
        logits: [2.4, 2.2, 2.0, 1.8, 1.6, 1.3, 1.0, 0.7, 0.3, -0.1],
      },
    };

    const canvas = root.querySelector("#dec-canvas");
    const slTemp = root.querySelector("#dec-temp");
    const slTopK = root.querySelector("#dec-topk");
    const slTopP = root.querySelector("#dec-topp");
    const valTemp = root.querySelector("#dec-temp-val");
    const valTopK = root.querySelector("#dec-topk-val");
    const valTopP = root.querySelector("#dec-topp-val");
    const btnSample = root.querySelector("#dec-sample-btn");
    const ctxBtns = root.querySelectorAll("[data-dec-ctx]");
    const promptEl = root.querySelector("#dec-prompt-text");
    const tapeEl = root.querySelector("#dec-sample-tape");
    const mKept = root.querySelector("#dec-m-kept");
    const mEntropy = root.querySelector("#dec-m-entropy");
    const mTop1 = root.querySelector("#dec-m-top1");
    const mSampled = root.querySelector("#dec-m-sampled");

    let curCtxKey = "sharp";
    let lastSampledIdx = -1;
    let drawHistory = [];

    function computeDist() {
      const ctx = CONTEXTS[curCtxKey];
      const temp = Number(slTemp.value);
      const topK = Number(slTopK.value);
      const topP = Number(slTopP.value);

      // Base probabilities at temperature (or greedy)
      const n = ctx.logits.length;
      let rawProbs;
      if (temp <= 0.001) {
        rawProbs = new Array(n).fill(0);
        rawProbs[0] = 1.0;
      } else {
        const scaled = ctx.logits.map((v) => v / temp);
        const mx = Math.max(...scaled);
        const exps = scaled.map((v) => Math.exp(v - mx));
        const sum = exps.reduce((a, b) => a + b, 0);
        rawProbs = exps.map((e) => e / sum);
      }

      // Items are already sorted descending by logit; keep explicit sort for clarity
      const items = ctx.tokens.map((tok, idx) => ({
        tok,
        logit: ctx.logits[idx],
        rawP: rawProbs[idx],
      }));
      items.sort((a, b) => b.logit - a.logit);

      // Compute cumulative raw prob for top-p visualization
      let cum = 0;
      let cutoffIdx = n - 1;
      items.forEach((it, i) => {
        const prevCum = cum;
        cum += it.rawP;
        it.cumRaw = cum;
        const passK = temp <= 0.001 ? i === 0 : i < topK;
        const passP = temp <= 0.001 ? i === 0 : prevCum < topP || i === 0;
        it.kept = passK && passP;
        if (it.kept) cutoffIdx = i;
      });

      const keptMass = items.reduce((s, it) => s + (it.kept ? it.rawP : 0), 0);
      items.forEach((it) => {
        it.finalP = it.kept && keptMass > 0 ? it.rawP / keptMass : 0;
      });

      const entropy = items.reduce(
        (h, it) => (it.finalP > 1e-12 ? h - it.finalP * Math.log2(it.finalP) : h),
        0
      );
      const keptCount = items.filter((it) => it.kept).length;
      return { ctx, temp, topK, topP, items, entropy, keptCount, cutoffIdx };
    }

    function render() {
      const { ctx, temp, topK, topP, items, entropy, keptCount } = computeDist();
      const p = window.Viz.palette();

      valTemp.textContent = temp <= 0.001 ? "0.00 (Greedy)" : temp.toFixed(2);
      valTopK.textContent = topK >= 10 ? "OFF (10)" : String(topK);
      valTopP.textContent = topP >= 0.999 ? "1.00 (OFF)" : topP.toFixed(2);
      if (promptEl) promptEl.textContent = ctx.prompt;

      const W = 740;
      const H = 290;
      const { ctx: c } = window.Viz.setupCanvas(canvas, W, H);
      c.clearRect(0, 0, W, H);
      c.fillStyle = p.bg;
      c.fillRect(0, 0, W, H);

      const pad = { l: 48, r: 52, t: 30, b: 56 };
      const plotW = W - pad.l - pad.r;
      const plotH = H - pad.t - pad.b;

      // Grid lines (0%, 25%, 50%, 75%, 100%)
      c.strokeStyle = p.grid;
      c.lineWidth = 1;
      c.font = "11px var(--font-mono), monospace";
      c.fillStyle = p.inkMuted;
      for (let g = 0; g <= 4; g++) {
        const y = pad.t + plotH * (1 - g / 4);
        c.beginPath();
        c.moveTo(pad.l, y);
        c.lineTo(pad.l + plotW, y);
        c.stroke();
        c.textAlign = "right";
        c.fillText(`${g * 25}%`, pad.l - 7, y + 4);
      }

      // Right axis label for cumulative probability
      c.textAlign = "left";
      c.fillStyle = p.amber;
      c.fillText("累积概率", pad.l + plotW + 6, pad.t + 4);

      const n = items.length;
      const slotW = plotW / n;
      const barW = Math.min(44, slotW * 0.62);

      // Bars
      items.forEach((it, i) => {
        const cx = pad.l + slotW * (i + 0.5);
        const x = cx - barW / 2;

        // Faint outline of pre-truncation probability
        const rawH = it.rawP * plotH;
        if (rawH > 1) {
          c.fillStyle = it.kept ? p.blueSoft : p.bgSubtle;
          window.Viz.roundRect(c, x, pad.t + plotH - rawH, barW, rawH, 4);
          c.fill();
        }

        // Kept renormalized bar (or greyed truncated bar)
        const h = it.kept ? it.finalP * plotH : rawH;
        const y = pad.t + plotH - h;
        if (it.kept) {
          const isSampled = i === lastSampledIdx;
          c.fillStyle = isSampled ? p.coral : p.blue;
          window.Viz.roundRect(c, x, y, barW, Math.max(2, h), 4);
          c.fill();
          if (isSampled) {
            c.strokeStyle = p.coral;
            c.lineWidth = 2.2;
            window.Viz.roundRect(c, x - 3, y - 3, barW + 6, Math.max(2, h) + 6, 6);
            c.stroke();
          }
        } else {
          // Truncated candidate: muted grey bar + diagonal stripe
          c.fillStyle = p.dark ? "rgba(111,124,148,0.22)" : "rgba(148,163,184,0.28)";
          window.Viz.roundRect(c, x, y, barW, Math.max(2, h), 4);
          c.fill();
          c.strokeStyle = p.border;
          c.lineWidth = 1;
          c.stroke();
        }

        // Probability value above bar
        c.textAlign = "center";
        c.font = "600 11px var(--font-mono), monospace";
        if (it.kept) {
          c.fillStyle = i === lastSampledIdx ? p.coral : p.ink;
          c.fillText(`${(it.finalP * 100).toFixed(1)}%`, cx, Math.max(pad.t + 10, y - 6));
        } else {
          c.fillStyle = p.inkMuted;
          c.fillText("×截断", cx, Math.max(pad.t + 10, y - 6));
        }

        // Token label below axis
        c.font = `${it.kept ? "700" : "400"} 11.5px var(--font-mono), monospace`;
        c.fillStyle = i === lastSampledIdx ? p.coral : it.kept ? p.ink : p.inkMuted;
        c.fillText(it.tok, cx, pad.t + plotH + 18);

        // Logit sub-label
        c.font = "10px var(--font-mono), monospace";
        c.fillStyle = p.inkMuted;
        c.fillText(`z=${it.logit.toFixed(1)}`, cx, pad.t + plotH + 34);
      });

      // Top-p horizontal dashed threshold line
      if (temp > 0.001 && topP < 0.999) {
        const py = pad.t + plotH * (1 - topP);
        c.save();
        c.setLineDash([6, 4]);
        c.strokeStyle = p.amber;
        c.lineWidth = 1.6;
        c.beginPath();
        c.moveTo(pad.l, py);
        c.lineTo(pad.l + plotW, py);
        c.stroke();
        c.restore();
        c.fillStyle = p.amber;
        c.font = "700 11px var(--font-mono), monospace";
        c.textAlign = "left";
        c.fillText(`p=${topP.toFixed(2)}`, pad.l + plotW + 6, py + 4);
      }

      // Cumulative raw probability polyline
      c.save();
      c.strokeStyle = p.amber;
      c.lineWidth = 2;
      c.beginPath();
      items.forEach((it, i) => {
        const cx = pad.l + slotW * (i + 0.5);
        const cy = pad.t + plotH * (1 - it.cumRaw);
        if (i === 0) c.moveTo(cx, cy);
        else c.lineTo(cx, cy);
      });
      c.stroke();
      items.forEach((it, i) => {
        const cx = pad.l + slotW * (i + 0.5);
        const cy = pad.t + plotH * (1 - it.cumRaw);
        c.beginPath();
        c.arc(cx, cy, 3.2, 0, Math.PI * 2);
        c.fillStyle = it.kept ? p.amber : p.border;
        c.fill();
      });
      c.restore();

      // Legend
      c.font = "11.5px var(--font-sans), sans-serif";
      const legItems = [
        { col: p.blue, txt: "保留并重归一化" },
        { col: p.inkMuted, txt: "截断掩码 (p=0)" },
        { col: p.amber, txt: "累积概率 / Top-p 线" },
        { col: p.coral, txt: "本次采样命中" },
      ];
      let lx = pad.l;
      legItems.forEach((lg) => {
        c.fillStyle = lg.col;
        c.fillRect(lx, 10, 10, 10);
        c.fillStyle = p.inkSec;
        c.textAlign = "left";
        c.fillText(lg.txt, lx + 14, 19);
        lx += c.measureText(lg.txt).width + 30;
      });

      // Metrics
      mKept.textContent = `${keptCount} / ${n}`;
      mEntropy.textContent = `${entropy.toFixed(2)} bits`;
      mTop1.textContent = `${(items[0].finalP * 100).toFixed(1)}% (${items[0].tok})`;
      mSampled.textContent = lastSampledIdx >= 0 ? items[lastSampledIdx].tok : "点击采样";

      if (tapeEl) {
        if (!drawHistory.length) {
          tapeEl.innerHTML = `<span style="color:${p.inkMuted};font-size:12px;">点击「采样下一个 Token」多次抽样，观察分布多样性与截断效果。</span>`;
        } else {
          tapeEl.innerHTML = drawHistory
            .map(
              (tok, idx) =>
                `<span style="display:inline-block;padding:2px 8px;border-radius:999px;font-family:var(--font-mono);font-size:12px;font-weight:600;background:${idx === drawHistory.length - 1 ? p.coralSoft : p.bgSubtle};color:${idx === drawHistory.length - 1 ? p.coral : p.ink};border:1px solid ${idx === drawHistory.length - 1 ? p.coral : p.border};">${escapeHtml(tok)}</span>`
            )
            .join(" ");
        }
      }
    }

    function sampleOnce() {
      const { items } = computeDist();
      const r = Math.random();
      let acc = 0;
      let chosen = 0;
      for (let i = 0; i < items.length; i++) {
        acc += items[i].finalP;
        if (r <= acc) {
          chosen = i;
          break;
        }
      }
      lastSampledIdx = chosen;
      drawHistory.push(items[chosen].tok);
      if (drawHistory.length > 12) drawHistory.shift();
      render();
    }

    [slTemp, slTopK, slTopP].forEach((el) => {
      el?.addEventListener("input", () => {
        lastSampledIdx = -1;
        render();
      });
    });

    btnSample?.addEventListener("click", sampleOnce);

    ctxBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        curCtxKey = btn.dataset.decCtx;
        ctxBtns.forEach((b) => b.classList.toggle("active", b === btn));
        lastSampledIdx = -1;
        drawHistory = [];
        render();
      });
    });

    render();
    window.Viz.onThemeChange(render);
  }

  document.addEventListener("DOMContentLoaded", () => {
    initBPEViz();
    initDecodingViz();
  });
})();
