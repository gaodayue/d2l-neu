/* Interactive Concept Dependency Graph for index.html */
(function () {
  const NODES = [
    { id: "ch01", label: "01 Tensor 内存", file: "ch01.html", time: "35 min", code: "ch01_tensors_memory.py", col: 0, row: 0, part: 0, deps: [] },
    { id: "ch02", label: "02 Autograd & AdamW", file: "ch02.html", time: "45 min", code: "ch02_autograd_optim.py", col: 0, row: 1, part: 0, deps: ["ch01"] },
    { id: "ch03", label: "03 MLP & RMSNorm", file: "ch03.html", time: "40 min", code: "ch03_mlp_building_blocks.py", col: 0, row: 2, part: 0, deps: ["ch01", "ch02"] },

    { id: "ch04", label: "04 BPE & Decoding", file: "ch04.html", time: "40 min", code: "ch04_bpe_and_decoding.py", col: 1, row: 0, part: 1, deps: ["ch03"] },
    { id: "ch05", label: "05 Attention & RoPE", file: "ch05.html", time: "55 min", code: "ch05_attention_rope.py", col: 1, row: 1, part: 1, deps: ["ch01", "ch03"] },
    { id: "ch06", label: "06 手写 Mini-GPT", file: "ch06.html", time: "60 min", code: "ch06_mini_gpt.py", col: 1, row: 2, part: 1, deps: ["ch04", "ch05"] },

    { id: "ch07", label: "07 Roofline & FlashAttn", file: "ch07.html", time: "50 min", code: "ch07_roofline_flash.py", col: 2, row: 0, part: 2, deps: ["ch01", "ch05"] },
    { id: "ch08", label: "08 预训练 & Scaling", file: "ch08.html", time: "45 min", code: "ch08_pretraining_tricks.py", col: 2, row: 1, part: 2, deps: ["ch02", "ch06"] },
    { id: "ch09", label: "09 DDP/FSDP/TP/PP", file: "ch09.html", time: "55 min", code: "ch09_parallelism_sim.py", col: 2, row: 2, part: 2, deps: ["ch07", "ch08"] },

    { id: "ch10", label: "10 LoRA / DPO / RLVR", file: "ch10.html", time: "45 min", code: "ch10_lora_dpo.py", col: 3, row: 0, part: 3, deps: ["ch06", "ch08"] },
    { id: "ch11", label: "11 KV Cache & 量化", file: "ch11.html", time: "50 min", code: "ch11_kv_cache_quant_spec.py", col: 3, row: 1, part: 3, deps: ["ch06", "ch07"] },
    { id: "ch12", label: "12 PagedAttn & Serving", file: "ch12.html", time: "50 min", code: "ch12_serving_engine.py", col: 3, row: 2, part: 3, deps: ["ch11"] },
  ];

  const PART_TITLES = ["Part I · 基础", "Part II · Transformer", "Part III · 规模化训练", "Part IV · 后训练与 Serving"];
  let hovered = null;

  function ancestors(id, acc = new Set()) {
    const n = NODES.find((x) => x.id === id);
    if (!n) return acc;
    n.deps.forEach((d) => {
      if (!acc.has(d)) {
        acc.add(d);
        ancestors(d, acc);
      }
    });
    return acc;
  }

  function render() {
    const host = document.getElementById("roadmap-svg-host");
    if (!host || !window.Viz) return;
    const p = window.Viz.palette();
    const partColors = [p.indigo, p.blue, p.teal, p.coral];
    const W = 830, H = 310;
    const colX = [16, 222, 428, 634];
    const rowY = [66, 152, 238];
    const boxW = 180, boxH = 48;

    const byId = Object.fromEntries(NODES.map((n) => [n.id, n]));
    const activeSet = hovered ? new Set([hovered, ...ancestors(hovered)]) : null;

    let svg = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="font-family:var(--font-sans)">`;
    svg += `<defs><marker id="rm-arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="${p.border}"/></marker>
      <marker id="rm-arr-hi" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 8 5 L 0 9 z" fill="${p.blue}"/></marker></defs>`;

    // Part headers
    PART_TITLES.forEach((t, i) => {
      svg += `<text x="${colX[i] + boxW / 2}" y="28" text-anchor="middle" font-size="11.5" font-weight="700" fill="${partColors[i]}">${t}</text>`;
      svg += `<line x1="${colX[i] + 10}" y1="40" x2="${colX[i] + boxW - 10}" y2="40" stroke="${partColors[i]}" stroke-opacity="0.35" stroke-width="2" stroke-linecap="round"/>`;
    });

    // Edges
    NODES.forEach((n) => {
      const tx = colX[n.col], ty = rowY[n.row] + boxH / 2;
      n.deps.forEach((dId) => {
        const d = byId[dId];
        const sx = d.col === n.col ? colX[d.col] + boxW / 2 : colX[d.col] + boxW;
        const sy = d.col === n.col ? rowY[d.row] + boxH : rowY[d.row] + boxH / 2;
        const ex = d.col === n.col ? colX[n.col] + boxW / 2 : tx;
        const ey = d.col === n.col ? rowY[n.row] : ty;
        const isHi = activeSet && activeSet.has(n.id) && activeSet.has(dId);
        const dim = activeSet && !isHi;
        const stroke = isHi ? p.blue : p.border;
        const sw = isHi ? 2.2 : 1.3;
        const op = dim ? 0.2 : isHi ? 1 : 0.75;
        let pathD;
        if (d.col === n.col) {
          pathD = `M ${sx} ${sy + 2} L ${ex} ${ey - 3}`;
        } else {
          const mx = (sx + ex) / 2;
          pathD = `M ${sx + 2} ${sy} C ${mx} ${sy}, ${mx} ${ey}, ${ex - 4} ${ey}`;
        }
        svg += `<path d="${pathD}" fill="none" stroke="${stroke}" stroke-width="${sw}" stroke-opacity="${op}" marker-end="url(#${isHi ? "rm-arr-hi" : "rm-arr"})"/>`;
      });
    });

    // Nodes
    NODES.forEach((n) => {
      const x = colX[n.col], y = rowY[n.row];
      const isHov = hovered === n.id;
      const isRel = activeSet ? activeSet.has(n.id) : true;
      const c = partColors[n.part];
      const fill = isHov ? c : p.surface;
      const stroke = isHov || (activeSet && isRel) ? c : p.border;
      const txt = isHov ? "#ffffff" : p.ink;
      const sub = isHov ? "rgba(255,255,255,0.85)" : p.inkMuted;
      const op = isRel ? 1 : 0.32;

      svg += `<g class="rm-node" data-id="${n.id}" data-file="${n.file}" style="cursor:pointer;opacity:${op}">
        <rect x="${x}" y="${y}" width="${boxW}" height="${boxH}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isHov ? 2 : 1.4}"/>
        <rect x="${x}" y="${y}" width="4" height="${boxH}" rx="2" fill="${c}"/>
        <text x="${x + 13}" y="${y + 21}" font-size="12.5" font-weight="700" fill="${txt}">${n.label}</text>
        <text x="${x + 13}" y="${y + 38}" font-size="10.5" fill="${sub}">⏱ ${n.time} · 点击进入</text>
      </g>`;
    });

    svg += `</svg>`;
    host.innerHTML = svg;

    host.querySelectorAll(".rm-node").forEach((el) => {
      el.addEventListener("mouseenter", () => {
        hovered = el.dataset.id;
        const n = byId[hovered];
        document.getElementById("rm-title").textContent = n.label;
        document.getElementById("rm-time").textContent = n.time;
        document.getElementById("rm-code").textContent = `code/${n.code}`;
        render();
      });
      el.addEventListener("click", () => {
        window.location.href = el.dataset.file;
      });
    });

    const svgEl = host.querySelector("svg");
    svgEl.addEventListener("mouseleave", () => {
      if (hovered !== null) {
        hovered = null;
        document.getElementById("rm-title").textContent = "全部 12 章";
        document.getElementById("rm-time").textContent = "~9 小时";
        document.getElementById("rm-code").textContent = "code/ch01–ch12.py";
        render();
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    render();
    window.Viz?.onThemeChange(render);
  });
})();
