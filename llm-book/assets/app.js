/* ==========================================================================
   LLM Systems Textbook — Shared Shell, Theme, TOC, Syntax, KaTeX
   Works over both http:// and file:// without CORS/ES-module issues.
   ========================================================================== */
(function () {
  const CHAPTERS = [
    { id: "index", num: "00", title: "路线图与导读", file: "index.html", time: "10m", part: "概览" },
    { id: "ch01", num: "01", title: "Tensor 内存布局与向量化", file: "ch01.html", time: "35m", part: "Part I · 计算与学习基础" },
    { id: "ch02", num: "02", title: "Autograd 计算图与 AdamW", file: "ch02.html", time: "45m", part: "Part I · 计算与学习基础" },
    { id: "ch03", num: "03", title: "Linear、MLP、Softmax 与归一化", file: "ch03.html", time: "40m", part: "Part I · 计算与学习基础" },
    { id: "ch04", num: "04", title: "语言建模、BPE 与 Decoding", file: "ch04.html", time: "40m", part: "Part II · Transformer 与 LLM 核心" },
    { id: "ch05", num: "05", title: "Attention、Multi-Head 与 RoPE", file: "ch05.html", time: "55m", part: "Part II · Transformer 与 LLM 核心" },
    { id: "ch06", num: "06", title: "现代 Transformer 与手写 Mini-GPT", file: "ch06.html", time: "60m", part: "Part II · Transformer 与 LLM 核心" },
    { id: "ch07", num: "07", title: "GPU、Roofline 与 FlashAttention", file: "ch07.html", time: "50m", part: "Part III · 硬件性能与规模化训练" },
    { id: "ch08", num: "08", title: "预训练工程、混合精度与 Scaling Laws", file: "ch08.html", time: "45m", part: "Part III · 硬件性能与规模化训练" },
    { id: "ch09", num: "09", title: "分布式并行：DDP、FSDP、TP 与 PP", file: "ch09.html", time: "55m", part: "Part III · 硬件性能与规模化训练" },
    { id: "ch10", num: "10", title: "后训练与对齐：SFT、LoRA、DPO 与 RLVR", file: "ch10.html", time: "45m", part: "Part IV · 后训练与生产级 Serving" },
    { id: "ch11", num: "11", title: "高效推理：KV Cache、量化与投机采样", file: "ch11.html", time: "50m", part: "Part IV · 后训练与生产级 Serving" },
    { id: "ch12", num: "12", title: "LLM Serving：Continuous Batching 与 PagedAttention", file: "ch12.html", time: "50m", part: "Part IV · 后训练与生产级 Serving" },
  ];

  window.LLMBook = { CHAPTERS };

  /* ── 1. Theme Management ─────────────────────────────────── */
  function getSavedTheme() {
    try {
      const t = localStorage.getItem("llm-book-theme");
      if (t === "dark" || t === "light") return t;
    } catch (_) {}
    return "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem("llm-book-theme", theme); } catch (_) {}
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = theme === "dark" ? "☀ 浅色" : "☾ 深色";
      btn.setAttribute("aria-label", theme === "dark" ? "切换到浅色模式" : "切换到深色模式");
    });
    window.dispatchEvent(new CustomEvent("llmbook:theme", { detail: { theme } }));
  }

  // Apply before paint if script is deferred; safe on DOMContentLoaded too.
  applyTheme(getSavedTheme());

  /* ── 2. Build Sidebar Navigation ─────────────────────────── */
  function buildSidebar() {
    const activeId = document.body.dataset.chapter || "index";
    const sidebar = document.getElementById("book-sidebar");
    if (!sidebar) return;

    const parts = [];
    const byPart = new Map();
    CHAPTERS.forEach((c) => {
      if (!byPart.has(c.part)) {
        byPart.set(c.part, []);
        parts.push(c.part);
      }
      byPart.get(c.part).push(c);
    });

    let navHtml = `
      <div class="sidebar-header">
        <a class="sidebar-brand" href="index.html">
          <span class="brand-kicker">Systems → LLM</span>
          <span class="brand-title">面向系统工程师的<br>LLM 原理与实践</span>
        </a>
        <button class="icon-btn" data-theme-toggle type="button">☾ 深色</button>
      </div>
    `;

    parts.forEach((part) => {
      navHtml += `<div class="nav-part"><div class="nav-part-label">${part}</div><ul class="nav-list">`;
      byPart.get(part).forEach((c) => {
        const cls = c.id === activeId ? "nav-link active" : "nav-link";
        navHtml += `
          <li>
            <a class="${cls}" href="${c.file}">
              <span class="nav-num">${c.num}</span>
              <span>${c.title}</span>
              <span class="nav-time">${c.time}</span>
            </a>
          </li>`;
      });
      navHtml += `</ul></div>`;
    });

    navHtml += `
      <div class="sidebar-footer">
        基于 <em>Dive into Deep Learning</em> 精简重构 · 原生 PyTorch · 12 章交互式教材
      </div>`;

    sidebar.innerHTML = navHtml;
  }

  /* ── 3. Build Prev / Next Chapter Footer ─────────────────── */
  function buildPager() {
    const activeId = document.body.dataset.chapter;
    const footer = document.getElementById("chapter-footer");
    if (!footer || !activeId) return;

    const idx = CHAPTERS.findIndex((c) => c.id === activeId);
    if (idx < 0) return;
    const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
    const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;

    footer.innerHTML = `
      ${prev ? `<a class="pager-card prev" href="${prev.file}">
        <span class="pager-dir">← 上一章</span>
        <span class="pager-title">${prev.num === "00" ? "" : `第 ${parseInt(prev.num, 10)} 章 · `}${prev.title}</span>
      </a>` : `<div></div>`}
      ${next ? `<a class="pager-card next" href="${next.file}">
        <span class="pager-dir">下一章 →</span>
        <span class="pager-title">第 ${parseInt(next.num, 10)} 章 · ${next.title}</span>
      </a>` : `<div></div>`}
    `;
  }

  /* ── 4. Build Right Scrollspy TOC ────────────────────────── */
  function buildToc() {
    const tocEl = document.getElementById("page-toc");
    const article = document.querySelector(".article");
    if (!tocEl || !article) return;

    const headings = Array.from(article.querySelectorAll("h2, h3")).filter(
      (h) => !h.closest(".viz-card") && !h.closest(".syllabus-card")
    );
    if (!headings.length) return;

    let html = `<div class="toc-title">本页目录</div><ul class="toc-list">`;
    headings.forEach((h, i) => {
      if (!h.id) h.id = `sec-${i + 1}`;
      const cls = h.tagName === "H3" ? "toc-h3" : "toc-h2";
      html += `<li class="${cls}"><a href="#${h.id}">${h.textContent}</a></li>`;
    });
    html += `</ul>`;
    tocEl.innerHTML = html;

    const links = Array.from(tocEl.querySelectorAll("a"));
    function onScroll() {
      const y = window.scrollY + 120;
      let activeIdx = 0;
      headings.forEach((h, i) => {
        if (h.offsetTop <= y) activeIdx = i;
      });
      links.forEach((a, i) => a.classList.toggle("active", i === activeIdx));
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* ── 5. Reading Progress Bar ─────────────────────────────── */
  function initProgress() {
    const bar = document.getElementById("reading-progress");
    if (!bar) return;
    function update() {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
      bar.style.width = `${pct.toFixed(1)}%`;
    }
    window.addEventListener("scroll", update, { passive: true });
    update();
  }

  /* ── 6. Lightweight Python Syntax Highlighter & Copy ─────── */
  const PY_KEYWORDS = new Set([
    "False","None","True","and","as","assert","async","await","break","class",
    "continue","def","del","elif","else","except","finally","for","from","global",
    "if","import","in","is","lambda","nonlocal","not","or","pass","raise","return",
    "try","while","with","yield"
  ]);
  const PY_BUILTINS = new Set([
    "print","len","range","enumerate","zip","sum","min","max","abs","round","int",
    "float","str","list","dict","set","tuple","bool","isinstance","super","type",
    "sorted","reversed","any","all","math","torch","nn","F","Tensor"
  ]);

  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightPython(code) {
    const tokenRe = /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_][A-Za-z0-9_]*\b)/g;
    let out = "";
    let last = 0;
    let m;
    while ((m = tokenRe.exec(code)) !== null) {
      if (m.index > last) out += escapeHtml(code.slice(last, m.index));
      const tok = m[0];
      if (tok.startsWith("#")) {
        out += `<span class="tok-com">${escapeHtml(tok)}</span>`;
      } else if (tok.startsWith('"') || tok.startsWith("'")) {
        out += `<span class="tok-str">${escapeHtml(tok)}</span>`;
      } else if (/^\d/.test(tok)) {
        out += `<span class="tok-num">${tok}</span>`;
      } else if (PY_KEYWORDS.has(tok)) {
        out += `<span class="tok-kw">${tok}</span>`;
      } else if (PY_BUILTINS.has(tok)) {
        out += `<span class="tok-cls">${tok}</span>`;
      } else {
        const after = code.slice(tokenRe.lastIndex, tokenRe.lastIndex + 1);
        if (after === "(") {
          out += `<span class="tok-fn">${tok}</span>`;
        } else {
          out += escapeHtml(tok);
        }
      }
      last = tokenRe.lastIndex;
    }
    if (last < code.length) out += escapeHtml(code.slice(last));
    return out;
  }

  function initCodeBlocks() {
    document.querySelectorAll(".code-block").forEach((block) => {
      const codeEl = block.querySelector("pre > code");
      if (!codeEl) return;
      const raw = codeEl.textContent;
      if (codeEl.classList.contains("lang-python")) {
        codeEl.innerHTML = highlightPython(raw);
      }
      const btn = block.querySelector(".copy-btn");
      if (btn) {
        btn.addEventListener("click", () => {
          navigator.clipboard?.writeText(raw).then(() => {
            btn.textContent = "已复制 ✓";
            btn.classList.add("copied");
            setTimeout(() => {
              btn.textContent = "复制代码";
              btn.classList.remove("copied");
            }, 1500);
          });
        });
      }
    });
  }

  /* ── 7. Mobile Drawer & Theme Toggle Bindings ────────────── */
  function initControls() {
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "light";
        applyTheme(cur === "dark" ? "light" : "dark");
      });
    });

    const sidebar = document.getElementById("book-sidebar");
    const backdrop = document.getElementById("sidebar-backdrop");
    const menuBtn = document.getElementById("mobile-menu-btn");
    function closeDrawer() {
      sidebar?.classList.remove("open");
      backdrop?.classList.remove("open");
    }
    menuBtn?.addEventListener("click", () => {
      sidebar?.classList.toggle("open");
      backdrop?.classList.toggle("open");
    });
    backdrop?.addEventListener("click", closeDrawer);
  }

  /* ── 8. KaTeX Auto-Render ────────────────────────────────── */
  function initMath() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    buildSidebar();
    buildPager();
    buildToc();
    initProgress();
    initCodeBlocks();
    initControls();
    applyTheme(getSavedTheme());
    initMath();
  });
})();
