/* ==========================================================================
   LLM Systems Textbook — Shared Interactive Visualization Utilities
   Theme-aware palette, HiDPI Canvas setup, color ramps, SVG helpers.
   ========================================================================== */
(function () {
  function palette() {
    const dark = document.documentElement.getAttribute("data-theme") === "dark";
    return dark
      ? {
          dark: true,
          bg: "#161c27",
          bgSubtle: "#1d2433",
          surface: "#121721",
          grid: "#263044",
          border: "#344158",
          ink: "#e8ecf4",
          inkSec: "#a1adc2",
          inkMuted: "#6f7c94",
          blue: "#60a5fa",
          blueSoft: "rgba(96, 165, 250, 0.20)",
          coral: "#fb7185",
          coralSoft: "rgba(251, 113, 133, 0.22)",
          teal: "#2dd4bf",
          tealSoft: "rgba(45, 212, 191, 0.20)",
          indigo: "#818cf8",
          indigoSoft: "rgba(129, 140, 248, 0.22)",
          amber: "#fbbf24",
          amberSoft: "rgba(251, 191, 36, 0.22)",
          green: "#4ade80",
          greenSoft: "rgba(74, 222, 128, 0.20)",
          purple: "#c084fc",
        }
      : {
          dark: false,
          bg: "#ffffff",
          bgSubtle: "#f3f1ea",
          surface: "#faf9f5",
          grid: "#e8e4da",
          border: "#d5cfc0",
          ink: "#1a1d24",
          inkSec: "#4a5264",
          inkMuted: "#767f94",
          blue: "#2563eb",
          blueSoft: "rgba(37, 99, 235, 0.14)",
          coral: "#e05a47",
          coralSoft: "rgba(224, 90, 71, 0.16)",
          teal: "#0d9488",
          tealSoft: "rgba(13, 148, 136, 0.15)",
          indigo: "#4f46e5",
          indigoSoft: "rgba(79, 70, 229, 0.14)",
          amber: "#d97706",
          amberSoft: "rgba(217, 119, 6, 0.16)",
          green: "#16a34a",
          greenSoft: "rgba(22, 163, 74, 0.14)",
          purple: "#7c3aed",
        };
  }

  function setupCanvas(canvas, logicalW, logicalH) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(logicalW * dpr);
    canvas.height = Math.round(logicalH * dpr);
    canvas.style.aspectRatio = `${logicalW} / ${logicalH}`;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w: logicalW, h: logicalH };
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rad = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.arcTo(x + w, y, x + w, y + h, rad);
    ctx.arcTo(x + w, y + h, x, y + h, rad);
    ctx.arcTo(x, y + h, x, y, rad);
    ctx.arcTo(x, y, x + w, y, rad);
    ctx.closePath();
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, width = 1.8, headLen = 8) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - headLen * 0.7 * Math.cos(ang), y2 - headLen * 0.7 * Math.sin(ang));
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(ang - 0.42), y2 - headLen * Math.sin(ang - 0.42));
    ctx.lineTo(x2 - headLen * Math.cos(ang + 0.42), y2 - headLen * Math.sin(ang + 0.42));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  // Smooth sequential heat color (0..1) suitable for light or dark mode
  function heatColor(t, dark) {
    const x = Math.max(0, Math.min(1, t));
    if (dark) {
      const r = Math.round(28 + x * 215);
      const g = Math.round(42 + Math.sin(x * Math.PI) * 95 + x * 45);
      const b = Math.round(78 + (1 - x) * 120);
      return `rgb(${r},${g},${b})`;
    }
    const r = Math.round(244 - x * 207);
    const g = Math.round(246 - x * 148);
    const b = Math.round(252 - x * 17);
    return `rgb(${r},${g},${b})`;
  }

  function onThemeChange(fn) {
    window.addEventListener("llmbook:theme", fn);
  }

  function fmtNum(v, digits = 2) {
    if (!Number.isFinite(v)) return "∞";
    if (Math.abs(v) >= 1e12) return (v / 1e12).toFixed(digits) + "T";
    if (Math.abs(v) >= 1e9) return (v / 1e9).toFixed(digits) + "G";
    if (Math.abs(v) >= 1e6) return (v / 1e6).toFixed(digits) + "M";
    if (Math.abs(v) >= 1e3) return (v / 1e3).toFixed(digits) + "K";
    return v.toFixed(digits);
  }

  window.Viz = {
    palette,
    setupCanvas,
    roundRect,
    drawArrow,
    heatColor,
    onThemeChange,
    fmtNum,
  };
})();
