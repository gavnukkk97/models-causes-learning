/* Мини-библиотека живых виджетов курса «Модели, причины, обучение».
 * Без зависимостей: работает и с GitHub Pages, и из локального файла.
 * Глобальный объект UI: форматирование, случайные числа с seed, немного математики,
 * элементы управления и простые SVG-графики с подсказками при наведении.
 */
(function (global) {
  "use strict";
  const UI = {};
  UI.REPO = "gavnukkk97/models-causes-learning";
  UI.REPO_URL = "https://github.com/" + UI.REPO + "/blob/main/";

  /* ---------- форматирование по-русски ---------- */
  UI.num = function (x, d) {
    if (d === undefined) d = 0;
    if (x === null || x === undefined || !isFinite(x)) return "—";
    const s = Math.abs(x).toFixed(d).split(".");
    s[0] = s[0].replace(/\B(?=(\d{3})+(?!\d))/g, " ");
    const body = s.join(",");
    return (x < 0 && Number(body.replace(",", ".").replace(/ /g, "")) !== 0 ? "−" : "") + body;
  };
  UI.pct = (p, d = 1) => UI.num(100 * p, d) + "%";
  UI.signed = (x, d = 1, unit = "") => (x > 0 ? "+" : "") + UI.num(x, d) + unit;
  UI.rub = (x) => UI.num(x, 0) + " ₽";

  /* ---------- случайные числа с seed (mulberry32) ---------- */
  UI.rng = function (seed) {
    let a = (seed >>> 0) || 1;
    const uniform = function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    let spare = null;
    const normal = function (mu = 0, sd = 1) {
      if (spare !== null) { const v = spare; spare = null; return mu + sd * v; }
      let u = 0, v = 0;
      while (u === 0) u = uniform();
      v = uniform();
      const r = Math.sqrt(-2 * Math.log(u));
      spare = r * Math.sin(2 * Math.PI * v);
      return mu + sd * r * Math.cos(2 * Math.PI * v);
    };
    return {
      uniform,
      normal,
      bernoulli: (p) => (uniform() < p ? 1 : 0),
      int: (lo, hi) => lo + Math.floor(uniform() * (hi - lo + 1)),
      choice: (arr) => arr[Math.floor(uniform() * arr.length)],
      binomial(n, p) {
        if (n > 2000) return Math.max(0, Math.min(n, Math.round(normal(n * p, Math.sqrt(n * p * (1 - p))))));
        let k = 0; for (let i = 0; i < n; i++) if (uniform() < p) k++; return k;
      },
      poisson(lam) {
        if (lam > 40) return Math.max(0, Math.round(normal(lam, Math.sqrt(lam))));
        const L = Math.exp(-lam); let k = 0, p = 1;
        do { k++; p *= uniform(); } while (p > L);
        return k - 1;
      },
    };
  };

  /* ---------- математика ---------- */
  UI.linspace = function (a, b, n) {
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = a + ((b - a) * i) / (n - 1);
    return out;
  };
  UI.sum = (arr) => arr.reduce((s, v) => s + v, 0);
  UI.mean = (arr) => UI.sum(arr) / arr.length;
  UI.sd = function (arr) {
    const m = UI.mean(arr);
    return Math.sqrt(arr.reduce((s, v) => s + (v - m) * (v - m), 0) / (arr.length - 1));
  };
  UI.quantile = function (arr, q) {
    const s = arr.slice().sort((x, y) => x - y);
    const pos = (s.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  };
  UI.cumsum = function (arr) { let c = 0; return arr.map((v) => (c += v)); };
  UI.normalize = function (arr) { const s = UI.sum(arr); return arr.map((v) => v / s); };
  UI.logistic = (x) => 1 / (1 + Math.exp(-x));
  UI.logit = (p) => Math.log(p / (1 - p));
  UI.lgamma = function (z) {
    // Ланцош, g = 7
    const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - UI.lgamma(1 - z);
    z -= 1;
    let x = c[0];
    for (let i = 1; i < 9; i++) x += c[i] / (z + i);
    const t = z + 7.5;
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
  };
  UI.logBeta = (a, b) => UI.lgamma(a) + UI.lgamma(b) - UI.lgamma(a + b);
  UI.betaPdf = function (x, a, b) {
    if (x <= 0 || x >= 1) return 0;
    return Math.exp((a - 1) * Math.log(x) + (b - 1) * Math.log(1 - x) - UI.logBeta(a, b));
  };
  UI.binomLogPmf = function (k, n, p) {
    if (p <= 0) return k === 0 ? 0 : -Infinity;
    if (p >= 1) return k === n ? 0 : -Infinity;
    return UI.lgamma(n + 1) - UI.lgamma(k + 1) - UI.lgamma(n - k + 1) + k * Math.log(p) + (n - k) * Math.log(1 - p);
  };
  UI.normalPdf = (x, mu = 0, sd = 1) => Math.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));
  UI.normalCdf = function (x, mu = 0, sd = 1) {
    const z = (x - mu) / (sd * Math.SQRT2);
    const t = 1 / (1 + 0.3275911 * Math.abs(z));
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-z * z);
    return 0.5 * (1 + (z >= 0 ? y : -y));
  };
  /* Апостериор на сетке: logPrior(θ) + logLik(θ) → нормированные веса */
  UI.gridPosterior = function (grid, logPrior, logLik) {
    const lp = grid.map((t) => logPrior(t) + logLik(t));
    const m = Math.max.apply(null, lp.filter(isFinite));
    return UI.normalize(lp.map((v) => (isFinite(v) ? Math.exp(v - m) : 0)));
  };
  /* Квантиль дискретного распределения на сетке */
  UI.gridQuantile = function (grid, w, q) {
    let c = 0;
    for (let i = 0; i < grid.length; i++) { c += w[i]; if (c >= q) return grid[i]; }
    return grid[grid.length - 1];
  };

  /* ---------- DOM и элементы управления ---------- */
  UI.el = function (tag, attrs, children) {
    const e = document.createElement(tag);
    if (attrs) for (const k in attrs) {
      if (k === "class") e.className = attrs[k];
      else if (k === "html") e.innerHTML = attrs[k];
      else if (k === "text") e.textContent = attrs[k];
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), attrs[k]);
      else e.setAttribute(k, attrs[k]);
    }
    (children || []).forEach((c) => e.appendChild(typeof c === "string" ? document.createTextNode(c) : c));
    return e;
  };
  UI.$ = (sel) => document.querySelector(sel);
  let uid = 0;

  UI.slider = function (parent, o) {
    const id = "s" + (++uid);
    const fmt = o.format || ((v) => UI.num(v, (String(o.step || 1).split(".")[1] || "").length));
    const out = UI.el("output", { for: id });
    const input = UI.el("input", { type: "range", id, min: o.min, max: o.max, step: o.step || 1, value: o.value });
    const lab = UI.el("label", { for: id }, [o.label, out]);
    const box = UI.el("div", { class: "control" }, [lab, input]);
    parent.appendChild(box);
    const get = () => Number(input.value);
    const sync = () => { out.textContent = fmt(get()); };
    input.addEventListener("input", () => { sync(); if (o.onInput) o.onInput(get()); });
    sync();
    return { el: box, input, get, set(v) { input.value = v; sync(); } };
  };
  UI.select = function (parent, o) {
    const id = "s" + (++uid);
    const sel = UI.el("select", { id });
    o.options.forEach((opt) => {
      const op = UI.el("option", { value: opt.value, text: opt.label });
      if (String(opt.value) === String(o.value)) op.selected = true;
      sel.appendChild(op);
    });
    const box = UI.el("div", { class: "control" }, [UI.el("label", { for: id, text: o.label }), sel]);
    parent.appendChild(box);
    sel.addEventListener("change", () => o.onChange && o.onChange(sel.value));
    return { el: box, get: () => sel.value, set(v) { sel.value = v; } };
  };
  UI.check = function (parent, o) {
    const input = UI.el("input", { type: "checkbox" });
    input.checked = !!o.checked;
    const box = UI.el("label", { class: "check" }, [input, o.label]);
    parent.appendChild(box);
    input.addEventListener("change", () => o.onChange && o.onChange(input.checked));
    return { el: box, get: () => input.checked, set(v) { input.checked = v; } };
  };
  UI.button = function (parent, o) {
    const b = UI.el("button", { class: o.primary ? "primary" : "", text: o.label, type: "button" });
    b.addEventListener("click", () => o.onClick && o.onClick());
    parent.appendChild(b);
    return b;
  };
  /* Блок крупных чисел: items = [{key, label}] → set(key, text) */
  UI.stats = function (parent, items) {
    const box = UI.el("div", { class: "stats" });
    const vals = {};
    items.forEach((it) => {
      const v = UI.el("div", { class: "v", text: "—" });
      vals[it.key] = v;
      box.appendChild(UI.el("div", { class: "stat" }, [UI.el("div", { class: "k", text: it.label }), v]));
    });
    parent.appendChild(box);
    return { el: box, set(key, text) { vals[key].textContent = text; } };
  };
  /* Легенда: items = [{label, color, kind: "line" | "dot" | "dash" | "area"}] */
  UI.legend = function (parent, items) {
    const box = UI.el("div", { class: "legend" });
    items.forEach((it) => {
      const sw = UI.el("span", { class: "sw " + (it.kind || "line") });
      if (it.kind === "dash") sw.style.color = it.color; else sw.style.background = it.color;
      if (it.kind === "area") { sw.style.height = "10px"; sw.style.opacity = "0.45"; }
      box.appendChild(UI.el("span", {}, [sw, it.label]));
    });
    parent.appendChild(box);
    return box;
  };
  /* Цвет по роли из CSS-переменных (учитывает тёмную тему) */
  UI.color = (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim();

  /* ---------- шкалы и деления ---------- */
  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const p = Math.pow(10, Math.floor(Math.log10(raw)));
    const e = raw / p;
    return (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * p;
  }
  UI.ticks = function (a, b, count = 5) {
    if (a === b) return [a];
    const step = niceStep(b - a, count);
    const out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    return out;
  };
  function decimalsFor(ticks) {
    if (ticks.length < 2) return 0;
    const step = Math.abs(ticks[1] - ticks[0]);
    return Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  }

  /* ---------- SVG-график ---------- */
  const NS = "http://www.w3.org/2000/svg";
  function svg(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  /*
   * UI.chart(parent, {width, height, margin, title, x: {domain, label, ticks, format}, y: {...}})
   * Рисование: chart.clear() → марки (line, area, bars, points, vline, hline, band, text).
   * Наведение: chart.hover(fn) — fn(xData) возвращает html подсказки или null; рисуется вертикальная линия.
   */
  UI.chart = function (parent, o) {
    const W = o.width || 860, H = o.height || 340;
    const m = Object.assign({ t: o.title ? 30 : 12, r: 24, b: 46, l: 60 }, o.margin || {});
    const wrap = UI.el("div", { class: "chart" });
    parent.appendChild(wrap);
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.title || "график" }, wrap);
    const tip = UI.el("div", { class: "tooltip" });
    wrap.appendChild(tip);
    const gGrid = svg("g", { class: "grid" }, root);
    const gAxes = svg("g", { class: "axis" }, root);
    const gData = svg("g", {}, root);
    const gTop = svg("g", {}, root);
    const cross = svg("line", { stroke: "var(--axis)", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" }, root);
    const overlay = svg("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, root);

    const ch = { W, H, m, root, wrap, x: Object.assign({}, o.x), y: Object.assign({}, o.y) };
    ch.sx = (v) => m.l + ((v - ch.x.domain[0]) / (ch.x.domain[1] - ch.x.domain[0])) * (W - m.l - m.r);
    ch.sy = (v) => H - m.b - ((v - ch.y.domain[0]) / (ch.y.domain[1] - ch.y.domain[0])) * (H - m.t - m.b);
    ch.ix = (px) => ch.x.domain[0] + ((px - m.l) / (W - m.l - m.r)) * (ch.x.domain[1] - ch.x.domain[0]);

    function drawAxes() {
      gGrid.innerHTML = ""; gAxes.innerHTML = "";
      const xt = ch.x.ticks || UI.ticks(ch.x.domain[0], ch.x.domain[1], ch.x.count || 6);
      const yt = ch.y.ticks || UI.ticks(ch.y.domain[0], ch.y.domain[1], ch.y.count || 5);
      const xd = decimalsFor(xt), yd = decimalsFor(yt);
      const xf = ch.x.format || ((v) => UI.num(v, xd));
      const yf = ch.y.format || ((v) => UI.num(v, yd));
      if (!ch.y.hide) yt.forEach((v) => {
        svg("line", { x1: m.l, x2: W - m.r, y1: ch.sy(v), y2: ch.sy(v) }, gGrid);
        const t = svg("text", { x: m.l - 8, y: ch.sy(v) + 4, "text-anchor": "end", class: "tick" }, gAxes);
        t.textContent = yf(v);
      });
      svg("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, gAxes);
      if (!ch.x.hide) xt.forEach((v) => {
        svg("line", { x1: ch.sx(v), x2: ch.sx(v), y1: H - m.b, y2: H - m.b + 5 }, gAxes);
        const t = svg("text", { x: ch.sx(v), y: H - m.b + 19, "text-anchor": "middle", class: "tick" }, gAxes);
        t.textContent = xf(v);
      });
      if (ch.x.label) { const t = svg("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle", class: "axis-label" }, gAxes); t.textContent = ch.x.label; }
      if (ch.y.label) { const t = svg("text", { x: 14, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axis-label", transform: `rotate(-90 14 ${(m.t + H - m.b) / 2})` }, gAxes); t.textContent = ch.y.label; }
      if (o.title) { const t = svg("text", { x: m.l, y: 18, class: "chart-title" }, gAxes); t.textContent = o.title; }
    }
    ch.setX = (domain) => { ch.x.domain = domain; };
    ch.setY = (domain) => { ch.y.domain = domain; };
    ch.clear = () => { gData.innerHTML = ""; gTop.innerHTML = ""; drawAxes(); };
    const col = (c) => (c && c.startsWith("--") ? `var(${c})` : c || "var(--series-1)");
    const path = (pts) => pts.filter((p) => isFinite(p[1])).map((p, i) => (i ? "L" : "M") + ch.sx(p[0]).toFixed(2) + "," + ch.sy(p[1]).toFixed(2)).join("");

    ch.line = (pts, s = {}) => svg("path", { d: path(pts), fill: "none", stroke: col(s.color), "stroke-width": s.width || 2, "stroke-dasharray": s.dash || "", opacity: s.opacity == null ? 1 : s.opacity, "stroke-linejoin": "round", "stroke-linecap": "round" }, s.top ? gTop : gData);
    ch.area = (pts, s = {}) => {
      const base = s.base == null ? Math.max(ch.y.domain[0], 0) : s.base;
      const d = path(pts) + `L${ch.sx(pts[pts.length - 1][0])},${ch.sy(base)}L${ch.sx(pts[0][0])},${ch.sy(base)}Z`;
      return svg("path", { d, fill: col(s.color), opacity: s.opacity == null ? 0.25 : s.opacity, stroke: "none" }, gData);
    };
    /* Полоса между двумя кривыми: lo/hi — массивы [x, y] на одной сетке x */
    ch.band = (lo, hi, s = {}) => {
      const d = path(hi) + lo.slice().reverse().map((p) => "L" + ch.sx(p[0]).toFixed(2) + "," + ch.sy(p[1]).toFixed(2)).join("") + "Z";
      return svg("path", { d, fill: col(s.color), opacity: s.opacity == null ? 0.2 : s.opacity, stroke: "none" }, gData);
    };
    /* Столбики: pts = [[x, y]], width — в единицах x; закругление 2 px у вершины */
    ch.bars = (pts, s = {}) => {
      const w = s.width || 1, gap = s.gap == null ? 2 : s.gap;
      const base = s.base == null ? 0 : s.base;
      pts.forEach((p) => {
        const x0 = ch.sx(p[0] - w / 2) + gap / 2, x1 = ch.sx(p[0] + w / 2) - gap / 2;
        const y0 = ch.sy(Math.max(base, p[1])), y1 = ch.sy(Math.min(base, p[1]));
        svg("rect", { x: x0, y: y0, width: Math.max(0.5, x1 - x0), height: Math.max(0, y1 - y0), rx: Math.min(2, (x1 - x0) / 2), fill: col(p[2] || s.color), opacity: s.opacity == null ? 1 : s.opacity }, gData);
      });
    };
    ch.points = (pts, s = {}) => pts.forEach((p) => svg("circle", { cx: ch.sx(p[0]), cy: ch.sy(p[1]), r: s.r || 4, fill: col(p[2] || s.color), opacity: s.opacity == null ? 1 : s.opacity, stroke: s.stroke || "var(--surface-1)", "stroke-width": s.ring == null ? 1.5 : s.ring }, s.top ? gTop : gData));
    ch.vline = (x, s = {}) => {
      svg("line", { x1: ch.sx(x), x2: ch.sx(x), y1: m.t, y2: H - m.b, stroke: col(s.color || "var(--truth)"), "stroke-width": s.width || 1.5, "stroke-dasharray": s.dash == null ? "5 4" : s.dash }, gTop);
      if (s.label) ch.text(x, ch.y.domain[1], s.label, { anchor: s.anchor || "start", dx: s.anchor === "end" ? -6 : 6, dy: 12, cls: "dlabel" });
    };
    ch.hline = (y, s = {}) => {
      svg("line", { x1: m.l, x2: W - m.r, y1: ch.sy(y), y2: ch.sy(y), stroke: col(s.color || "var(--truth)"), "stroke-width": s.width || 1.5, "stroke-dasharray": s.dash == null ? "5 4" : s.dash }, gTop);
      if (s.label) ch.text(ch.x.domain[1], y, s.label, { anchor: "end", dy: -6, cls: "dlabel" });
    };
    ch.rect = (x0, y0, x1, y1, s = {}) => svg("rect", { x: Math.min(ch.sx(x0), ch.sx(x1)), y: Math.min(ch.sy(y0), ch.sy(y1)), width: Math.abs(ch.sx(x1) - ch.sx(x0)), height: Math.abs(ch.sy(y1) - ch.sy(y0)), fill: col(s.color), opacity: s.opacity == null ? 0.15 : s.opacity }, gData);
    ch.text = (x, y, str, s = {}) => {
      const t = svg("text", { x: ch.sx(x) + (s.dx || 0), y: ch.sy(y) + (s.dy || 0), "text-anchor": s.anchor || "start", class: s.cls || "dlabel" }, gTop);
      if (s.color) t.setAttribute("fill", col(s.color));
      if (s.weight) t.setAttribute("font-weight", s.weight);
      t.textContent = str;
      return t;
    };
    /* Произвольный SVG-элемент в пиксельных координатах (для схем внутри графика) */
    ch.raw = (tag, attrs) => svg(tag, attrs, gTop);

    let hoverFn = null;
    ch.hover = (fn) => { hoverFn = fn; };
    function move(ev) {
      if (!hoverFn) return;
      const r = root.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * W;
      const xd = ch.ix(px);
      const html = hoverFn(xd);
      if (!html) { leave(); return; }
      const snap = typeof html === "object" ? html : { html };
      const sxp = snap.x == null ? px : ch.sx(snap.x);
      cross.setAttribute("x1", sxp); cross.setAttribute("x2", sxp);
      cross.setAttribute("y1", m.t); cross.setAttribute("y2", H - m.b);
      cross.setAttribute("visibility", "visible");
      tip.innerHTML = snap.html;
      tip.classList.add("on");
      const scale = r.width / W;
      let left = sxp * scale + 12;
      if (left + tip.offsetWidth > r.width) left = sxp * scale - tip.offsetWidth - 12;
      tip.style.left = left + "px";
      tip.style.top = Math.max(0, (ev.clientY - r.top) - tip.offsetHeight - 10) + "px";
    }
    function leave() { cross.setAttribute("visibility", "hidden"); tip.classList.remove("on"); }
    overlay.addEventListener("mousemove", move);
    overlay.addEventListener("touchmove", (e) => { if (e.touches[0]) move(e.touches[0]); }, { passive: true });
    overlay.addEventListener("mouseleave", leave);
    root.appendChild(overlay); // перехватчик наведения поверх данных
    drawAxes();
    return ch;
  };

  /* Шапка страницы виджета: крошки, заголовок, ссылка на урок */
  UI.header = function (o) {
    const page = UI.$(".page") || document.body;
    const crumbs = UI.el("div", { class: "crumbs" }, [
      UI.el("a", { href: "../index.html", text: "Все виджеты" }), " · ",
      UI.el("a", { href: UI.REPO_URL + o.lesson, text: "Урок " + o.code }),
    ]);
    page.insertBefore(crumbs, page.firstChild);
  };

  /* Найти ближайший x в массиве точек (для подсказок) */
  UI.nearest = function (pts, x) {
    let best = 0, bd = Infinity;
    for (let i = 0; i < pts.length; i++) { const d = Math.abs(pts[i][0] - x); if (d < bd) { bd = d; best = i; } }
    return pts[best];
  };

  global.UI = UI;
})(window);
