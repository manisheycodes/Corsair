"use strict";
// Holo: a small canvas-2D wireframe 3D engine for the holographic models. No libraries, so it runs offline.
// Any element with data-model="<name>" gets a canvas and a live model; data-global makes it follow the
// pointer anywhere on screen. Models only draw while their element is on screen.
window.Holo = (() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const TAU = Math.PI * 2, { sin, cos, min, max, abs, hypot, floor, PI } = Math;

  // ---------- geometry: meshes are { v: [[x,y,z]...], e: [[i,j]...] } ----------
  const mesh = (v = [], e = []) => ({ v, e });
  function add(m, o) { const k = m.v.length; for (const p of o.v) m.v.push(p); for (const [a, b] of o.e) m.e.push([a + k, b + k]); return m; }
  function loop(pts) { return mesh(pts, pts.map((_, i) => [i, (i + 1) % pts.length])); }
  const circle = (r, n = 64) => loop(Array.from({ length: n }, (_, i) => [r * cos(i / n * TAU), 0, r * sin(i / n * TAU)]));

  function sphereGrid(r = 1, lats = 7, lons = 10, n = 56) {
    const m = mesh();
    for (let i = 1; i <= lats; i++) {
      const phi = (i / (lats + 1)) * PI - PI / 2, y = r * sin(phi), rr = r * cos(phi);
      add(m, loop(Array.from({ length: n }, (_, k) => [rr * cos(k / n * TAU), y, rr * sin(k / n * TAU)])));
    }
    for (let j = 0; j < lons; j++) {
      const th = (j / lons) * PI;
      add(m, loop(Array.from({ length: n }, (_, k) => { const a = k / n * TAU; return [r * cos(a) * cos(th), r * sin(a), r * cos(a) * sin(th)]; })));
    }
    return m;
  }

  function icosphere(sub = 1) {
    const g = (1 + Math.sqrt(5)) / 2, norm = (p) => { const l = hypot(...p); return p.map((c) => c / l); };
    let v = [[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]].map(norm);
    let f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
      [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]];
    for (let s = 0; s < sub; s++) {
      const cache = new Map(), nf = [];
      const mid = (a, b) => {
        const k = a < b ? a + "_" + b : b + "_" + a;
        if (!cache.has(k)) { v.push(norm(v[a].map((c, i) => (c + v[b][i]) / 2))); cache.set(k, v.length - 1); }
        return cache.get(k);
      };
      for (const [a, b, c] of f) { const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a); nf.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]); }
      f = nf;
    }
    const seen = new Set(), e = [];
    for (const [a, b, c] of f) for (const [x, y] of [[a, b], [b, c], [c, a]]) {
      const k = x < y ? x + "_" + y : y + "_" + x;
      if (!seen.has(k)) { seen.add(k); e.push([x, y]); }
    }
    return mesh(v, e);
  }

  function knot(p = 2, q = 3, n = 200, R = .62, r = .27) {
    return loop(Array.from({ length: n }, (_, i) => {
      const u = i / n * TAU, rr = R + r * cos(q * u);
      return [rr * cos(p * u), r * 1.3 * sin(q * u), rr * sin(p * u)];
    }));
  }

  function bipyramid(h = 1.15, r = .62, sides = 6) {
    const v = [[0, h, 0], [0, -h, 0]], e = [];
    for (let i = 0; i < sides; i++) { const a = i / sides * TAU; v.push([r * cos(a), 0, r * sin(a)]); }
    for (let i = 0; i < sides; i++) { const k = 2 + i, nx = 2 + (i + 1) % sides; e.push([0, k], [1, k], [k, nx]); }
    return mesh(v, e);
  }

  function grid(n = 22, size = 2.6) {
    const v = [], e = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      v.push([(i / (n - 1) - .5) * size, 0, (j / (n - 1) - .5) * size]);
      const k = i * n + j;
      if (j < n - 1) e.push([k, k + 1]);
      if (i < n - 1) e.push([k, k + n]);
    }
    return mesh(v, e);
  }

  // the 16 corners of a 4D hypercube, joined where they differ in one coordinate
  const HYPER = (() => {
    const v = [], e = [];
    for (let i = 0; i < 16; i++) v.push([0, 1, 2, 3].map((b) => (i >> b & 1 ? 1 : -1)));
    for (let i = 0; i < 16; i++) for (let b = 0; b < 4; b++) { const j = i ^ (1 << b); if (i < j) e.push([i, j]); }
    return { v, e };
  })();

  // ---------- projection + drawing ----------
  function project(v, S, cx, cy, rx = 0, ry = 0, rz = 0, D = 3.4) {
    const a = cos(rx), b = sin(rx), c = cos(ry), d = sin(ry), g = cos(rz), h = sin(rz);
    return v.map(([x, y, z]) => {
      const x1 = x * c + z * d, z1 = -x * d + z * c;
      const y1 = y * a - z1 * b, z2 = y * b + z1 * a;
      const x2 = x1 * g - y1 * h, y2 = x1 * h + y1 * g;
      const f = D / (D + z2);
      return [cx + x2 * f * S, cy - y2 * f * S, z2, f];
    });
  }
  const hue = (x, w, t) => 185 + 130 * (.5 + .5 * sin((x / w) * 3.4 + t * .8));
  function ghost(ctx, P, E, d = 1.7, glow = true) {
    const passes = [["rgba(255,106,213,.2)", -d, 1], ["rgba(98,244,255,.2)", d, 1]];
    if (glow) passes.unshift(["rgba(98,244,255,.05)", 0, 5]);
    for (const [col, dx, lw] of passes) {
      ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
      for (const [i, j] of E) { ctx.moveTo(P[i][0] + dx, P[i][1]); ctx.lineTo(P[j][0] + dx, P[j][1]); }
      ctx.stroke();
    }
  }
  function edges(ctx, P, E, w, t, o = {}) {
    const a0 = o.alpha ?? 1;
    ctx.lineWidth = o.width ?? 1;
    for (const [i, j] of E) {
      const p = P[i], q = P[j], z = (p[2] + q[2]) / 2;
      const a = a0 * min(1, max(.1, .62 - z * .42));
      const hh = o.hue ?? hue((p[0] + q[0]) / 2, w, t);
      ctx.strokeStyle = `hsla(${hh},100%,${o.light ?? 72}%,${a})`;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    }
  }
  function dot(ctx, x, y, r, col) { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); ctx.fill(); }
  function dots(ctx, P, w, t, r = 1.3, gold = false) {
    for (const p of P) {
      const a = min(1, max(.15, .8 - p[2] * .45));
      dot(ctx, p[0], p[1], r * p[3], gold ? `hsla(42,100%,78%,${a})` : `hsla(${hue(p[0], w, t)},100%,82%,${a})`);
    }
  }
  function polyline(ctx, P, col, lw = 1) {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
    P.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke();
  }

  // ---------- models: (ctx, s) with s = { w, h, t, px, py, spin, boost } ----------
  const M = {};
  const frame = (s, k = .3, lift = .46) => ({ cx: s.w / 2, cy: s.h * lift, S: min(s.w, s.h) * k });

  const rnd = ((seed) => () => (seed = (seed * 16807) % 2147483647) / 2147483647)(11);
  const onSphere = () => { const u = rnd() * 2 - 1, a = rnd() * TAU, r = Math.sqrt(1 - u * u); return [r * cos(a), u, r * sin(a)]; };

  const GLOBE = sphereGrid(1, 7, 10, 56), ORBIT = circle(1.4, 96), ORBIT2 = circle(1.62, 110);
  const ARCS = Array.from({ length: 7 }, () => {
    const p = onSphere(), q = onSphere(), pts = [];
    for (let i = 0; i <= 40; i++) {
      const s = i / 40, v = [0, 1, 2].map((k) => p[k] * (1 - s) + q[k] * s), l = hypot(...v) || 1, lift = 1 + .3 * sin(PI * s);
      pts.push(v.map((c) => (c / l) * lift));
    }
    return pts;
  });
  M.globe = (ctx, s) => {
    const { cx, cy, S } = frame(s, .3), t = s.t;
    const rx = .38 + s.py * .3, ry = t * .3 + s.spin + s.px * .6;
    const P = project(GLOBE.v, S, cx, cy, rx, ry);
    ghost(ctx, P, GLOBE.e); edges(ctx, P, GLOBE.e, s.w, t, { alpha: .75 });
    ARCS.forEach((pts, k) => {
      const A = project(pts, S, cx, cy, rx, ry);
      polyline(ctx, A, "rgba(255,106,213,.5)", 1.2);
      const q = A[floor(((t * .32 + k * .19) % 1) * (A.length - 1))];
      dot(ctx, q[0], q[1], 2.6, "rgba(255,230,170,.95)"); dot(ctx, q[0], q[1], 7, "rgba(255,216,138,.15)");
    });
    const O = project(ORBIT.v, S, cx, cy, rx + 1.05, ry * .5, .3);
    edges(ctx, O, ORBIT.e, s.w, t, { alpha: .65, hue: 44 });
    const O2 = project(ORBIT2.v, S, cx, cy, rx + .7, -ry * .4, -.5);
    edges(ctx, O2, ORBIT2.e, s.w, t, { alpha: .35, hue: 290 });
    const sat = O[floor((t * 14) % O.length)], sat2 = O2[floor((t * 9 + 40) % O2.length)];
    dot(ctx, sat[0], sat[1], 3.4, "#fff3d0"); dot(ctx, sat[0], sat[1], 10, "rgba(255,216,138,.18)");
    dot(ctx, sat2[0], sat2[1], 2.6, "#e6d9ff");
  };

  const ICO = icosphere(1), CORE = icosphere(0);
  M.mind = (ctx, s) => {
    const { cx, cy, S } = frame(s), t = s.t;
    const V = ICO.v.map(([x, y, z]) => {
      const d = 1 + .14 * sin(3 * x + t * 1.8) * sin(3 * y + t * 1.3) * sin(3 * z + t * .9) + .12 * s.boost;
      return [x * d, y * d, z * d];
    });
    const rx = .3 + s.py * .3, ry = t * .4 + s.spin + s.px * .6;
    const P = project(V, S * .92, cx, cy, rx, ry);
    ghost(ctx, P, ICO.e); edges(ctx, P, ICO.e, s.w, t, { alpha: .8 }); dots(ctx, P, s.w, t, 1.5);
    const C = project(CORE.v, S * .4, cx, cy, -t * .9, t * .7);
    edges(ctx, C, CORE.e, s.w, t, { hue: 44, alpha: .9 });
    for (let k = 0; k < 18; k++) {
      const a = t * (.55 + k * .035) + k * 1.7;
      const [q] = project([[1.5 * cos(a), 0, 1.5 * sin(a)]], S, cx, cy, k * .9 + rx, ry * .3);
      dot(ctx, q[0], q[1], 1.8 * q[3], `hsla(${hue(q[0], s.w, t)},100%,80%,.85)`);
    }
  };

  const R1 = circle(1.18, 84), R2 = circle(.98, 76), R3 = circle(.78, 68), KNOT = knot();
  M.gyro = (ctx, s) => {
    const { cx, cy, S } = frame(s), t = s.t, sp = s.spin;
    const ry = s.px * .6, rx = s.py * .4;
    const a = project(R1.v, S, cx, cy, t * .9 + sp + rx, ry, .4);
    const b = project(R2.v, S, cx, cy, 1.57 + rx, t * 1.2 + sp + ry, t * .5);
    const c = project(R3.v, S, cx, cy, t * .6 + 1 + rx, t * 1.6 + ry, sp);
    for (const [P, E, hh] of [[a, R1.e, 44], [b, R2.e, 190], [c, R3.e, 315]]) { ghost(ctx, P, E, 1.4, false); edges(ctx, P, E, s.w, t, { hue: hh, alpha: .85, width: 1.4 }); }
    const K = project(KNOT.v, S * .62, cx, cy, .5 + rx, -t * 1.1 - sp + ry);
    ghost(ctx, K, KNOT.e); edges(ctx, K, KNOT.e, s.w, t, { alpha: .9 });
    dot(ctx, cx, cy, 3, "#fff"); dot(ctx, cx, cy, 14, "rgba(98,244,255,.14)");
  };

  const CR = bipyramid(), CRI = bipyramid(.62, .34, 6), RING = circle(1, 60);
  M.crystal = (ctx, s) => {
    const { cx, cy, S } = frame(s), t = s.t;
    const rx = .22 + s.py * .25, ry = t * .5 + s.spin + s.px * .6;
    const P = project(CR.v, S, cx, cy, rx, ry);
    ghost(ctx, P, CR.e); edges(ctx, P, CR.e, s.w, t, { alpha: .95, width: 1.3 }); dots(ctx, P, s.w, t, 2, true);
    const I = project(CRI.v, S, cx, cy, rx, -ry * 1.4 + .5);
    edges(ctx, I, CRI.e, s.w, t, { hue: 290, alpha: .7 });
    const y0 = sin(t * 1.3) * 1.05, rr = .62 * (1 - abs(y0) / 1.15);
    const Rg = project(RING.v.map(([x, , z]) => [x * rr * 1.25, y0, z * rr * 1.25]), S, cx, cy, rx, ry);
    edges(ctx, Rg, RING.e, s.w, t, { hue: 44, alpha: .8 });
    for (let k = 0; k < 10; k++) {
      const a = k * 2.4 + t * .2, tw = .5 + .5 * sin(t * 3 + k * 1.3);
      const [q] = project([[1.5 * cos(a), sin(k * 1.9) * 1.1, 1.5 * sin(a)]], S, cx, cy, rx, ry * .5);
      const r = 2.2 * tw * q[3];
      ctx.strokeStyle = `rgba(255,240,210,${tw})`; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(q[0] - r * 2, q[1]); ctx.lineTo(q[0] + r * 2, q[1]); ctx.moveTo(q[0], q[1] - r * 2); ctx.lineTo(q[0], q[1] + r * 2); ctx.stroke();
    }
  };

  const GR = grid(22, 2.6);
  M.wave = (ctx, s) => {
    const { cx, cy, S } = frame(s, .24, .6), t = s.t;
    const V = GR.v.map(([x, , z]) => {
      const r = hypot(x, z);
      return [x, .2 * sin(x * 3.1 + t * 1.7) * cos(z * 2.4 + t * 1.1) + s.boost * .25 * sin(r * 9 - t * 9) * max(0, 1 - r / 1.6), z];
    });
    const rx = -.78 + s.py * .15, ry = t * .15 + s.spin + s.px * .5;
    const P = project(V, S, cx, cy, rx, ry);
    ghost(ctx, P, GR.e, 1.3, false); edges(ctx, P, GR.e, s.w, t, { alpha: .75 });
    for (let k = 0; k < 6; k++) {
      const row = (k * 7 + 3) % 22, col = floor(((t * .5 + k * .37) % 1) * 22), p = P[col * 22 + row];
      dot(ctx, p[0], p[1], 2.8, "rgba(255,236,190,.95)"); dot(ctx, p[0], p[1], 9, "rgba(255,216,138,.14)");
    }
  };

  M.tesseract = (ctx, s) => {
    const { cx, cy, S } = frame(s), t = s.t, a = t * .55 + s.spin, b = t * .33;
    const V = HYPER.v.map(([x, y, z, w]) => {
      const x1 = x * cos(a) - w * sin(a), w1 = x * sin(a) + w * cos(a);
      const z1 = z * cos(b) - w1 * sin(b), w2 = z * sin(b) + w1 * cos(b);
      const k = 1.6 / (2.6 - w2) * .66;
      return [x1 * k, y * k, z1 * k];
    });
    const P = project(V, S, cx, cy, .45 + s.py * .3, t * .22 + s.px * .6);
    ghost(ctx, P, HYPER.e); edges(ctx, P, HYPER.e, s.w, t, { alpha: .95, width: 1.4 }); dots(ctx, P, s.w, t, 2.4, true);
  };

  const OCT = bipyramid(1, .95, 4);
  M.octa = (ctx, s) => {
    const { cx, cy, S } = frame(s, .4, .5), t = s.t;
    const P = project(OCT.v, S, cx, cy, .35, t * 1.1);
    edges(ctx, P, OCT.e, s.w, t * 2, { width: 1.2, light: 70 });
  };

  // backdrop: a rigid 3D constellation turning over a perspective floor
  let FIELD = null;
  function field(w, h) {
    const n = min(150, Math.round((w * h) / 11000)), pts = [];
    for (let i = 0; i < n; i++) pts.push([rnd() * 2 - 1, rnd() * 1.6 - .8, rnd() * 2 - 1]);
    const e = [];
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      if (hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]) < .33) e.push([i, j]);
    }
    return { w, h, pts, e, tw: pts.map(() => rnd() * TAU) };
  }
  M.field = (ctx, s) => {
    const { w, h, t } = s;
    if (!FIELD || abs(FIELD.w - w) > 200 || abs(FIELD.h - h) > 200) FIELD = field(w, h);
    // floor
    const hz = h * .74, vx = w / 2 - s.px * 40;
    const sky = ctx.createLinearGradient(0, hz - 90, 0, hz + 4);
    sky.addColorStop(0, "rgba(98,244,255,0)"); sky.addColorStop(1, "rgba(155,123,255,.13)");
    ctx.fillStyle = sky; ctx.fillRect(0, hz - 90, w, 94);
    ctx.lineWidth = 1;
    for (let i = -26; i <= 26; i++) {
      const a = .15 * (1 - abs(i) / 28);
      ctx.strokeStyle = `hsla(${hue(i * 40 + w / 2, w, t * .4)},100%,70%,${a})`;
      ctx.beginPath(); ctx.moveTo(vx, hz); ctx.lineTo(vx + i * w * .085, h); ctx.stroke();
    }
    const ph = (t * .55) % 1;
    for (let k = 0; k < 20; k++) {
      const z = k + 1 - ph, y = hz + (h - hz) / z;
      ctx.strokeStyle = `rgba(150,170,255,${.22 / Math.pow(z, .7)})`;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    // constellation
    const P = project(FIELD.pts, max(w, h) * .55, w / 2, h * .4, -.1 + s.py * .08, t * .025 + s.px * .18, 0, 2.6);
    for (const [i, j] of FIELD.e) {
      const p = P[i], q = P[j], z = (p[2] + q[2]) / 2;
      ctx.strokeStyle = `hsla(${hue(p[0], w, t * .3)},100%,72%,${max(.02, .13 - z * .06)})`;
      ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke();
    }
    P.forEach((p, i) => {
      const tw = .55 + .45 * sin(FIELD.tw[i] + t * 1.1);
      dot(ctx, p[0], p[1], 1.25 * p[3], `hsla(${hue(p[0], w, t * .3)},100%,85%,${tw * min(1, max(.15, .7 - p[2] * .3))})`);
    });
  };

  // ---------- mounting + one shared render loop ----------
  const mounts = [], byEl = new Map();
  const io = new IntersectionObserver((es) => es.forEach((e) => { const m = byEl.get(e.target); if (m) { m.vis = e.isIntersecting; m.dirty = true; } }));
  function size(m) {
    const dpr = Math.min(devicePixelRatio || 1, 2), w = m.el.clientWidth, h = m.el.clientHeight;
    m.w = w; m.h = h; m.dpr = dpr; m.c.width = Math.max(1, w * dpr); m.c.height = Math.max(1, h * dpr); m.dirty = true;
  }
  function mount(el, name, opts = {}) {
    if (byEl.has(el) || !M[name]) return null;
    const c = document.createElement("canvas"); c.className = "holo-canvas"; el.prepend(c);
    const m = { el, c, ctx: c.getContext("2d"), model: M[name], vis: false, dirty: true, global: !!opts.global,
      busyRoot: el.closest(".view"), s: { t: rnd() * 10, px: 0, py: 0, tx: 0, ty: 0, spin: 0, boost: 0 } };
    byEl.set(el, m); mounts.push(m); size(m);
    new ResizeObserver(() => size(m)).observe(el); io.observe(el);
    if (!m.global) {
      el.addEventListener("pointermove", (e) => { const r = el.getBoundingClientRect(); m.s.tx = ((e.clientX - r.left) / r.width - .5) * 2; m.s.ty = ((e.clientY - r.top) / r.height - .5) * 2; });
      el.addEventListener("pointerleave", () => { m.s.tx = m.s.ty = 0; });
      el.addEventListener("click", () => pulse(el));
    }
    return m;
  }
  function pulse(el) { const m = byEl.get(el); if (m) { m.s.boost = 1; m.dirty = true; } }
  addEventListener("pointermove", (e) => {
    for (const m of mounts) if (m.global) { m.s.tx = (e.clientX / innerWidth - .5) * 2; m.s.ty = (e.clientY / innerHeight - .5) * 2; }
  }, { passive: true });

  let last = performance.now();
  function tick(now) {
    const dt = min(.05, (now - last) / 1000); last = now;
    for (let i = mounts.length - 1; i >= 0; i--) {
      const m = mounts[i];
      if (!m.el.isConnected) { mounts.splice(i, 1); byEl.delete(m.el); continue; }
      if (!m.vis || (reduce && !m.dirty)) continue;
      const s = m.s;
      if (!reduce) {
        const busy = m.busyRoot && m.busyRoot.querySelector("button.busy, #auto-stop:enabled");
        s.t += dt * (busy ? 2.6 : 1);
        s.px += (s.tx - s.px) * .07; s.py += (s.ty - s.py) * .07;
        s.spin += s.boost * dt * 6; s.boost *= .965;
      }
      const ctx = m.ctx;
      ctx.setTransform(m.dpr, 0, 0, m.dpr, 0, 0);
      ctx.globalCompositeOperation = "source-over"; ctx.clearRect(0, 0, m.w, m.h);
      ctx.globalCompositeOperation = "lighter"; ctx.lineCap = "round";
      m.model(ctx, { ...s, w: m.w, h: m.h });
      m.dirty = false;
    }
    requestAnimationFrame(tick);
  }
  document.querySelectorAll("[data-model]").forEach((el) => mount(el, el.dataset.model, { global: "global" in el.dataset }));
  requestAnimationFrame(tick);

  return { mount, pulse, reduce };
})();
