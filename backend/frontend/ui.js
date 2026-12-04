"use strict";
// App shell: boot screen, constellation backdrop, stage views, console, navigator.
// Presentation only. app.js owns every request; this file reads the DOM it leaves behind.
(() => {
  const $ = (id) => document.getElementById(id);
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const STAGES = ["setup", "s-situation", "s-auto", "s-refine", "s-stream", "s-report"];
  const title = (id) => $(id).dataset.title;
  const filled = (id) => $(id).innerHTML.trim() !== "";
  // writes inside the observed tree only when the value changes, so refresh() cannot feed itself
  const setText = (el, v) => { if (el.textContent !== v) el.textContent = v; };

  // served by the backend at /app/? then the API lives on this origin
  if (/^https?:$/.test(location.protocol) && location.pathname.startsWith("/app")) $("base").value = location.origin;

  // ---------- constellation ----------
  (function sky() {
    const c = $("sky"), ctx = c.getContext("2d");
    let w = 0, h = 0, pts = [], dust = [], mouse = null, raf = 0;
    const size = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      w = innerWidth; h = innerHeight; c.width = w * dpr; c.height = h * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const n = Math.round(Math.min(120, (w * h) / 13000));
      pts = Array.from({ length: n }, () => {
        const r = Math.random();
        return { x: Math.random() * w, y: Math.random() * h, vx: (Math.random() - .5) * .14, vy: (Math.random() - .5) * .14,
          s: Math.random() * 1.3 + .4, t: Math.random() * 6.3, k: r < .14 ? "sig" : r < .34 ? "gold" : "star" };
      });
      dust = Array.from({ length: Math.round((w * h) / 5000) }, () => [Math.random() * w, Math.random() * h, Math.random() * .5 + .1]);
    };
    const COL = { sig: "61,255,139", gold: "232,199,125", star: "235,232,222" };
    const LINK = 135;
    const frame = (time) => {
      ctx.clearRect(0, 0, w, h);
      for (const [x, y, a] of dust) { ctx.fillStyle = `rgba(255,255,255,${a})`; ctx.fillRect(x, y, 1, 1); }
      const all = mouse ? pts.concat([{ x: mouse.x, y: mouse.y, k: "gold", s: 0, t: 0, m: 1 }]) : pts;
      for (let i = 0; i < all.length; i++) {
        const a = all[i];
        for (let j = i + 1; j < all.length; j++) {
          const b = all[j], dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy), max = a.m || b.m ? 190 : LINK;
          if (d > max) continue;
          const col = a.k === "sig" || b.k === "sig" ? COL.sig : COL.gold;
          ctx.strokeStyle = `rgba(${col},${(1 - d / max) * (a.m || b.m ? .35 : .16)})`;
          ctx.lineWidth = .7; ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
      for (const p of pts) {
        const tw = .55 + .45 * Math.sin(p.t + time / 900);
        ctx.fillStyle = `rgba(${COL[p.k]},${p.k === "star" ? tw * .7 : tw})`;
        ctx.beginPath(); ctx.arc(p.x, p.y, p.k === "star" ? p.s * .8 : p.s + .5, 0, 6.29); ctx.fill();
        if (p.k !== "star") { ctx.fillStyle = `rgba(${COL[p.k]},${tw * .12})`; ctx.beginPath(); ctx.arc(p.x, p.y, p.s + 4, 0, 6.29); ctx.fill(); }
        if (!reduce) {
          p.x += p.vx; p.y += p.vy;
          if (p.x < -20) p.x = w + 20; if (p.x > w + 20) p.x = -20;
          if (p.y < -20) p.y = h + 20; if (p.y > h + 20) p.y = -20;
        }
      }
      if (!reduce && !document.hidden) raf = requestAnimationFrame(frame);
    };
    size(); frame(0);
    addEventListener("resize", () => { size(); if (reduce) frame(0); });
    addEventListener("pointermove", (e) => { mouse = { x: e.clientX, y: e.clientY }; }, { passive: true });
    document.addEventListener("pointerleave", () => { mouse = null; });
    document.addEventListener("visibilitychange", () => { if (!document.hidden && !reduce) { cancelAnimationFrame(raf); raf = requestAnimationFrame(frame); } });
  })();

  // ---------- health ping (real) + boot screen ----------
  async function ping() {
    const ctl = new AbortController(); const t = setTimeout(() => ctl.abort(), 1800);
    try {
      const r = await fetch($("base").value.replace(/\/+$/, "") + "/health", { signal: ctl.signal });
      return r.ok ? { ok: true, env: (await r.json()).environment || "ok" } : { ok: false };
    } catch { return { ok: false }; } finally { clearTimeout(t); }
  }
  const health = ping().then((h) => {
    const m = $("setupmsg");
    if (m.textContent) return h;                 // app.js already wrote here
    m.className = "msg " + (h.ok ? "ok" : "err");
    m.textContent = h.ok ? `> backend online · ${h.env} · enter your key` : "> no signal · start the backend";
    return h;
  });

  (function boot() {
    if (reduce || sessionStorage.getItem("corsair.boot")) return;
    sessionStorage.setItem("corsair.boot", "1");
    const el = $("boot"), log = $("boot-log"), bar = $("boot-bar"), mark = $("boot-mark");
    el.classList.remove("hidden");
    let done = false;
    const finish = () => { if (done) return; done = true; el.classList.add("gone"); setTimeout(() => el.remove(), 600); };
    addEventListener("keydown", finish, { once: true }); el.addEventListener("click", finish);

    // dot-matrix wordmark, revealed by a scan line
    const W = mark.width, H = mark.height, ctx = mark.getContext("2d");
    const off = document.createElement("canvas"); off.width = W; off.height = H;
    const o = off.getContext("2d");
    o.fillStyle = "#fff"; o.textAlign = "center"; o.textBaseline = "middle";
    o.font = '600 150px "Segoe UI Variable Display","SF Pro Display","Helvetica Neue",Arial,sans-serif';
    if ("letterSpacing" in o) o.letterSpacing = "18px";
    o.fillText("CORSAIR", W / 2, H / 2 + 6);
    const px = o.getImageData(0, 0, W, H).data, dots = [];
    for (let y = 3; y < H; y += 7) for (let x = 3; x < W; x += 7) if (px[(y * W + x) * 4 + 3] > 120) dots.push([x, y]);
    const t0 = performance.now();
    const draw = (now) => {
      const p = Math.min(1, (now - t0) / 1300), sx = p * (W + 40);
      ctx.clearRect(0, 0, W, H);
      for (let y = 3; y < H; y += 7) for (let x = 3; x < W; x += 7) { ctx.fillStyle = "rgba(255,255,255,.05)"; ctx.fillRect(x, y, 1.2, 1.2); }
      ctx.shadowColor = "rgba(232,199,125,.9)"; ctx.shadowBlur = 8; ctx.fillStyle = "#e8c77d";
      for (const [x, y] of dots) if (x < sx) { ctx.beginPath(); ctx.arc(x, y, 2.3, 0, 6.29); ctx.fill(); }
      ctx.shadowBlur = 0;
      if (p < 1) { ctx.fillStyle = "rgba(61,255,139,.85)"; ctx.fillRect(sx, 0, 2, H); requestAnimationFrame(draw); }
    };
    requestAnimationFrame(draw);

    const host = $("base").value.replace(/^https?:\/\//, "");
    const pad = (k) => ("> " + k + " ").padEnd(20, ".") + " ";
    const lines = [
      [pad("SYS_BOOT") + "CORSAIR", 0],
      [pad("MOUNT") + STAGES.length + " stages", 300],
      [pad("LINK") + host + "/health", 600],
      [null, 1100],
      [pad("STATUS") + "READY", 1700],
    ];
    const put = (html) => { log.insertAdjacentHTML("beforeend", html + "\n"); };
    const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));
    lines.forEach(([txt, at], i) => setTimeout(async () => {
      if (done) return;
      if (txt) put(esc(txt));
      else {
        const h = await health;
        put(esc(pad("SIGNAL")) + (h.ok ? `<span class="ok">OK · ${esc(h.env)}</span>` : `<span class="no">NO SIGNAL</span>`));
      }
      bar.style.width = ((i + 1) / lines.length) * 100 + "%";
    }, at));
    setTimeout(finish, 2500);
  })();

  // ---------- stage views + rail ----------
  const items = [...document.querySelectorAll(".nav-item")];
  const fresh = new Set();
  let current = "setup";
  const online = () => $("dot").classList.contains("ok");
  const flowShown = () => !$("flow").classList.contains("hidden");
  const locked = (id) => id !== "setup" && (!flowShown() || $(id).classList.contains("locked"));
  const DONE = {
    setup: online,
    "s-situation": () => filled("out-plan"),
    "s-auto": () => /completed/.test($("auto-phases").textContent),
    "s-refine": () => filled("out-refine"),
    "s-stream": () => filled("out-stream"),
    "s-report": () => filled("out-report"),
  };
  const running = (id) => !!$(id).querySelector("button.busy") || (id === "s-auto" && !$("auto-stop").disabled);

  function go(id, opts = {}) {
    if (!STAGES.includes(id) || locked(id)) return false;
    current = id; fresh.delete(id);
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("current", v.id === id));
    const v = $(id);
    setText($("crumb-no"), `[ ${v.dataset.no} / 06 ]`);
    setText($("crumb-title"), v.dataset.title);
    if (!opts.keepScroll) $("host").scrollTop = 0;
    refresh();
    return true;
  }
  document.querySelectorAll("[data-go]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); go(a.dataset.go); }));

  let wasShown = false, wasLocked = {};
  function refresh() {
    const shown = flowShown();
    document.body.classList.toggle("online", online());
    if ($("llm-chip").disabled === online()) $("llm-chip").disabled = !online();

    // connecting reveals the flow: move straight to the situation
    if (shown && !wasShown) { wasShown = true; STAGES.forEach((s) => { wasLocked[s] = locked(s); }); go("s-situation"); maybeOpenConsole(); return; }

    const opened = [];
    let n = 0;
    STAGES.forEach((id, i) => {
      const it = items[i], isLocked = locked(id), isDone = DONE[id](), isRun = running(id);
      if (shown && wasLocked[id] && !isLocked) { fresh.add(id); opened.push(id); }
      wasLocked[id] = isLocked;
      if (isDone) n++;
      it.classList.toggle("current", id === current);
      it.classList.toggle("locked", isLocked);
      it.classList.toggle("running", isRun);
      it.classList.toggle("done", isDone && !isRun);
      it.classList.toggle("fresh", fresh.has(id) && !isDone && !isRun && id !== current);
      it.classList.toggle("ready", !isLocked && !isDone && !isRun && !fresh.has(id));
      it.setAttribute("aria-disabled", String(isLocked));
      it.setAttribute("aria-current", id === current ? "step" : "false");
      const seg = $("mission-bar").children[i];
      seg.classList.toggle("done", isDone);
      seg.classList.toggle("now", isRun);
    });
    setText($("mission-count"), `${n} / 6`);
    if (opened.length) note(opened.map(title).join(" · ").toUpperCase() + " <span class=sig>unlocked</span>", () => go(opened[0]));
  }

  let queued = false;
  const schedule = () => { if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; refresh(); }); } };
  new MutationObserver(schedule).observe(document.querySelector(".app"), { subtree: true, childList: true, attributes: true, attributeFilter: ["class", "disabled"] });
  refresh();

  // ---------- notifications ----------
  function note(html, open) {
    const n = document.createElement("div");
    n.className = "note";
    n.innerHTML = `<span><b>›</b> ${html}</span>`;
    const b = document.createElement("button"); b.className = "small"; b.textContent = "open";
    b.addEventListener("click", () => { open(); dismiss(); });
    n.appendChild(b);
    $("notes").appendChild(n);
    const dismiss = () => { n.classList.add("out-anim"); setTimeout(() => n.remove(), 320); };
    setTimeout(dismiss, 7000);
  }

  // ---------- console ----------
  const CKEY = "corsair.console";
  let seen = "";
  const firstSig = () => { const a = $("act-list").querySelector(".act"); return a ? a.textContent : ""; };
  function setConsole(open, remember = true) {
    document.body.classList.toggle("console-open", open);
    $("console-btn").setAttribute("aria-expanded", String(open));
    if (remember) localStorage.setItem(CKEY, open ? "1" : "0");
    if (open) { seen = firstSig(); badge(); }
  }
  function maybeOpenConsole() {
    const pref = localStorage.getItem(CKEY);
    if (pref === null ? innerWidth >= 1400 : pref === "1") setConsole(true, false);
  }
  function badge() {
    const c = $("console-count"), open = document.body.classList.contains("console-open");
    if (open) { seen = firstSig(); c.classList.add("hidden"); return; }
    const acts = [...$("act-list").querySelectorAll(".act")];
    let k = acts.findIndex((a) => a.textContent === seen);
    if (k < 0) k = seen ? acts.length : 0;     // nothing seen yet: no badge for history
    if (!seen && acts.length) seen = firstSig();
    if (k > 0) {
      const was = c.textContent; setText(c, k > 99 ? "99+" : String(k)); c.classList.remove("hidden");
      if (was !== c.textContent) { c.classList.remove("bump"); void c.offsetWidth; c.classList.add("bump"); }
    } else c.classList.add("hidden");
  }
  new MutationObserver(badge).observe($("act-list"), { childList: true });
  // below 1180px the console overlays the work, so shrinking into that range closes it
  let wide = innerWidth > 1180;
  addEventListener("resize", () => { const w = innerWidth > 1180; if (wide && !w) setConsole(false, false); wide = w; });
  $("console-btn").addEventListener("click", () => setConsole(!document.body.classList.contains("console-open")));
  $("console-close").addEventListener("click", () => setConsole(false));

  // ---------- navigator (LLM) ----------
  const pop = $("s-llm"), chip = $("llm-chip");
  const setPop = (open) => { pop.classList.toggle("hidden", !open); chip.setAttribute("aria-expanded", String(open)); };
  chip.addEventListener("click", (e) => { e.stopPropagation(); setPop(pop.classList.contains("hidden")); });
  document.addEventListener("click", (e) => { if (!pop.classList.contains("hidden") && !pop.contains(e.target)) setPop(false); });
  new MutationObserver(() => {
    const s = $("llm-status");
    $("llm-chip-txt").textContent = s.classList.contains("err") ? "LLM · no key" : (s.textContent.replace(/^Active:\s*/, "") || "LLM");
  }).observe($("llm-status"), { childList: true, characterData: true, subtree: true });

  // ---------- keyboard ----------
  document.addEventListener("keydown", (e) => {
    const t = e.target, typing = /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName);
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && t.id === "situation") { e.preventDefault(); $("investigate").click(); return; }
    if (e.key === "Enter" && (t.id === "key" || t.id === "base")) { e.preventDefault(); $("connect").click(); return; }
    if (e.key === "Escape") { setPop(false); if (innerWidth <= 1180) setConsole(false); return; }
    if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
    if (/^[1-6]$/.test(e.key)) { go(STAGES[+e.key - 1]); return; }
    if (e.key === "`") setConsole(!document.body.classList.contains("console-open"));
  });
  $("situation").setAttribute("title", "Ctrl+Enter to investigate");
  document.querySelectorAll("[data-fill]").forEach((b) => b.addEventListener("click", () => {
    const t = $("situation"); t.value = b.dataset.fill; t.focus(); t.setSelectionRange(t.value.length, t.value.length);
  }));

  // ---------- clock ----------
  const tick = () => setText($("clock"), new Date().toLocaleTimeString([], { hour12: false }));
  tick(); setInterval(tick, 1000);
})();
