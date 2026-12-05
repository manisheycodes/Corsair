"use strict";
// App shell: boot screen, stage views, console, navigator, and the holographic effects layer.
// The 3D models and backdrop live in holo.js.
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
      ctx.shadowColor = "rgba(98,244,255,.9)"; ctx.shadowBlur = 8;
      for (const [x, y] of dots) if (x < sx) {
        ctx.fillStyle = `hsl(${185 + 130 * (.5 + .5 * Math.sin(x / W * 3.4 + now / 600))},100%,74%)`;
        ctx.beginPath(); ctx.arc(x, y, 2.3, 0, 6.29); ctx.fill();
      }
      ctx.shadowBlur = 0;
      if (p < 1) { ctx.fillStyle = "rgba(255,106,213,.9)"; ctx.fillRect(sx, 0, 2, H); }
      if (!done) requestAnimationFrame(draw);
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


  // ---------- holographic effects ----------
  const GLYPHS = "▓▒░<>/\[]{}=+*#%01ΔΣΩ¤§";
  function scramble(el, text) {
    if (reduce) { setText(el, text); return; }
    cancelAnimationFrame(el._scr);
    const t0 = performance.now(), dur = 520;
    const step = (now) => {
      const p = Math.min(1, (now - t0) / dur), n = Math.floor(p * text.length);
      let out = text.slice(0, n);
      for (let i = n; i < text.length; i++) out += text[i] === " " ? " " : GLYPHS[(Math.random() * GLYPHS.length) | 0];
      el.textContent = out;
      if (p < 1) el._scr = requestAnimationFrame(step); else el.textContent = text;
    };
    el._scr = requestAnimationFrame(step);
  }

  // cursor spotlight + 3D tilt with foil sheen on glass surfaces
  const root = document.documentElement, TILT = ".gate-card, .panel, .algo";
  let tiltEl = null, ptr = null, ptrQueued = false;
  const untilt = (el) => { el.classList.remove("tilting"); el.style.removeProperty("--rx"); el.style.removeProperty("--ry"); };
  addEventListener("pointermove", (e) => {
    ptr = e;
    if (ptrQueued) return;
    ptrQueued = true;
    requestAnimationFrame(() => {
      ptrQueued = false;
      root.style.setProperty("--px", ptr.clientX + "px"); root.style.setProperty("--py", ptr.clientY + "px");
      if (reduce || ptr.pointerType === "touch") return;
      const el = ptr.target.closest ? ptr.target.closest(TILT) : null;
      if (tiltEl && tiltEl !== el) untilt(tiltEl);
      tiltEl = el;
      if (!el) return;
      const r = el.getBoundingClientRect(), x = (ptr.clientX - r.left) / r.width, y = (ptr.clientY - r.top) / r.height;
      const k = el.classList.contains("algo") ? 10 : el.classList.contains("gate-card") ? 7 : 3;
      el.style.setProperty("--rx", ((.5 - y) * k).toFixed(2) + "deg");
      el.style.setProperty("--ry", ((x - .5) * k).toFixed(2) + "deg");
      el.style.setProperty("--mx", (x * 100).toFixed(1) + "%");
      el.style.setProperty("--my", (y * 100).toFixed(1) + "%");
      if (!el.classList.contains("tilting")) el.classList.add("tilting");
    });
  }, { passive: true });
  document.addEventListener("pointerleave", () => { if (tiltEl) untilt(tiltEl); tiltEl = null; });

  // sparks and a ripple from every button press; the stage's hologram reacts too
  document.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || reduce) return;
    const fx = $("fx"), x = e.clientX || b.getBoundingClientRect().left + b.offsetWidth / 2, y = e.clientY || b.getBoundingClientRect().top + b.offsetHeight / 2;
    const ring = document.createElement("i"); ring.className = "ripple"; ring.style.left = x + "px"; ring.style.top = y + "px"; fx.appendChild(ring);
    setTimeout(() => ring.remove(), 750);
    for (let i = 0; i < 16; i++) {
      const s = document.createElement("i"), a = Math.random() * Math.PI * 2, d = 30 + Math.random() * 70;
      s.className = "spark";
      s.style.cssText = `left:${x}px;top:${y}px;--dx:${Math.cos(a) * d}px;--dy:${Math.sin(a) * d}px;--h:${185 + Math.random() * 135}`;
      fx.appendChild(s); setTimeout(() => s.remove(), 800);
    }
    const holo = b.closest(".view") && b.closest(".view").querySelector(".holo-stage");
    if (holo && window.Holo) Holo.pulse(holo);
  });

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
    scramble($("crumb-title"), v.dataset.title);
    const h = v.querySelector("h2"); if (h) scramble(h, h.dataset.text || (h.dataset.text = h.textContent));
    const holo = v.querySelector(".holo-stage"); if (holo && window.Holo) setTimeout(() => Holo.pulse(holo), 120);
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
