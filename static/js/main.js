(function () {
  "use strict";
  const D = window.BEST_DATA;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const el = (tag, attrs = {}, html) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    }
    if (html !== undefined) n.innerHTML = html;
    return n;
  };
  const fmt = (t) => {
    t = Math.max(0, t || 0);
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    return `${m}:${String(s).padStart(2, "0")}`;
  };
  const ICON = {
    play: '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M6 5h4v14H6zM14 5h4v14h-4z"/></svg>',
    restart: '<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4h4"/></svg>',
    expand: '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7"/></svg>',
  };

  const DOWNSAMPLE_NOTE = "Note: videos shown here are downsampled from 832×480 to 640×368 and re-compressed for web playback; visual quality is lower than the original generations.";

  /* ------------------------------------------------------------------ */
  /* Synchronised comparison player                                      */
  /* ------------------------------------------------------------------ */
  class ComparePlayer {
    constructor(root, items, opts) {
      this.root = root;
      this.items = items;
      this.opts = Object.assign({ layout: "hero5", interactive: false, note: DOWNSAMPLE_NOTE }, opts);
      this.idx = 0;
      this.playing = false;
      this.visible = false;
      this.loaded = false;
      this.rate = 1;
      this.build();
      this.select(0, false);
      const io = new IntersectionObserver((ents) => {
        ents.forEach((e) => {
          this.visible = e.isIntersecting;
          if (this.visible) {
            if (!this.loaded) this.loadSources();
            if (!this.userPaused) this.play();
          } else this.pause(false);
        });
      }, { threshold: 0.25 });
      io.observe(this.root);
    }

    build() {
      const o = this.opts;
      this.chips = el("div", { class: "chip-row", role: "tablist" });
      this.items.forEach((it, i) => {
        const c = el("button", { class: "chip", role: "tab", onclick: () => this.select(i, true) });
        c.innerHTML = `<img src="${it.videos[0].poster}" alt="" loading="lazy">${it.title}`;
        this.chips.appendChild(c);
      });
      this.card = el("div", { class: "cmp" });
      if (!o.interactive) {
        this.promptBox = el("div", { class: "prompt-box clamped" });
        this.card.appendChild(this.promptBox);
      }
      this.grid = el("div", { class: `vgrid ${o.layout}` });
      this.card.appendChild(this.grid);

      this.ctrl = el("div", { class: "ctrl" });
      this.btnPlay = el("button", { onclick: () => (this.playing ? this.pause(true) : this.play(true)) }, `${ICON.play} Play`);
      const btnRestart = el("button", { onclick: () => { this.seek(0); this.play(true); } }, `${ICON.restart} Restart`);
      this.scrub = el("div", { class: "scrub", title: "Seek" });
      this.scrub.innerHTML = '<div class="bar"><div class="fill"></div><div class="ticks"></div></div>';
      this.fill = $(".fill", this.scrub);
      this.ticks = $(".ticks", this.scrub);
      const seekFromEvent = (ev) => {
        const r = this.scrub.getBoundingClientRect();
        const x = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
        this.seek(Math.min(1, Math.max(0, x / r.width)) * this.duration());
      };
      let dragging = false;
      this.scrub.addEventListener("pointerdown", (e) => { dragging = true; this.scrub.setPointerCapture(e.pointerId); seekFromEvent(e); });
      this.scrub.addEventListener("pointermove", (e) => dragging && seekFromEvent(e));
      this.scrub.addEventListener("pointerup", () => (dragging = false));
      this.time = el("span", { class: "time" }, "0:00 / 0:00");
      const speed = el("span", { class: "speed" });
      [1, 2].forEach((r) => {
        const b = el("button", { class: r === 1 ? "on" : "", onclick: () => {
          this.rate = r;
          $$("button", speed).forEach((x) => x.classList.toggle("on", x === b));
          this.videos.forEach((v) => (v.playbackRate = r));
        } }, `${r}×`);
        speed.appendChild(b);
      });
      this.ctrl.append(this.btnPlay, btnRestart, this.scrub, this.time, speed);
      this.card.appendChild(this.ctrl);

      if (o.interactive) {
        this.timeline = el("div", { class: "timeline" });
        this.segFull = el("div", { class: "seg-full" });
        this.card.append(this.timeline, this.segFull);
      }
      if (o.note) this.card.appendChild(el("div", { class: "note" }, o.note));
      this.root.append(this.chips, this.card);
    }

    select(i, user) {
      this.idx = i;
      const it = this.items[i];
      $$(".chip", this.chips).forEach((c, j) => c.classList.toggle("on", j === i));
      this.grid.innerHTML = "";
      this.videos = it.videos.map((v) => {
        const cell = el("div", { class: "vcell" + (v.key === "ours" ? " is-ours" : "") });
        const vid = el("video", { muted: "", playsinline: "", preload: "metadata", poster: v.poster });
        vid.muted = true;
        vid.dataset.src = v.src;
        vid.addEventListener("waiting", () => cell.classList.add("waiting"));
        vid.addEventListener("playing", () => cell.classList.remove("waiting"));
        vid.addEventListener("canplay", () => cell.classList.remove("waiting"));
        const lab = el("span", { class: "lab" }, v.label);
        const ex = el("button", { class: "expand", title: "Enlarge", onclick: () => openLightboxVideo(v, vid.currentTime) }, ICON.expand);
        cell.append(vid, el("div", { class: "loading" }), lab, ex);
        this.grid.appendChild(cell);
        return vid;
      });
      this.master = this.videos[0];
      this.master.addEventListener("ended", () => { this.seek(0); if (this.playing) this.play(); });
      this.master.addEventListener("loadedmetadata", () => this.renderTicks());

      if (this.promptBox) {
        this.promptBox.classList.add("clamped");
        this.promptBox.innerHTML = `<span class="pk">Prompt</span><span class="pt"><span class="short">“${it.title}”</span><span class="full">${it.prompt}</span></span>`;
        const more = el("button", { class: "more", onclick: () => {
          const c = this.promptBox.classList.toggle("clamped");
          more.textContent = c ? "Show full" : "Collapse";
        } }, "Show full");
        this.promptBox.appendChild(more);
      }
      if (this.timeline) this.renderTimeline(it);
      this.loaded = false;
      if (this.visible || user) this.loadSources();
      this.renderTicks();
      if (user) this.play(true);
      else this.setPlayingUI(false);
    }

    renderTimeline(it) {
      this.timeline.innerHTML = "";
      this.segs = it.prompts.map((p, k) => {
        const s = el("button", { class: "seg", onclick: () => { this.seek(k * it.segment + 0.05); this.play(true); } });
        s.innerHTML = `<div class="sn"><span>Prompt ${k + 1}</span><span>${k * it.segment}–${(k + 1) * it.segment}s</span></div><div class="sp">${p}</div><div class="prog"></div>`;
        this.timeline.appendChild(s);
        return s;
      });
      this.activeSeg = -1;
      this.updateTimeline(0);
    }

    updateTimeline(t) {
      if (!this.segs) return;
      const it = this.items[this.idx];
      const k = Math.min(this.segs.length - 1, Math.floor(t / it.segment));
      this.segs.forEach((s, j) => {
        s.classList.toggle("on", j === k);
        s.classList.toggle("done", j < k);
        $(".prog", s).style.width = j < k ? "100%" : j === k ? `${((t - j * it.segment) / it.segment) * 100}%` : "0";
      });
      if (k !== this.activeSeg) {
        this.activeSeg = k;
        this.segFull.innerHTML = `<b>Prompt ${k + 1}</b>${it.prompts[k]}`;
      }
    }

    renderTicks() {
      this.ticks.innerHTML = "";
      if (!this.opts.interactive) return;
      const it = this.items[this.idx];
      const dur = this.duration() || it.prompts.length * it.segment;
      for (let k = 1; k < it.prompts.length; k++) {
        const i = el("i");
        i.style.left = `${((k * it.segment) / dur) * 100}%`;
        this.ticks.appendChild(i);
      }
    }

    loadSources() {
      this.videos.forEach((v) => {
        if (!v.src) { v.src = v.dataset.src; v.load(); v.playbackRate = this.rate; }
      });
      this.loaded = true;
    }

    duration() {
      const ds = this.videos.map((v) => v.duration).filter((d) => isFinite(d) && d > 0);
      return ds.length ? Math.min(...ds) : 0;
    }

    seek(t) {
      this.videos.forEach((v) => { try { v.currentTime = t; } catch (e) { /* not ready */ } });
      this.renderTime(t);
    }

    play(user) {
      if (user) this.userPaused = false;
      if (!this.loaded) this.loadSources();
      ComparePlayer.all.forEach((p) => p !== this && user && p.pause(false));
      this.playing = true;
      this.videos.forEach((v) => { v.playbackRate = this.rate; const pr = v.play(); if (pr) pr.catch(() => {}); });
      this.setPlayingUI(true);
      this.loop();
    }

    pause(user) {
      if (user) this.userPaused = true;
      this.playing = false;
      this.videos.forEach((v) => v.pause());
      this.setPlayingUI(false);
    }

    setPlayingUI(p) {
      this.btnPlay.innerHTML = p ? `${ICON.pause} Pause` : `${ICON.play} Play`;
    }

    loop() {
      if (this._raf) cancelAnimationFrame(this._raf);
      const tick = () => {
        const t = this.master.currentTime;
        if (this.playing) {
          const stalled = this.videos.some((v) => v.readyState < 3 && !v.ended);
          this.videos.forEach((v) => {
            if (v === this.master) return;
            if (Math.abs(v.currentTime - t) > 0.25) v.currentTime = t;
            if (stalled && !v.paused) v.pause();
            else if (!stalled && v.paused) v.play().catch(() => {});
          });
          if (stalled && !this.master.paused) this.master.pause();
          else if (!stalled && this.master.paused) this.master.play().catch(() => {});
        }
        this.renderTime(t);
        if (this.playing) this._raf = requestAnimationFrame(tick);
      };
      this._raf = requestAnimationFrame(tick);
    }

    renderTime(t) {
      const d = this.duration();
      this.fill.style.width = d ? `${(t / d) * 100}%` : "0";
      this.time.textContent = `${fmt(t)} / ${fmt(d)}`;
      this.updateTimeline(t);
    }
  }
  ComparePlayer.all = [];

  /* ------------------------------------------------------------------ */
  /* Lightbox                                                            */
  /* ------------------------------------------------------------------ */
  const lb = $("#lightbox");
  function closeLightbox() {
    lb.classList.remove("on");
    const v = $("video", lb);
    if (v) v.pause();
    lb.innerHTML = "";
  }
  lb.addEventListener("click", closeLightbox);
  document.addEventListener("keydown", (e) => e.key === "Escape" && closeLightbox());
  function openLightboxVideo(v, t) {
    lb.innerHTML = "";
    const vid = el("video", { controls: "", autoplay: "", muted: "", playsinline: "", src: v.src });
    vid.muted = true;
    vid.addEventListener("loadedmetadata", () => (vid.currentTime = t || 0));
    vid.addEventListener("click", (e) => e.stopPropagation());
    lb.appendChild(vid);
    lb.classList.add("on");
  }
  $$("figure.fig img").forEach((img) =>
    img.addEventListener("click", () => {
      lb.innerHTML = "";
      lb.appendChild(el("img", { src: img.src, alt: img.alt }));
      lb.classList.add("on");
    })
  );

  /* ------------------------------------------------------------------ */
  /* Mount players                                                       */
  /* ------------------------------------------------------------------ */
  const mount = (id, items, opts) => {
    const r = document.getElementById(id);
    if (r) ComparePlayer.all.push(new ComparePlayer(r, items, opts));
  };
  mount("player-long", D.long, { layout: "hero5" });
  mount("player-interactive", D.interactive, { layout: "g4", interactive: true });
  mount("player-abl-long", D.ablationLong, { layout: "hero5" });
  mount("player-abl-interactive", D.ablationInteractive, { layout: "hero5", interactive: true });

  /* ------------------------------------------------------------------ */
  /* Hero reel                                                           */
  /* ------------------------------------------------------------------ */
  const reelIO = new IntersectionObserver((ents) => ents.forEach((e) => {
    const v = e.target;
    if (e.isIntersecting) { if (!v.src) v.src = v.dataset.src; v.play().catch(() => {}); } else v.pause();
  }), { threshold: 0.1 });
  $$(".reel-card video").forEach((v) => { v.muted = true; reelIO.observe(v); });

  /* ------------------------------------------------------------------ */
  /* Motivation: window vs. state memory animation                       */
  /* ------------------------------------------------------------------ */
  (function windowDemo() {
    const N = 16, WIN = 3;
    const rows = $$(".wd-track");
    if (!rows.length) return;
    const cells = rows.map((r) => {
      const arr = [];
      for (let i = 0; i < N; i++) { const c = el("div", { class: "wd-chunk" }, `<span>${i + 1}</span>`); r.appendChild(c); arr.push(c); }
      return arr;
    });
    const mat = $(".wd-matrix");
    const blocks = [];
    for (let i = 0; i < 36; i++) { const b = el("b"); mat.appendChild(b); blocks.push(b); }
    const lvl = new Array(36).fill(0.12);
    const status = $("#wd-status");
    let n = 1, timer = null;
    const render = () => {
      cells.forEach((arr, r) => arr.forEach((c, i) => {
        const k = i + 1;
        c.className = "wd-chunk";
        c.innerHTML = `<span>${k}</span>`;
        if (k > n) return;
        if (k === 1) c.classList.add("sink");
        else if (k === n) c.classList.add("cur");
        else if (k >= n - WIN) c.classList.add("win");
        else c.classList.add(r === 0 ? "gone" : "mem"), (c.innerHTML = "");
      }));
      const written = Math.max(0, n - 2);
      if (status) status.textContent = `Generating chunk ${n} · ${Math.max(0, n - 1 - WIN - 1)} chunk(s) evicted from the local window · state written ${written}× — still a fixed 128×128 per head`;
    };
    const step = () => {
      n = n >= N ? 1 : n + 1;
      if (n === 1) { lvl.fill(0.12); }
      else if (n > 2) {
        for (let j = 0; j < 7; j++) { const q = Math.floor(Math.random() * 36); lvl[q] = Math.min(1, lvl[q] + 0.35); }
        for (let q = 0; q < 36; q++) lvl[q] = Math.max(0.12, lvl[q] * 0.97);
        mat.classList.remove("pulse"); void mat.offsetWidth; mat.classList.add("pulse");
      }
      blocks.forEach((b, q) => (b.style.opacity = lvl[q]));
      render();
    };
    const btn = $("#wd-toggle");
    const start = () => { if (!timer) { timer = setInterval(step, 900); btn.innerHTML = `${ICON.pause} Pause`; } };
    const stop = () => { clearInterval(timer); timer = null; btn.innerHTML = `${ICON.play} Play`; };
    btn.addEventListener("click", () => (timer ? stop() : start()));
    $("#wd-step").addEventListener("click", () => { stop(); step(); });
    render();
    new IntersectionObserver((e) => (e[0].isIntersecting ? start() : stop()), { threshold: 0.3 }).observe($(".window-demo"));
  })();

  /* ------------------------------------------------------------------ */
  /* Table tabs, nav, reveal                                */
  /* ------------------------------------------------------------------ */
  $$(".table-tabs .chip").forEach((c) => c.addEventListener("click", () => {
    $$(".table-tabs .chip").forEach((x) => x.classList.toggle("on", x === c));
    $$(".tbl-panel").forEach((p) => p.classList.toggle("on", p.id === c.dataset.target));
  }));

  const nav = $(".nav");
  const links = $$(".nav-links a");
  const secs = links.map((a) => $(a.getAttribute("href")));
  const onScroll = () => {
    nav.classList.toggle("scrolled", window.scrollY > 10);
    let cur = 0;
    secs.forEach((s, i) => { if (s && s.getBoundingClientRect().top < 120) cur = i; });
    links.forEach((a, i) => a.classList.toggle("active", i === cur && window.scrollY > 200));
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  const rio = new IntersectionObserver((ents) => ents.forEach((e) => e.isIntersecting && (e.target.classList.add("in"), rio.unobserve(e.target))), { threshold: 0.08 });
  $$(".reveal").forEach((n) => rio.observe(n));

})();
