/* MNIST 학습 흐름 시각화 - 화면 로직 */
(() => {
  "use strict";

  const PHASES = {
    data:     { label: "데이터",   c: "--data", hl: "--hl-data", arrow: "▸" },
    forward:  { label: "Forward",  c: "--fwd",  hl: "--hl-fwd",  arrow: "→" },
    loss:     { label: "Loss",     c: "--loss", hl: "--hl-loss", arrow: "→" },
    backward: { label: "Backward", c: "--bwd",  hl: "--hl-bwd",  arrow: "←" },
    update:   { label: "Update",   c: "--upd",  hl: "--hl-upd",  arrow: "↑" },
  };
  const BEAT_MS = 2600;
  const SRC_FILES = ["network.py", "training.py", "layers.py", "activations.py", "losses.py", "optimizers.py"];

  const $ = (id) => document.getElementById(id);
  const esc = V.esc;
  const idx = (id) => STEPS.findIndex((s) => s.id === id);

  const state = { i: 0, b: 0, playing: false, t0: 0, raf: 0, trace: null, toy: null, src: {}, srcError: null,
                  motion: true, codeFor: -1, resolved: [] };

  /* ------------------------------------------------------------------ "자세히" 카드용 helper */
  const h = {
    shape: V.shape,
    pct: (x) => (x * 100).toFixed(1) + "%",
    kv: (rows) => `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`,
  };

  /* ------------------------------------------------------------------ 전체 흐름 다이어그램 ("자세히" 안) */
  const NODES = {
    batch: { x: 20, y: 115, w: 90, h: 170, name: "x_batch", lines: ["(B, 784)", "y_batch (B,)"] },
    a1:    { x: 165, y: 115, w: 110, h: 170, name: "Affine1", lines: ["W1 (784,128)", "b1 (128,)"] },
    relu:  { x: 345, y: 115, w: 90, h: 170, name: "ReLU", lines: ["파라미터 없음"] },
    a2:    { x: 495, y: 115, w: 110, h: 170, name: "Affine2", lines: ["W2 (128,10)", "b2 (10,)"] },
    sm:    { x: 670, y: 115, w: 190, h: 170, name: "Softmax + CE", lines: ["logits → 확률", "→ loss (스칼라)"] },
    sgd:   { x: 165, y: 366, w: 440, h: 46, name: "SGD.update", lines: [] },
  };
  const EDGES = {
    f1: { cls: "fwd", d: "M110,160 L163,160", lx: 137, ly: 151, label: "(B,784)" },
    f2: { cls: "fwd", d: "M275,160 L343,160", lx: 309, ly: 151, label: "(B,128)" },
    f3: { cls: "fwd", d: "M435,160 L493,160", lx: 464, ly: 151, label: "(B,128)" },
    f4: { cls: "fwd", d: "M605,160 L668,160", lx: 637, ly: 151, label: "logits" },
    b1: { cls: "bwd", d: "M670,240 L607,240", lx: 638, ly: 257, label: "dlogits" },
    b2: { cls: "bwd", d: "M495,240 L437,240", lx: 466, ly: 257, label: "dx" },
    b3: { cls: "bwd", d: "M345,240 L277,240", lx: 311, ly: 257, label: "dx" },
    b4: { cls: "bwd discard", d: "M165,240 L112,240", lx: 138, ly: 257, label: "dx 버림" },
    u1: { cls: "upd", d: "M220,366 L220,324", lx: 228, ly: 350, label: "W1,b1 -=", anchor: "start" },
    u2: { cls: "upd", d: "M550,366 L550,324", lx: 558, ly: 350, label: "W2,b2 -=", anchor: "start" },
    loop: { cls: "upd", d: "M165,389 C70,389 65,360 65,289", lx: 40, ly: 420, label: "다음 배치", anchor: "start" },
  };
  const DIAGRAM = {
    batch: { nodes: ["batch"], edges: [] }, a1f: { nodes: ["a1"], edges: ["f1"] }, reluf: { nodes: ["relu"], edges: ["f2"] },
    a2f: { nodes: ["a2"], edges: ["f3"] }, smf: { nodes: ["sm"], edges: ["f4"] }, smb: { nodes: ["sm"], edges: ["b1"] },
    a2b: { nodes: ["a2"], edges: ["b1", "b2"] }, relub: { nodes: ["relu"], edges: ["b2", "b3"] }, a1b: { nodes: ["a1"], edges: ["b3", "b4"] },
    grads: { nodes: ["a1", "a2"], edges: [] }, sgd: { nodes: ["sgd"], edges: ["u1", "u2"] }, next: { nodes: ["batch"], edges: ["loop"] },
  };
  const BADGES = [
    { id: "c-a1", from: "a1f", to: "a1b", x: 175, y: 256, w: 90, text: "self.x 저장", kind: "c" },
    { id: "c-relu", from: "reluf", to: "relub", x: 352, y: 256, w: 76, text: "self.mask", kind: "c" },
    { id: "c-a2", from: "a2f", to: "a2b", x: 505, y: 256, w: 90, text: "self.x 저장", kind: "c" },
    { id: "c-sm", from: "smf", to: "smb", x: 700, y: 256, w: 130, text: "self.y_prob, y_true", kind: "c" },
    { id: "g-a1", from: "a1b", to: "sgd", x: 172, y: 294, w: 96, text: "dW1 · db1", kind: "g" },
    { id: "g-a2", from: "a2b", to: "sgd", x: 502, y: 294, w: 96, text: "dW2 · db2", kind: "g" },
  ];

  function buildDiagram() {
    const svg = $("diagram");
    const marker = (id, v) => `<marker id="ah-${id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto">
      <path d="M0,0 L8,4 L0,8 z" style="fill:var(${v})"/></marker>`;
    let s = `<defs>${marker("fwd", "--fwd")}${marker("bwd", "--bwd")}${marker("upd", "--upd")}</defs>`;
    s += `<rect class="box" x="140" y="70" width="480" height="262" rx="14"/>
      <text class="box-label" x="154" y="92"><tspan class="strong">TwoLayerNet</tspan> · model.forward()는 logits까지 반환</text>
      <text class="box-label" x="606" y="92" text-anchor="end">BatchNorm off · Dropout off</text>
      <rect class="box" x="650" y="70" width="230" height="262" rx="14"/>
      <text class="box-label" x="664" y="92"><tspan class="strong">criterion</tspan> · 모델 밖 손실 함수</text>`;
    for (const [k, e] of Object.entries(EDGES)) {
      const mk = e.cls.split(" ")[0];
      s += `<g class="edge ${e.cls} off" data-edge="${k}"><path d="${e.d}" marker-end="url(#ah-${mk})"/>
        <text x="${e.lx}" y="${e.ly}" text-anchor="${e.anchor || "middle"}">${esc(e.label)}</text></g>`;
    }
    for (const [k, n] of Object.entries(NODES)) {
      const cx = n.x + n.w / 2;
      s += `<g class="node" data-node="${k}"><rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="10"/>`;
      if (k === "sgd") {
        s += `<text class="nm" x="${n.x + 16}" y="${n.y + 28}">SGD.update</text>
          <text class="sm" x="${n.x + 110}" y="${n.y + 28}">params[key] -= lr · grads[key]   (제자리 갱신)</text>`;
      } else {
        s += `<text class="nm" x="${cx}" y="${n.y + 26}" text-anchor="middle">${esc(n.name)}</text>`;
        n.lines.forEach((l, j) => { s += `<text class="sm" x="${cx}" y="${n.y + 58 + j * 16}" text-anchor="middle">${esc(l)}</text>`; });
      }
      s += `</g>`;
    }
    for (const b of BADGES) {
      s += `<g class="badge badge-${b.kind} hide" data-badge="${b.id}"><rect x="${b.x}" y="${b.y}" width="${b.w}" height="20" rx="5"/>
        <text x="${b.x + b.w / 2}" y="${b.y + 14}" text-anchor="middle">${esc(b.text)}</text></g>`;
    }
    s += `<g id="pulses"></g>`;
    svg.innerHTML = s;
  }

  function updateDiagram(step) {
    const svg = $("diagram");
    const dg = DIAGRAM[step.id];
    svg.querySelectorAll(".node").forEach((g) => g.classList.toggle("active", dg.nodes.includes(g.dataset.node)));
    svg.querySelectorAll(".edge").forEach((g) => {
      const on = dg.edges.includes(g.dataset.edge);
      g.classList.toggle("on", on);
      g.classList.toggle("off", !on);
    });
    BADGES.forEach((b) => {
      const g = svg.querySelector(`[data-badge="${b.id}"]`);
      g.classList.toggle("hide", !(state.i >= idx(b.from) && state.i <= idx(b.to)));
      g.classList.toggle("hot", state.i === idx(b.from));
    });
    const pulses = $("pulses");
    pulses.innerHTML = "";
    if (!state.motion) return;
    dg.edges.forEach((k) => {
      const e = EDGES[k];
      const v = { fwd: "--fwd", bwd: "--bwd", upd: "--upd" }[e.cls.split(" ")[0]];
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("r", "5");
      c.setAttribute("class", "pulse");
      c.style.fill = `var(${v})`;
      const a = document.createElementNS("http://www.w3.org/2000/svg", "animateMotion");
      a.setAttribute("dur", "1.3s");
      a.setAttribute("repeatCount", "indefinite");
      a.setAttribute("path", e.d);
      c.appendChild(a);
      pulses.appendChild(c);
      if (a.beginElement) a.beginElement();
    });
  }

  /* ------------------------------------------------------------------ 코드 패널 */
  function resolveRef(ref) {
    const text = state.src[ref.file];
    if (text == null) return { error: `src/${ref.file}를 불러오지 못했습니다.` };
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    let pos = 0;
    for (const sc of ref.scope) {
      const f = lines.findIndex((l, k) => k >= pos && l.trim().startsWith(sc));
      if (f < 0) return { error: `src/${ref.file}에서 "${sc}"를 찾지 못했습니다.` };
      pos = f;
    }
    const defLine = pos;
    const indent = (l) => l.length - l.trimStart().length;
    const defIndent = indent(lines[defLine]);
    let sigEnd = defLine;
    while (sigEnd < lines.length - 1 && !lines[sigEnd].split("#")[0].trimEnd().endsWith(":")) sigEnd++;
    let end = lines.length - 1;
    for (let k = sigEnd + 1; k < lines.length; k++) {
      if (lines[k].trim() && indent(lines[k]) <= defIndent) { end = k - 1; break; }
    }
    while (end > sigEnd && !lines[end].trim()) end--;
    let doc = null;
    let k = sigEnd + 1;
    while (k <= end && !lines[k].trim()) k++;
    const t = lines[k] ? lines[k].trim() : "";
    if (t.startsWith('"""')) {
      let dEnd = k;
      if (!(t.length > 3 && t.slice(3).includes('"""'))) {
        dEnd = k + 1;
        while (dEnd <= end && !lines[dEnd].includes('"""')) dEnd++;
      }
      doc = [k, dEnd];
    }
    const inBody = (j) => (j === defLine || (j > sigEnd && j <= end)) && !(doc && j >= doc[0] && j <= doc[1]);
    const find = (want) => lines.findIndex((l, j) => inBody(j) && (l.trim() === want || (j === defLine && l.trim().startsWith(want))));
    const hl = new Set();
    const missing = [];
    for (const want of ref.hl) {
      const f = find(want);
      if (f < 0) missing.push(want); else hl.add(f);
    }
    return { lines, defLine, end, doc, hl, missing, find };
  }

  const ROLE = { call: "호출 위치", impl: "실행 중인 구현" };

  function buildCode(step) {
    const phase = PHASES[step.phase];
    const body = $("codeBody");
    state.resolved = [];
    if (state.srcError) { body.innerHTML = `<p class="code-warn">${esc(state.srcError)}</p>`; return; }
    let html = `<div id="nowWarn"></div>`;
    step.code.forEach((ref, r) => {
      const res = resolveRef(ref);
      state.resolved.push(res);
      const fn = ref.scope.join(" › ").replace(/\($/, "").replace(/\(/g, "");
      html += `<section class="ref" data-ref="${r}"><div class="ref-head"><span class="file">src/${esc(ref.file)}</span>
        <span class="fn">${esc(fn)}</span><span class="role ${ref.role}">${ROLE[ref.role]}</span></div>`;
      if (res.error) { html += `<p class="code-warn">${esc(res.error)}</p></section>`; return; }
      if (res.missing.length) {
        html += `<p class="code-warn">현재 파일에서 찾지 못한 줄: ${res.missing.map(esc).join(" / ")} — 코드가 바뀌었으면 steps.js를 맞춰야 합니다.</p>`;
      }
      html += "<pre>";
      for (let k = res.defLine; k <= res.end; k++) {
        if (res.doc && k === res.doc[0]) {
          const n = res.doc[1] - res.doc[0] + 1;
          const ind = res.lines[k].match(/^\s*/)[0];
          html += `<div class="ln fold"><span class="mk"></span><span class="no">${k + 1}</span><span>${esc(ind)}""" docstring ${n}줄 (${k + 1}–${res.doc[1] + 1}행) 접음 """</span></div>`;
          k = res.doc[1];
          continue;
        }
        const line = res.lines[k];
        const isHl = res.hl.has(k);
        const isCm = line.trim().startsWith("#");
        html += `<div class="ln${isHl ? " hl" : ""}" data-ln="${r}:${k}"><span class="mk"></span><span class="no">${k + 1}</span><span${isCm ? ' class="cm"' : ""}>${esc(line) || " "}</span></div>`;
      }
      html += "</pre></section>";
    });
    body.innerHTML = html;
    body.dataset.arrow = phase.arrow;
  }

  /** 지금 동작(beat)에서 실행 중인 줄을 강하게 표시하고 그 줄로 스크롤 */
  function markNow(step, beat) {
    const body = $("codeBody");
    body.querySelectorAll(".ln.now").forEach((el) => { el.classList.remove("now"); el.querySelector(".mk").textContent = ""; });
    if (state.srcError) return [];
    const missing = [];
    const found = [];
    for (const entry of beat.now || []) {
      // "activations.py|return out" 처럼 파일을 지정하면 그 파일에서만 찾습니다.
      const bar = entry.indexOf("|");
      const onlyFile = bar > 0 && entry.slice(0, bar).endsWith(".py") ? entry.slice(0, bar) : null;
      const want = onlyFile ? entry.slice(bar + 1) : entry;
      let hit = false;
      state.resolved.forEach((res, r) => {
        if (!res || res.error) return;
        if (onlyFile && step.code[r].file !== onlyFile) return;
        const k = res.find(want);
        if (k >= 0) {
          const el = body.querySelector(`[data-ln="${r}:${k}"]`);
          if (el) { el.classList.add("now"); el.querySelector(".mk").textContent = body.dataset.arrow; found.push(el); hit = true; }
        }
      });
      if (!hit) missing.push(entry);
    }
    $("nowWarn").innerHTML = missing.length
      ? `<p class="code-warn">이 동작의 코드 줄을 현재 파일에서 찾지 못함: ${missing.map(esc).join(" / ")}</p>` : "";
    // 마지막(가장 안쪽) 줄이 보이도록 스크롤
    const target = found[found.length - 1];
    if (target) {
      const panel = body.parentElement;
      const off = target.getBoundingClientRect().top - panel.getBoundingClientRect().top + panel.scrollTop;
      panel.scrollTo({ top: Math.max(0, off - panel.clientHeight * 0.4), behavior: state.motion ? "smooth" : "auto" });
    }
    return missing;
  }

  /* ------------------------------------------------------------------ 단계 목록 */
  function buildList() {
    const ol = $("stepList");
    let html = "";
    let last = "";
    STEPS.forEach((s, i) => {
      const group = s.phase === "loss" ? "forward" : s.phase;
      const gname = { data: "데이터", forward: "Forward · Loss", backward: "Backward (역순)", update: "Update" }[group];
      if (gname !== last) { html += `<li class="group" role="presentation">${gname}</li>`; last = gname; }
      html += `<li data-i="${i}"><button type="button" data-i="${i}" aria-label="${i + 1}단계 ${esc(s.title)}" style="--c:var(${PHASES[s.phase].c})">
        <span class="num">${i + 1}</span><span><span class="t">${esc(s.title)}</span><span class="s">${esc(s.sub)}</span></span></button></li>`;
    });
    ol.innerHTML = html;
    ol.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-i]");
      if (b) go(Number(b.dataset.i), 0);
    });
  }

  /* ------------------------------------------------------------------ 장면 */
  function drawDigit(cv, px) {
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(28, 28);
    px.forEach((v, k) => { img.data.set([255 - v, 255 - v, 255 - v, 255], k * 4); });
    ctx.putImageData(img, 0, 0);
  }

  function renderScene(step, beat, sameStep) {
    const box = $("scene");
    const prevVals = new Map();
    const prevRects = new Map();
    if (sameStep) {
      box.querySelectorAll("[data-k]").forEach((el) => prevVals.set(el.dataset.k, el.textContent));
      box.querySelectorAll("[data-fly]").forEach((el) => prevRects.set(el.dataset.fly, el.getBoundingClientRect()));
    }
    if (!state.toy) {
      box.innerHTML = `<p class="missing">trace.json에 예시(toy) 값이 없습니다. 프로젝트 루트에서 <code>python visualizer/capture_trace.py</code>를 실행하세요.</p>`;
      return;
    }
    try {
      box.innerHTML = V.SCENES[step.scene](state.toy, state.trace, beat.v);
    } catch (err) {
      box.innerHTML = `<p class="missing">장면을 그리지 못했습니다: ${esc(err.message)}</p>`;
      console.error(err);
      return;
    }
    box.querySelectorAll("canvas.realdigit").forEach((cv) => state.trace && drawDigit(cv, state.trace.batch.sample_pixels));

    // 값이 바뀐 칸 / 새로 나타난 칸 표시
    box.querySelectorAll("[data-k]").forEach((el) => {
      const p = prevVals.get(el.dataset.k);
      if (!sameStep) return;
      if (p === undefined) { if (el.textContent) el.classList.add("appear"); }
      else if (p !== el.textContent) el.classList.add("changed");
    });
    box.querySelectorAll(".mat, .realbox, .calc, .facts, .sendto, .pbars, .pairs").forEach((el) => {
      if (sameStep && !el.querySelector("[data-k]") && el.classList.contains("realbox")) el.classList.add("appear");
    });
    if (!state.motion) return;

    // 날아오는 요소: 이전 위치에서, 또는 복사 원본(data-from) 위치에서
    box.querySelectorAll("[data-fly]").forEach((el) => {
      const now = el.getBoundingClientRect();
      let from = prevRects.get(el.dataset.fly);
      if (!from && el.dataset.from && sameStep) {
        const src = box.querySelector(`[data-src="${el.dataset.from}"]`);
        if (src) from = src.getBoundingClientRect();
      }
      if (!from) return;
      const dx = from.left - now.left, dy = from.top - now.top;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) return;
      const sx = from.width / (now.width || 1), sy = from.height / (now.height || 1);
      el.animate([
        { transform: `translate(${dx}px, ${dy}px) scale(${sx}, ${sy})`, transformOrigin: "top left" },
        { transform: "none", transformOrigin: "top left" },
      ], { duration: 650, easing: "cubic-bezier(.3,.7,.2,1)" });
    });
  }

  /* ------------------------------------------------------------------ 렌더 */
  function render(prev) {
    const step = STEPS[state.i];
    const beat = step.beats[state.b];
    const phase = PHASES[step.phase];
    const stepChanged = !prev || prev.i !== state.i;
    document.body.style.setProperty("--c", `var(${phase.c})`);
    document.body.style.setProperty("--hl", `var(${phase.hl})`);

    if (stepChanged) {
      document.querySelectorAll("#stepList li[data-i]").forEach((li) => {
        const i = Number(li.dataset.i);
        li.classList.toggle("done", i < state.i);
        const b = li.querySelector("button");
        if (i === state.i) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current");
      });
      $("phaseTag").textContent = phase.label;
      $("stepTitle").textContent = step.title;
      $("callPath").innerHTML = step.callPath.map((p, k) => (k === step.callPath.length - 1 ? `<b>${esc(p)}</b>` : esc(p))).join(" › ");
      $("shapes").innerHTML = step.shapes.map(([k, v]) => `<span><em>${esc(k)}</em>${esc(v)}</span>`).join("");
      $("why").textContent = step.why;
      const t = state.trace;
      if (t) {
        $("realSrc").textContent = `capture_trace.py가 이 저장소 코드를 실제 실행 · seed ${t.meta.config.seed}, 첫 미니배치 · ${t.meta.captured_at}`;
        try { $("realBody").innerHTML = step.real(t, h); } catch (err) { $("realBody").innerHTML = `<p class="missing">trace.json 형식 오류: ${esc(err.message)}</p>`; }
      } else {
        $("realSrc").textContent = "";
        $("realBody").innerHTML = `<p class="missing">trace.json이 없습니다. 프로젝트 루트에서 <code>python visualizer/capture_trace.py</code>를 먼저 실행하세요.</p>`;
      }
      updateDiagram(step);
      buildCode(step);
      $("beats").innerHTML = step.beats.map((_, k) => `<button type="button" data-b="${k}" aria-label="동작 ${k + 1}"></button>`).join("");
    }

    $("counter").textContent = `${state.i + 1} / ${STEPS.length} 단계 · 동작 ${state.b + 1} / ${step.beats.length}`;
    const say = beat.say(state.toy ? state.toy.net : null, state.toy ? state.toy.dataset : null);
    $("say").textContent = say;
    $("say").classList.remove("flash"); void $("say").offsetWidth; $("say").classList.add("flash");
    $("beats").querySelectorAll("button").forEach((b, k) => {
      b.classList.toggle("done", k < state.b);
      b.classList.toggle("cur", k === state.b);
    });
    renderScene(step, beat, !stepChanged && prev && Math.abs(prev.b - state.b) <= 1);
    markNow(step, beat);

    $("prev").disabled = state.i === 0 && state.b === 0;
    $("next").disabled = state.i === STEPS.length - 1 && state.b === step.beats.length - 1;
    history.replaceState(null, "", `#${state.i + 1}.${state.b + 1}`);
  }

  /* ------------------------------------------------------------------ 재생 제어 */
  function go(i, b) {
    const prev = { i: state.i, b: state.b, first: state.first };
    state.i = Math.max(0, Math.min(STEPS.length - 1, i));
    const n = STEPS[state.i].beats.length;
    state.b = b < 0 ? n - 1 : Math.max(0, Math.min(n - 1, b));
    state.t0 = performance.now();
    render(state.started ? prev : null);
    state.started = true;
  }
  function stepBeat(d) {
    const n = STEPS[state.i].beats.length;
    if (d > 0) { if (state.b < n - 1) go(state.i, state.b + 1); else if (state.i < STEPS.length - 1) go(state.i + 1, 0); }
    else { if (state.b > 0) go(state.i, state.b - 1); else if (state.i > 0) go(state.i - 1, -1); }
  }
  const isLast = () => state.i === STEPS.length - 1 && state.b === STEPS[state.i].beats.length - 1;
  const beatMs = () => STEPS[state.i].beats[state.b].ms || BEAT_MS;

  function setPlaying(p) {
    state.playing = p;
    $("play").textContent = p ? "⏸ 일시정지" : "▶ 재생";
    cancelAnimationFrame(state.raf);
    if (p) { state.t0 = performance.now(); tick(); } else { $("progressBar").style.width = "0"; }
  }
  function tick() {
    const f = (performance.now() - state.t0) / beatMs();
    $("progressBar").style.width = Math.min(f, 1) * 100 + "%";
    if (f >= 1) {
      if (isLast()) { setPlaying(false); return; }
      stepBeat(1);
    }
    state.raf = requestAnimationFrame(tick);
  }

  function setMotion(on, save) {
    state.motion = on;
    document.body.classList.toggle("motion", on);
    $("motion").textContent = on ? "움직임 켜짐" : "움직임 꺼짐";
    $("motion").setAttribute("aria-pressed", String(on));
    if (save) { try { localStorage.setItem("viz-motion", on ? "1" : "0"); } catch (_) { /* 저장 불가 */ } }
    updateDiagram(STEPS[state.i]);
  }

  function bindControls() {
    $("prev").onclick = () => stepBeat(-1);
    $("next").onclick = () => stepBeat(1);
    $("play").onclick = () => {
      if (!state.playing && isLast()) go(0, 0);
      setPlaying(!state.playing);
    };
    $("replay").onclick = () => { go(state.i, 0); setPlaying(true); };
    $("restart").onclick = () => { go(0, 0); setPlaying(true); };
    $("motion").onclick = () => setMotion(!state.motion, true);
    $("beats").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-b]");
      if (b) go(state.i, Number(b.dataset.b));
    });
    document.addEventListener("keydown", (e) => {
      if (e.target.closest("input, textarea, summary")) return;
      if (e.key === "ArrowRight") { stepBeat(1); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { stepBeat(-1); e.preventDefault(); }
      else if (e.key === " ") { $("play").click(); e.preventDefault(); }
    });
  }

  /* ------------------------------------------------------------------ 데이터 로드 */
  async function sha1Hex(buf) {
    if (!(window.crypto && crypto.subtle)) return null;
    const d = await crypto.subtle.digest("SHA-1", buf);
    return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, "0")).join("");
  }

  async function load() {
    const hashes = {};
    try {
      await Promise.all(SRC_FILES.map(async (f) => {
        const res = await fetch(`../src/${f}`, { cache: "no-store" });
        if (!res.ok) throw new Error(`src/${f}: HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        state.src[f] = new TextDecoder("utf-8").decode(buf);
        hashes[f] = await sha1Hex(buf);
      }));
    } catch (err) {
      state.srcError = `src/ 파일을 불러오지 못했습니다 (${err.message}). 프로젝트 루트에서 python visualizer/serve.py 로 실행했는지 확인하세요.`;
    }
    try {
      const res = await fetch("trace.json", { cache: "no-store" });
      if (res.ok) state.trace = await res.json();
    } catch (_) { /* trace 없음 */ }
    state.toy = state.trace && state.trace.toy ? state.trace.toy : null;

    const t = state.trace;
    const sync = $("sync");
    if (t) {
      const m = t.meta.model;
      $("config").textContent = `MNIST 모델 ${m.input} → ${m.hidden} → ${m.output} · BatchNorm ${m.use_batchnorm ? "on" : "off"} · Dropout ${m.use_dropout ? "on" : "off"} · SGD lr ${t.meta.config.lr} · batch ${t.meta.config.batch_size} · seed ${t.meta.config.seed}`;
      if (state.srcError) { sync.textContent = "코드 패널 사용 불가"; sync.className = "sync warn"; }
      else {
        const diff = Object.keys(t.meta.src_sha1).filter((f) => hashes[f] && hashes[f] !== t.meta.src_sha1[f]);
        const unknown = Object.keys(t.meta.src_sha1).some((f) => !hashes[f]);
        if (diff.length) { sync.textContent = `캡처 이후 코드 변경됨: ${diff.join(", ")} → capture_trace.py 다시 실행`; sync.className = "sync warn"; }
        else if (unknown) { sync.textContent = "코드 일치 여부 확인 불가 (SHA-1 미지원)"; sync.className = "sync"; }
        else { sync.textContent = "✓ 예시·실측값 모두 현재 src/ 코드로 계산됨"; sync.className = "sync ok"; }
      }
    } else {
      $("config").textContent = "기본 모델 784 → 128 → 10 · BatchNorm off · Dropout off (trace.json 없음)";
      sync.textContent = "trace.json 없음"; sync.className = "sync warn";
    }
  }

  async function main() {
    buildDiagram();
    buildList();
    bindControls();
    let motion = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    try { const s = localStorage.getItem("viz-motion"); if (s === "1" || s === "0") motion = s === "1"; } catch (_) { /* 무시 */ }
    setMotion(motion, false);
    await load();
    const m = location.hash.slice(1).split(".");
    const si = parseInt(m[0], 10), bi = parseInt(m[1], 10);
    go(Number.isFinite(si) ? si - 1 : 0, Number.isFinite(bi) ? bi - 1 : 0);
  }

  window.__viz = { state, STEPS, resolveRef, go, stepBeat, setMotion };
  main();
})();
