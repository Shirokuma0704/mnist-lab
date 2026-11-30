/*
 * 가운데 "장면" 렌더러.
 *
 * 각 장면은 (toy, trace, v) → HTML 문자열을 돌려주는 순수 함수입니다.
 *   toy   : trace.json 의 toy 항목 — 손으로 고른 작은 숫자를 src 코드에 넣어 계산한 값 (예시, MNIST 아님)
 *   trace : trace.json 전체 — MNIST 실측값은 realBox() 안에만 표시합니다
 *   v     : steps.js 의 beat.v (이 동작에서 무엇을 보여 줄지)
 *
 * 동작이 바뀔 때마다 장면 전체를 다시 그립니다. 값이 바뀐 칸(data-k)은 app.js가 깜빡이게 하고,
 * data-fly / data-from 이 붙은 요소는 이전 위치(또는 복사 원본 위치)에서 날아오게 합니다.
 */
const V = (() => {
  "use strict";

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  /** 숫자 표시: 최대 소수 4자리, 음수는 유니코드 마이너스 */
  const f = (v) => {
    if (typeof v === "boolean") return v ? "True" : "False";
    const a = Math.abs(v);
    let s = String(+v.toFixed(a !== 0 && a < 0.01 ? 4 : a < 1 ? 4 : 3));
    if (s === "-0") s = "0";
    return s.replace("-", "−");
  };
  const fp = (v) => (v < 0 ? `(${f(v)})` : f(v)); // 곱셈식 안의 음수는 괄호
  const shape = (a) => "(" + a.join(", ") + (a.length === 1 ? "," : "") + ")";
  const sum = (a) => a.reduce((s, x) => s + x, 0);
  const has = (list, r, c) => list === "all" || (list || []).some(([a, b]) => a === r && b === c);

  /* ------------------------------------------------------------------ 공통 부품 */

  /**
   * 행렬 하나. o = { id, name, M, sh, cell(r,c,v)->{cls,txt}?, hide(r,c)?, idx?, cls?, tag?, fly? }
   * 1차원 배열은 한 줄로 그리고 shape는 (n,)으로 표시합니다.
   */
  function mat(o) {
    const vec = !Array.isArray(o.M[0]);
    const M = vec ? [o.M] : o.M;
    let h = `<div class="mat ${o.cls || ""}"${o.fly ? ` data-fly="${o.fly}"` : ""}>`;
    h += `<div class="mname">${o.name}</div><table>`;
    if (o.idx) h += `<tr><th></th>${M[0].map((_, c) => `<th>${c}</th>`).join("")}</tr>`;
    M.forEach((row, r) => {
      h += "<tr>";
      if (o.idx) h += `<th>${vec ? "" : r}</th>`;
      row.forEach((val, c) => {
        const hidden = o.hide && o.hide(r, c);
        const x = (o.cell && o.cell(r, c, val)) || {};
        const txt = hidden ? "" : x.txt != null ? x.txt : f(val);
        h += `<td class="${hidden ? "empty " : ""}${x.cls || ""}" data-k="${o.id}-${r}-${c}">${txt}</td>`;
      });
      h += "</tr>";
    });
    h += `</table><div class="mshape">${o.sh || shape(vec ? [M[0].length] : [M.length, M[0].length])}</div>`;
    if (o.tag) h += `<div class="mtag">${o.tag}</div>`;
    return h + "</div>";
  }
  const op = (s, cls) => `<span class="op ${cls || ""}">${s}</span>`;
  const row = (...parts) => `<div class="eq">${parts.join("")}</div>`;

  /** 곱해서 더하는 식. terms=[[a,b],…], bias(선택) → "a×b + … + bias = res" */
  function calc(label, terms, bias, res, show) {
    let h = `<div class="calc"><span class="lhs">${label} =</span> `;
    h += terms.map(([a, b]) => `<span class="t"><span class="ca">${fp(a)}</span>×<span class="cb">${fp(b)}</span></span>`).join(" + ");
    if (bias != null) h += ` + <span class="cc">${fp(bias)}</span>`;
    if (show) h += ` = <span class="cr">${f(res)}</span>`;
    return h + "</div>";
  }
  /** 더하기만 하는 식 */
  function calcSum(label, terms, res) {
    return `<div class="calc"><span class="lhs">${label} =</span> ${terms.map((a) => `<span class="cb">${fp(a)}</span>`).join(" + ")} = <span class="cr">${f(res)}</span></div>`;
  }

  /** 위치 표시줄: 지금 어느 층에서, 어느 방향으로 값이 흐르는지 */
  function pipe(active, dir) {
    const items = [["batch", "x_batch"], ["a1", "Affine1"], ["relu", "ReLU"], ["a2", "Affine2"], ["sm", "Softmax+CE"]];
    const arrow = dir === "b" ? "←" : "→";
    let h = `<div class="pipe dir-${dir}">`;
    items.forEach(([k, n], i) => {
      if (i) h += `<span class="pa">${arrow}</span>`;
      h += `<span class="pc${active.includes(k) ? " on" : ""}">${n}</span>`;
    });
    h += `<span class="pa sep">|</span><span class="pc${active.includes("sgd") ? " on" : ""}">SGD</span></div>`;
    return h;
  }

  /** MNIST 실측값 상자 (초록). 예시 숫자와 섞이지 않도록 장면 맨 아래에만 둡니다. */
  function realBox(t, body) {
    if (!t || !t.batch) return `<div class="realbox"><span class="badge real">MNIST 실측</span> trace.json이 없어 표시할 수 없습니다.</div>`;
    return `<div class="realbox"><div class="rb-head"><span class="badge real">MNIST 실측</span><span>실제 첫 미니배치 · 784 → 128 → 10</span></div>${body}</div>`;
  }
  const kv = (rows) => `<dl class="kv">${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>`;

  /** 막대그래프 (실측 상자용) */
  function bars(vals, o) {
    const W = 320, H = 92, n = vals.length, bw = W / n, top = 14, bottom = 16;
    const span = H - top - bottom;
    const mx = o.max || Math.max(...vals.map(Math.abs)) || 1;
    const base = o.signed ? top + span / 2 : top + span;
    let g = `<line class="axis" x1="0" x2="${W}" y1="${base}" y2="${base}"/>`;
    vals.forEach((v, k) => {
      const len = (Math.abs(v) / mx) * (o.signed ? span / 2 : span);
      const y = v >= 0 ? base - len : base;
      const cls = "b" + (k === o.mark ? " mark" : v < 0 ? " neg" : "");
      g += `<rect class="${cls}" x="${k * bw + 4}" y="${y}" width="${bw - 8}" height="${Math.max(len, 0.5)}" rx="2"/>`;
      g += `<text x="${k * bw + bw / 2}" y="${H - 3}" text-anchor="middle">${k}</text>`;
      if (k === o.mark) g += `<text x="${k * bw + bw / 2}" y="${v >= 0 ? y - 3 : y + len + 10}" text-anchor="middle">${f(v)}</text>`;
    });
    return `<div class="bars"><div class="cap">${esc(o.label)}${o.mark != null ? " · 초록 = 정답 클래스" : ""}</div>
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label)}">${g}</svg></div>`;
  }
  function spark(vals, label) {
    const W = 320, H = 70, max = Math.max(...vals), min = Math.min(...vals);
    const pts = vals.map((v, k) => `${((k / (vals.length - 1)) * W).toFixed(1)},${(6 + (1 - (v - min) / (max - min)) * (H - 12)).toFixed(1)}`);
    return `<div class="bars spark"><div class="cap">${esc(label)} (${vals.length}개, ${vals[0]} → ${vals[vals.length - 1]})</div>
      <svg viewBox="0 0 ${W} ${H}"><path d="M${pts.join(" L")}"/></svg></div>`;
  }
  /** 실측 벡터 한 줄 (0인 칸은 표시) */
  function realVec(name, vals, opt = {}) {
    return `<div class="rvec"><span class="rname">${name}</span>${vals.map((v) =>
      `<span class="rv${opt.zero && v === 0 ? " z" : ""}${opt.neg && v <= 0 ? " ng" : ""}">${f(v)}</span>`).join("")}<span class="rmore">…</span></div>`;
  }

  /** 7×5 손그림 숫자 (SVG) */
  function glyph(px, sh) {
    const [H, W] = sh;
    let r = "";
    px.forEach((p, i) => { if (p) r += `<rect x="${i % W}" y="${Math.floor(i / W)}" width="1" height="1"/>`; });
    return `<svg class="glyph" viewBox="0 0 ${W} ${H}" aria-hidden="true">${r}</svg>`;
  }

  /* ------------------------------------------------------------------ 1단계 / 12단계: 미니배치 */
  function batch(toy, t, v) {
    const d = toy.dataset;
    const B = d.batch_size;
    const which = v.second ? 1 : 0;
    const bt = d.batches[which];
    const st = v.st;
    const shuffled = st >= 1;
    const order = shuffled ? d.perm : d.perm.slice().sort((a, b) => a - b);
    const start = which * B;
    const picked = st >= 3 ? bt.idx.slice(0, Math.min(st - 2, bt.idx.length)) : [];
    const flat = st >= 7;

    let h = pipe(["batch"], "f");
    // 데이터 6쌍
    h += `<div class="pool"><div class="lbl">데이터 x, y (6쌍 · 같은 번호끼리 짝)</div><div class="cards">`;
    d.labels.forEach((lab, i) => {
      const on = picked.includes(i);
      h += `<div class="pair${on ? " picked" : ""}">
        <div class="pcard" data-src="card-${i}"><span class="no">#${i}</span>${glyph(d.pixels[i], d.glyph_shape)}</div>
        <div class="lab" data-src="lab-${i}">${lab}</div></div>`;
    });
    h += `</div></div>`;

    // 번호 섞기
    h += `<div class="idxrow"><div class="lbl">${shuffled ? "indices = rng.permutation(6)" : "len(x) = 6 → 번호 0~5"}</div><div class="chips">`;
    order.forEach((n, k) => {
      const inBatch = st >= 2 && k >= start && k < start + B;
      h += `<span class="chip${inBatch ? " sel" : ""}${st >= 2 && !inBatch ? " dim" : ""}" data-fly="ix-${n}">${n}</span>`;
    });
    h += `</div>`;
    if (st >= 2) h += `<div class="slice">batch_idx = indices[${start}:${start + B}] = [${bt.idx.join(", ")}]${bt.idx.length < B ? ` (남은 ${bt.idx.length}개뿐이라 ${bt.idx.length}장)` : ""}</div>`;
    h += `</div>`;

    // x_batch, y_batch
    if (!flat) {
      h += `<div class="slots">`;
      h += `<div class="slotcol"><div class="lbl">x_batch = x[batch_idx]</div><div class="srow">`;
      bt.idx.forEach((n, k) => {
        const got = k < picked.length;
        h += `<div class="slot"><span class="sk">[${k}]</span>${got
          ? `<div class="pcard copy" data-fly="xs-${which}-${k}" data-from="card-${n}"><span class="no">#${n}</span>${glyph(d.pixels[n], d.glyph_shape)}</div>`
          : `<div class="pcard ghost"></div>`}</div>`;
      });
      h += `</div></div><div class="slotcol"><div class="lbl">y_batch = y[batch_idx]</div><div class="srow">`;
      bt.idx.forEach((n, k) => {
        const got = k < picked.length;
        h += `<div class="slot"><span class="sk">[${k}]</span>${got
          ? `<div class="lab copy" data-fly="ys-${which}-${k}" data-from="lab-${n}">${d.labels[n]}</div>`
          : `<div class="lab ghost"></div>`}</div>`;
      });
      h += `</div></div></div>`;
    } else {
      // 이미 한 줄로 펴진 데이터: x_batch 각 행 = 35칸
      h += `<div class="flat"><div class="lbl">x_batch ${shape(bt.x_shape)} — 한 행 = 사진 한 장의 픽셀 ${d.glyph_shape[0] * d.glyph_shape[1]}개</div>`;
      bt.idx.forEach((n, k) => {
        h += `<div class="frow"><span class="sk">[${k}] #${n}</span><span class="strip">${d.pixels[n].map((p) => `<i class="${p ? "on" : ""}"></i>`).join("")}</span>
          <span class="flab">y_batch[${k}] = <b>${d.labels[n]}</b></span></div>`;
      });
      h += `<div class="mshape">x_batch ${shape(bt.x_shape)} · y_batch ${shape(bt.y_shape)}</div></div>`;
    }

    if (v.real && t && t.batch) {
      const b = t.batch;
      h += realBox(t, `<div class="rb-row"><canvas class="realdigit" width="28" height="28"></canvas>
        ${kv([["x_batch", `${shape(b.x_shape)} — 6만 장 중 ${b.x_shape[0]}장, 한 행 = 28×28 = 784픽셀`],
              ["y_batch", `${shape(b.y_shape)} — 앞 16개 [${b.labels_first16.join(", ")}]`],
              ["epoch당", `${b.num_batches_per_epoch}개 배치 (마지막은 ${b.last_batch_size}장)`]])}</div>`);
    }
    return h;
  }

  /* ------------------------------------------------------------------ Affine.forward */
  function affine(toy, t, v) {
    const n = toy.net;
    const L = v.which === 1
      ? { X: n.x, W: n.W1, b: n.b1, O: n.a1_out, xn: "x", wn: "W1", bn: "b1", on: "out", pipe: "a1" }
      : { X: n.h, W: n.W2, b: n.b2, O: n.logits, xn: "x (= ReLU 출력)", wn: "W2", bn: "b2", on: "out = logits", pipe: "a2" };
    const sel = v.sel;
    const filled = v.filled || [];
    const cellX = (r) => (sel && r === sel[0] ? { cls: "sa" } : null);
    const cellW = (r, c) => (sel && c === sel[1] ? { cls: "sb" } : null);
    const cellB = (r, c) => (sel && c === sel[1] ? { cls: "sc" } : null);
    const cellO = (r, c) => (sel && r === sel[0] && c === sel[1] && has(filled, r, c) ? { cls: "sr" } : null);

    let h = pipe([L.pipe], "f");
    h += row(
      mat({ id: "X", name: L.xn, M: L.X, idx: true, cell: cellX, tag: v.cache ? `<span class="cache">self.x에 저장 → backward에서 사용</span>` : "" }),
      op("@"),
      mat({ id: "W", name: L.wn, M: L.W, idx: true, cell: cellW }),
      op("+"),
      mat({ id: "b", name: L.bn, M: L.b, idx: true, cell: cellB }),
      op("="),
      mat({ id: "O", name: L.on, M: L.O, idx: true, cell: cellO, hide: (r, c) => !has(filled, r, c), cls: "out" }),
    );
    if (sel && v.calc) {
      const [r, c] = sel;
      h += calc(`${L.on.split(" ")[0]}[${r}][${c}]`, L.X[r].map((xv, k) => [xv, L.W[k][c]]), L.b[c], L.O[r][c], v.calc >= 2);
      h += `<div class="calc-key"><span class="ca">■</span> ${L.xn.split(" ")[0]}의 ${r}번 행 · <span class="cb">■</span> ${L.wn}의 ${c}번 열 · <span class="cc">■</span> ${L.bn}[${c}]</div>`;
    }
    if (v.notprob) {
      h += `<div class="facts">${L.O.map((rw, r) => `<span>logits ${r}번 행 합 = <b>${f(sum(rw))}</b></span>`).join("")}<span>음수 칸도 있음 → 확률이 아니라 점수</span></div>`;
    }
    if (v.real && t && t.affine1) {
      h += v.which === 1
        ? realBox(t, kv([["계산", `${shape(t.affine1.x_shape)} @ ${shape(t.affine1.W_shape)} + ${shape(t.affine1.b_shape)} → <b>${shape(t.affine1.out.shape)}</b>`],
                         ["출력 범위", `${f(t.affine1.out.min)} ~ ${f(t.affine1.out.max)}`]]) +
            realVec("0번 샘플 out[:8]", t.affine1.sample_out_first8) +
            `<p class="rnote">출력 한 칸 = 픽셀 784개 × W1의 한 열 784개를 곱해 더한 값 (b1은 0으로 초기화)</p>`)
        : realBox(t, kv([["계산", `${shape(t.affine2.x_shape)} @ ${shape(t.affine2.W_shape)} + ${shape(t.affine2.b_shape)} → <b>${shape(t.affine2.logits.shape)}</b>`],
                         ["0번 샘플 logits 합", `${f(t.affine2.sample_logits_sum)} (1이 아님)`]]) +
            bars(t.affine2.sample_logits, { label: `0번 샘플 logits (정답 ${t.batch.sample_label})`, mark: t.batch.sample_label, signed: true }));
    }
    return h;
  }

  /* ------------------------------------------------------------------ ReLU.forward */
  function relu(toy, t, v) {
    const n = toy.net;
    const X = n.a1_out, mask = n.mask, out = n.h;
    const st = v.st;
    let h = pipe(["relu"], "f");
    const parts = [mat({ id: "rx", name: "x (Affine1 출력)", M: X, idx: true, cell: (r, c) => (st >= 1 && mask[r][c] ? { cls: "neg-mark" } : null) })];
    if (st >= 1) {
      parts.push(op("x <= 0", "small"));
      parts.push(mat({ id: "rm", name: "self.mask", M: mask, idx: true, cell: (r, c, val) => ({ cls: val ? "t" : "fz", txt: val ? "True" : "False" }),
        tag: `<span class="cache">저장 → backward에서 사용</span>` }));
    }
    if (st >= 2) {
      parts.push(op(st >= 3 ? "mask 칸 = 0" : "x.copy()", "small"));
      parts.push(mat({ id: "ro", name: "out", M: st >= 3 ? out : X, idx: true, cls: "out",
        cell: (r, c, val) => (st >= 3 && mask[r][c] ? { cls: "zeroed", txt: `<s>${f(X[r][c])}</s> 0` } : st >= 3 ? { cls: "pass" } : null) }));
    }
    h += row(...parts);
    if (st >= 3) h += `<div class="facts"><span><b class="zr">${mask.flat().filter(Boolean).length}칸</b>: 음수 → 0</span><span><b class="ps">${mask.flat().filter((m) => !m).length}칸</b>: 양수는 그대로 통과</span><span>입력 x는 바뀌지 않음 (복사본 수정)</span></div>`;
    if (v.real && t && t.relu) {
      h += realBox(t, realVec("0번 샘플 입력[:8]", t.relu.sample_in_first8, { neg: true }) +
        realVec("0번 샘플 출력[:8]", t.relu.sample_out_first8, { zero: true }) +
        kv([["shape", `${shape(t.relu.in_shape)} → ${shape(t.relu.out_shape)}`], ["0이 된 칸", `전체의 ${(t.relu.zero_fraction * 100).toFixed(1)}%`]]));
    }
    return h;
  }

  /* ------------------------------------------------------------------ Softmax + CE forward */
  function softmax(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    const y = n.y;
    const trueCell = (r, c) => (c === y[r] ? "truec" : "");
    const M = (id, name, A, extra) => mat({ id, name, M: A, idx: true, cell: (r, c) => ({ cls: trueCell(r, c) + " " + (extra ? extra(r, c) : "") }) });
    let h = pipe(["sm"], "f");
    const stages = [
      ["logits", n.logits, ""],
      ["shifted", n.shifted, "− 행 최댓값"],
      ["exp", n.exp, "exp( )"],
      ["self.y_prob", n.y_prob, "÷ 행 합"],
    ];
    if (st <= 3) {
      if (st === 0) {
        h += row(M("sl", "logits", n.logits), op("정답"), mat({ id: "sy", name: "y_true", M: y, idx: true, cell: () => ({ cls: "truec" }) }));
      } else {
        const [pn, pA] = stages[st - 1];
        const [cn, cA, opn] = stages[st];
        h += row(M("sp", pn, pA, () => "dimc"), op(opn, "small"), M("sc", cn, cA));
      }
      if (st === 1) h += `<div class="facts">${n.logits.map((rw, r) => `<span>${r}번 행 최댓값 ${f(Math.max(...rw))}을 빼서 가장 큰 칸이 0</span>`).join("")}</div>`;
      if (st === 2) h += `<div class="facts"><span>exp는 모든 값을 양수로 만듦 (가장 큰 칸 = e⁰ = 1)</span></div>`;
      if (st === 3) {
        h += `<div class="pbars">${n.y_prob.map((rw, r) => `<div class="pbrow"><span class="pbn">샘플 ${r}</span>${rw.map((p, c) =>
          `<span class="pb${c === y[r] ? " truec" : ""}"><i style="height:${(p * 100).toFixed(0)}%"></i><em>${f(p)}</em></span>`).join("")}<span class="pbs">합 = ${f(Math.round(sum(rw) * 1000) / 1000)}</span></div>`).join("")}</div>`;
      }
    } else {
      h += row(M("sc", "self.y_prob", n.y_prob, (r, c) => (c === y[r] ? "sr" : "dimc")), op("정답 칸", "small"),
        mat({ id: "sk", name: "correct", M: n.correct, idx: true, cls: "out" }));
      h += `<div class="calc"><span class="lhs">각 정답 확률</span> ${n.correct.map((p, r) => `p[${r}][${y[r]}] = <span class="cr">${f(p)}</span>`).join(" · ")}</div>`;
      if (st >= 5) {
        const terms = n.correct.map((p) => -Math.log(p));
        h += `<div class="calc"><span class="lhs">loss =</span> 평균( ${n.correct.map((p, r) => `−ln ${f(p)} = <span class="cb">${f(terms[r])}</span>`).join(", ")} ) = <span class="cr big">${f(n.loss)}</span></div>`;
        h += `<div class="facts"><span>정답 확률이 1에 가까울수록 −ln → 0 (작은 loss)</span></div>`;
      }
    }
    if (v.real && t && t.softmax_forward) {
      const s = t.softmax_forward;
      h += realBox(t, kv([["loss", `<b>${s.loss}</b> (ln 10 = ${s.ln10}: 학습 전이라 10개 중 아무거나 고르는 수준)`],
        ["0번 샘플", `정답 ${s.sample_label}, 정답 확률 ${f(s.sample_p_correct)}, 확률 합 ${s.sample_probs_sum}`]]) +
        bars(s.sample_probs, { label: "0번 샘플 y_prob (10개 클래스)", mark: s.sample_label, max: Math.max(...s.sample_probs) }));
    }
    return h;
  }

  /* ------------------------------------------------------------------ Softmax backward */
  function softmaxBack(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    const y = n.y;
    const B = y.length;
    const minus = n.y_prob.map((rw, r) => rw.map((p, c) => (c === y[r] ? p - 1 : p)));
    let h = pipe(["sm"], "b");
    const tc = (extra) => (r, c) => ({ cls: (c === y[r] ? "truec " : "") + (extra ? extra(r, c) : "") });
    if (st === 0) {
      h += row(mat({ id: "bp", name: "self.y_prob (forward 때 저장)", M: n.y_prob, idx: true, cell: tc() }), op("copy()", "small"),
        mat({ id: "bd", name: "dx", M: n.y_prob, idx: true, cell: tc() }));
    } else if (st === 1) {
      h += row(mat({ id: "bp", name: "dx", M: n.y_prob, idx: true, cell: tc(() => "dimc") }), op("정답 칸 −1", "small"),
        mat({ id: "bd", name: "dx", M: minus, idx: true, cell: tc((r, c) => (c === y[r] ? "sr" : "")) }));
      h += `<div class="calc">${y.map((c, r) => `dx[${r}][${c}] = ${f(n.y_prob[r][c])} − 1 = <span class="cr">${f(minus[r][c])}</span>`).join(" · ")}</div>`;
      h += `<div class="facts"><span>= 확률 − 정답 one-hot</span></div>`;
    } else {
      h += row(mat({ id: "bp", name: "dx", M: minus, idx: true, cell: tc(() => "dimc") }), op(`÷ B = ${B}`, "small"),
        mat({ id: "bd", name: "dlogits", M: n.dlogits, idx: true, cls: "out grad", cell: tc() }));
      h += `<div class="facts"><span>정답 칸은 음수 → 그 점수를 올리라는 신호</span><span>나머지는 양수 → 내리라는 신호</span><span>각 행 합 ≈ 0</span></div>`;
      if (st >= 3) h += `<div class="sendto">dlogits ${shape([B, 3])} → <b>model.backward(dout)</b>로 전달 → Affine2.backward부터 거꾸로</div>`;
    }
    if (v.real && t && t.softmax_backward) {
      const s = t.softmax_backward;
      h += realBox(t, kv([["dlogits", `${shape(s.shape)}, B = ${s.batch_size_divisor}로 나눔`], ["0번 샘플 행 합", `${s.sample_row_sum} (≈ 0)`]]) +
        bars(s.sample_row, { label: "0번 샘플 dlogits (정답 위치만 음수)", mark: t.batch.sample_label, signed: true }));
    }
    return h;
  }

  /* ------------------------------------------------------------------ Affine.backward */
  function affineBack(toy, t, v) {
    const n = toy.net;
    const L = v.which === 2
      ? { X: n.h, D: n.dlogits, W: n.W2, dW: n.dW2, db: n.db2, dx: n.dh, xn: "self.x (= h)", dn: "dout (= dlogits)", wn: "W2", k: "2", pipe: "a2", next: "ReLU.backward" }
      : { X: n.x, D: n.dh_relu, W: n.W1, dW: n.dW1, db: n.db1, dx: n.dx, xn: "self.x (= 입력 x)", dn: "dout (ReLU에서 옴)", wn: "W1", k: "1", pipe: "a1", next: null };
    const st = v.st;
    const sel = v.sel || [];
    let h = pipe([L.pipe], "b");
    const B = L.X.length;

    if (st === "in") {
      h += row(mat({ id: "gx", name: L.xn, M: L.X, idx: true, tag: `<span class="cache">forward 때 저장한 값</span>` }),
        mat({ id: "gd", name: L.dn, M: L.D, idx: true, cls: "grad" }),
        mat({ id: "gw", name: `self.W (= ${L.wn})`, M: L.W, idx: true }));
    } else if (st === "dw" || st === "dwall") {
      const [i, j] = sel;
      h += row(
        mat({ id: "gx", name: `${L.xn}.T`, M: L.X[0].map((_, c) => L.X.map((rw) => rw[c])), idx: true, cell: (r) => (st === "dw" && r === i ? { cls: "sa" } : null) }),
        op("@"),
        mat({ id: "gd", name: "dout", M: L.D, idx: true, cls: "grad", cell: (r, c) => (st === "dw" && c === j ? { cls: "sb" } : null) }),
        op("="),
        mat({ id: "gW", name: `self.dW (= dW${L.k})`, M: L.dW, idx: true, cls: "out grad",
          hide: (r, c) => st === "dw" && !(r === i && c === j), cell: (r, c) => (st === "dw" && r === i && c === j ? { cls: "sr" } : null),
          tag: st === "dwall" ? `<span class="dest">→ grads["W${L.k}"] → W${L.k} 수정에 사용</span>` : "" }),
      );
      if (st === "dw") {
        h += calc(`dW${L.k}[${i}][${j}]`, L.X.map((rw, b) => [rw[i], L.D[b][j]]), null, L.dW[i][j], true);
        h += `<div class="calc-key"><span class="ca">■</span> 샘플마다 입력 x[·][${i}] · <span class="cb">■</span> 같은 샘플의 dout[·][${j}] → 샘플 ${B}개를 더함</div>`;
      } else {
        h += `<div class="facts"><span>dW${L.k} 모양 ${shape([L.dW.length, L.dW[0].length])} = W${L.k} 모양 → 칸마다 짝지어 고침</span><span>입력이 0인 칸은 gradient도 0</span></div>`;
      }
    } else if (st === "db") {
      const j = sel[1] != null ? sel[1] : 0;
      h += row(
        mat({ id: "gd", name: "dout", M: L.D, idx: true, cls: "grad", cell: (r, c) => (c === j ? { cls: "sb" } : null) }),
        op("sum(axis=0)", "small"),
        mat({ id: "gb", name: `self.db (= db${L.k})`, M: L.db, idx: true, cls: "out grad", cell: (r, c) => (c === j ? { cls: "sr" } : null),
          tag: `<span class="dest">→ grads["b${L.k}"] → b${L.k} 수정에 사용</span>` }),
      );
      h += calcSum(`db${L.k}[${j}]`, L.D.map((rw) => rw[j]), L.db[j]);
      h += `<div class="facts"><span>b는 모든 샘플에 똑같이 더해졌으므로 샘플들의 dout을 세로로 더함</span></div>`;
    } else if (st === "dx" || st === "dxall") {
      const [r0, k0] = sel;
      h += row(
        mat({ id: "gd", name: "dout", M: L.D, idx: true, cls: "grad", cell: (r) => (st === "dx" && r === r0 ? { cls: "sa" } : null) }),
        op("@"),
        mat({ id: "gwt", name: `self.W.T (= ${L.wn}.T)`, M: L.W[0].map((_, c) => L.W.map((rw) => rw[c])), idx: true, cell: (r, c) => (st === "dx" && c === k0 ? { cls: "sb" } : null) }),
        op("="),
        mat({ id: "gx2", name: "dx", M: L.dx, idx: true, cls: "out grad" + (L.next ? "" : " discard"),
          hide: (r, c) => st === "dx" && !(r === r0 && c === k0), cell: (r, c) => (st === "dx" && r === r0 && c === k0 ? { cls: "sr" } : null),
          tag: st === "dxall" ? (L.next ? `<span class="dest">→ return → ${L.next}의 dout</span>` : `<span class="dest gone">→ return, 하지만 train()은 사용하지 않음 (이미지는 학습 대상 아님)</span>`) : "" }),
      );
      if (st === "dx") {
        h += calc(`dx[${r0}][${k0}]`, L.D[r0].map((dv, j) => [dv, L.W[k0][j]]), null, L.dx[r0][k0], true);
        h += `<div class="calc-key"><span class="ca">■</span> dout의 ${r0}번 행 · <span class="cb">■</span> ${L.wn}의 ${k0}번 행 (= W.T의 ${k0}번 열)</div>`;
      }
    }
    if (v.real && t && t.affine2_backward) {
      const s = v.which === 2 ? t.affine2_backward : t.affine1_backward;
      h += realBox(t, kv([
        [`dW${L.k}`, `${shape(s.dW.shape)} — W${L.k}와 같은 모양, norm ${s.dW.norm}`],
        [`db${L.k}`, `${shape(s.db.shape)}, norm ${s.db.norm}`],
        ["dx", `${shape(s.dx.shape)}${v.which === 2 ? " → ReLU.backward" : " — train()에서 사용하지 않음"}`],
      ]));
    }
    return h;
  }

  /* ------------------------------------------------------------------ ReLU.backward */
  function reluBack(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    const D = n.dh, mask = n.mask, out = n.dh_relu;
    let h = pipe(["relu"], "b");
    const parts = [mat({ id: "rd", name: "dout (Affine2에서 옴)", M: D, idx: true, cls: "grad", cell: (r, c) => (st >= 2 && mask[r][c] ? { cls: "neg-mark" } : null) }),
      mat({ id: "rm", name: "self.mask (forward 때 저장)", M: mask, idx: true, cell: (r, c, val) => ({ cls: val ? "t" : "fz", txt: val ? "True" : "False" }) })];
    if (st >= 1) {
      parts.push(op(st >= 2 ? "mask 칸 = 0" : "dout.copy()", "small"));
      parts.push(mat({ id: "ro", name: "dx", M: st >= 2 ? out : D, idx: true, cls: "out grad",
        cell: (r, c) => (st >= 2 && mask[r][c] ? { cls: "zeroed", txt: `<s>${f(D[r][c])}</s> 0` } : null),
        tag: st >= 3 ? `<span class="dest">→ return → Affine1.backward의 dout</span>` : "" }));
    }
    h += row(...parts);
    if (st >= 2) h += `<div class="facts"><span>forward에서 0으로 막힌 칸은 출력에 영향이 없었으므로 gradient도 0</span><span>ReLU는 파라미터가 없어 dW 없음</span></div>`;
    if (v.real && t && t.relu_backward) {
      const s = t.relu_backward;
      h += realBox(t, kv([["shape", `${shape(s.dout_shape)} → ${shape(s.dx.shape)}`],
        ["막힌 칸", `${(s.blocked_fraction * 100).toFixed(1)}% (forward에서 0이 된 비율과 같음)`],
        ["mask 칸 dx 모두 0", s.masked_positions_all_zero ? "예" : "아니오"]]));
    }
    return h;
  }

  /* ------------------------------------------------------------------ grads 모으기 */
  function grads(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    let h = pipe(["a1", "a2"], "b");
    const small = (id, name, M, extra) => mat({ id, name, M, cls: "grad mini " + (extra || "") });
    h += `<div class="gwrap"><div class="glayers">
      <div class="gl"><div class="lbl">model.affine1</div>${small("g1w", "dW", n.dW1, st === 1 ? "sendhot" : "")}${small("g1b", "db", n.db1, st === 1 ? "sendhot" : "")}</div>
      <div class="gl"><div class="lbl">model.affine2</div>${small("g2w", "dW", n.dW2, st === 2 ? "sendhot" : "")}${small("g2b", "db", n.db2, st === 2 ? "sendhot" : "")}</div>
    </div><div class="garrow">→</div><div class="gdict"><div class="lbl">self.grads (dict)</div>`;
    [["W1", 1, "affine1.dW"], ["b1", 1, "affine1.db"], ["W2", 2, "affine2.dW"], ["b2", 2, "affine2.db"]].forEach(([k, s, src]) => {
      const on = st >= s;
      h += `<div class="gslot${on ? " full" : ""}${st === s ? " hot" : ""}"><span class="gk">"${k}"</span>${on ? `<span class="gv" data-fly="gs-${k}">${src}</span>` : `<span class="gv empty">비어 있음</span>`}</div>`;
    });
    h += `</div></div>`;
    if (st >= 3) {
      h += `<div class="pairs">${["W1", "b1", "W2", "b2"].map((k) => `<span>params["${k}"] ↔ grads["${k}"]</span>`).join("")}</div>`;
      h += `<div class="facts"><span>같은 key, 같은 모양 → optimizer가 key마다 짝지어 갱신</span><span>복사가 아니라 레이어의 배열을 그대로 가리킴</span></div>`;
    }
    if (v.real && t && t.grads) {
      h += realBox(t, kv(t.grads.keys.map((k) => [`grads["${k}"]`, `${shape(t.grads.shapes[k])} · 레이어 배열 그대로: ${t.grads.is_layer_array[k] ? "예" : "아니오"}`])));
    }
    return h;
  }

  /* ------------------------------------------------------------------ SGD.update */
  function sgd(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    const [i, j] = v.sel || [1, 0];
    let h = pipe(["sgd"], "u");
    if (st === 0) {
      h += `<div class="keys">${["W1", "b1", "W2", "b2"].map((k) => `<span class="${k === "W2" ? "on" : ""}">key = "${k}"</span>`).join("")}</div>`;
      h += `<div class="facts"><span>네 key 모두 같은 식으로 갱신 — 아래는 key = "W2"</span></div>`;
    }
    const pick = st === 1;
    h += row(
      mat({ id: "uw", name: 'params["W2"] (이전)', M: n.W2, idx: true, cell: (r, c) => (pick && r === i && c === j ? { cls: "sa" } : null) }),
      op(`− ${n.lr} ×`),
      mat({ id: "ug", name: 'grads["W2"]', M: n.dW2, idx: true, cls: "grad", cell: (r, c) => (pick && r === i && c === j ? { cls: "sb" } : null) }),
      op("="),
      mat({ id: "un", name: 'params["W2"] (이후)', M: n.W2_new, idx: true, cls: "out",
        hide: (r, c) => st === 0 || (pick && !(r === i && c === j)), cell: (r, c) => (pick && r === i && c === j ? { cls: "sr" } : null),
        tag: st >= 2 ? `<span class="dest">같은 배열을 제자리 수정 → Affine2.W도 같이 바뀜</span>` : "" }),
    );
    if (pick) {
      h += `<div class="calc"><span class="lhs">W2[${i}][${j}] =</span> <span class="ca">${fp(n.W2[i][j])}</span> − ${n.lr} × <span class="cb">${fp(n.dW2[i][j])}</span> = <span class="cr">${f(n.W2_new[i][j])}</span></div>`;
      h += `<div class="facts"><span>gradient가 음수 → 값이 커짐, 양수 → 작아짐 (loss가 줄어드는 방향)</span></div>`;
    }
    if (st >= 3) {
      h += `<div class="calc"><span class="lhs">같은 예시 배치 loss</span> <span class="cb">${f(n.loss)}</span> → <span class="cr">${f(n.loss_after)}</span> <small>(관찰용으로 forward를 한 번 더 계산 · train()은 하지 않음)</small></div>`;
    }
    if (v.real && t && t.sgd) {
      const s = t.sgd;
      h += realBox(t, kv([["lr", s.lr], ["같은 배치 loss", `${s.loss_before} → <b>${s.loss_after_same_batch}</b> (관찰용 추가 forward)`],
        ["Δ = −lr·grad", Object.values(s.params).every((p) => p.delta_equals_minus_lr_grad) ? "4개 key 모두 예" : "아니오"],
        ["같은 배열 객체 유지", Object.values(s.params).every((p) => p.same_object && p.shared_with_layer) ? "4개 key 모두 예" : "아니오"]]));
    }
    return h;
  }

  /* ------------------------------------------------------------------ 다음 배치 */
  function next(toy, t, v) {
    const n = toy.net;
    const st = v.st;
    if (st === 1) return batch(toy, t, { st: 6, second: true });
    let h = pipe(["batch"], "f");
    h += `<div class="calc"><span class="lhs">batch_losses</span> [ <span class="cr">${f(n.loss)}</span>${st >= 2 ? ", <span class=\"cb\">다음 배치 loss</span>" : ""} ]</div>`;
    if (st === 0) h += `<div class="facts"><span>loss는 float 하나 → 리스트에 쌓아 epoch 끝에 평균</span></div>`;
    if (st >= 2) h += `<div class="facts"><span>모든 배치가 끝나면 epoch_loss = 평균(batch_losses) → loss_history.append</span></div>`;
    if (v.real && t && t.epoch1) {
      const e = t.epoch1;
      h += realBox(t, kv([["1 → 2번 배치 loss", `${t.sgd.loss_before} → ${e.second_batch_loss}`],
        ["첫 epoch 평균", `${e.epoch_mean_loss} (${e.batch_losses.length}개 배치)`], ["첫 epoch 후 test 정확도", e.test_accuracy_after_epoch1 + "%"]]) +
        spark(e.batch_losses, "첫 epoch 배치별 loss"));
    }
    return h;
  }

  const SCENES = { batch, affine, relu, softmax, softmaxBack, affineBack, reluBack, grads, sgd, next };
  return { SCENES, f, esc, shape, bars, spark, kv };
})();
