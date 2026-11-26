/* Ludo RL web player: board rendering, turn flow and the agent panel. */
(function () {
  "use strict";
  const L = globalThis.LudoRL;
  const DATA = globalThis.LUDO_DATA;
  const SVGNS = "http://www.w3.org/2000/svg";
  const HUMAN = 0, AGENT = 1;
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ state
  const settings = {
    opponent: localStorage.getItem("ludo.opponent") || "ppo_final",
    starter: localStorage.getItem("ludo.starter") || "human",
    style: localStorage.getItem("ludo.style") || "greedy",
    pace: localStorage.getItem("ludo.pace") || "normal",
  };
  const score = { you: 0, agent: 0 };
  let game = null;
  let agent = null;
  let phase = "idle";        // human-roll | human-move | agent | over | busy
  let revealed = false;      // dice of the current turn shown
  let selectedDie = null;    // index into game.roll for the human
  let token = 0;             // cancels pending timers when a new game starts
  const els = {};

  const pace = () => (settings.pace === "fast" ? 0.45 : 1);
  const wait = (ms) => new Promise((r) => setTimeout(r, ms * pace()));

  // ------------------------------------------------------------------ board
  const board = DATA.board;
  const cell = (c) => [c[0] - 1, c[1] - 1];            // 17-grid coords -> 0-based board cell
  const centerOf = (c) => { const [x, y] = cell(c); return [x + 0.5, y + 0.5]; };

  function el(name, attrs = {}, parent) {
    const n = document.createElementNS(SVGNS, name);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }

  function drawBoard() {
    const svg = $("board");
    svg.innerHTML = "";
    const defs = el("defs", {}, svg);
    const mkGrad = (id, light, base, dark) => {
      const g = el("radialGradient", { id, cx: "38%", cy: "32%", r: "70%" }, defs);
      el("stop", { offset: "0%", "stop-color": light }, g);
      el("stop", { offset: "55%", "stop-color": base }, g);
      el("stop", { offset: "100%", "stop-color": dark }, g);
    };
    mkGrad("lacquer-red", "#ef7b66", "#c4412f", "#7f2418");
    mkGrad("lacquer-yellow", "#f8d98b", "#e0a83a", "#9c6a12");
    const sh = el("filter", { id: "piece-shadow", x: "-50%", y: "-50%", width: "200%", height: "200%" }, defs);
    el("feDropShadow", { dx: "0", dy: "0.07", stdDeviation: "0.06", "flood-color": "#2a1d10", "flood-opacity": "0.55" }, sh);

    // card
    el("rect", { x: -0.35, y: -0.35, width: 15.7, height: 15.7, rx: 0.55, fill: "#e3d8c1" }, svg);
    el("rect", { x: -0.1, y: -0.1, width: 15.2, height: 15.2, rx: 0.35, fill: "var(--paper)" }, svg);

    // yards: red bottom-left, yellow top-right, the other two are unused
    const yard = (x, y, zone, soft, active) => {
      el("rect", { x: x + 0.12, y: y + 0.12, width: 5.76, height: 5.76, rx: 0.35, fill: zone }, svg);
      el("rect", { x: x + 0.95, y: y + 0.95, width: 4.1, height: 4.1, rx: 0.3, fill: active ? "var(--paper-cell)" : "#e7dcc6" }, svg);
      if (!active) return;
      for (const [dx, dy] of [[2.5, 2.5], [3.5, 2.5], [2.5, 3.5], [3.5, 3.5]]) {
        el("circle", { cx: x + dx, cy: y + dy, r: 0.4, fill: "none", stroke: soft, "stroke-width": 0.06 }, svg);
      }
    };
    yard(0, 9, "var(--red-zone)", "var(--red-soft)", true);
    yard(9, 0, "var(--yellow-zone)", "var(--yellow-soft)", true);
    yard(0, 0, "var(--idle)", null, false);
    yard(9, 9, "var(--idle)", null, false);

    // track squares
    const special = new Map();
    for (let r = 10; r <= 14; r++) special.set(`8,${r}`, "var(--red-zone)");     // red home column
    for (let r = 2; r <= 6; r++) special.set(`8,${r}`, "var(--yellow-zone)");    // yellow home column
    special.set("7,14", "var(--red-zone)");                                      // red start
    special.set("9,2", "var(--yellow-zone)");                                    // yellow start
    for (let c = 2; c <= 6; c++) special.set(`${c},8`, "var(--idle)");           // unused home columns
    for (let c = 10; c <= 14; c++) special.set(`${c},8`, "var(--idle)");
    const arm = [];
    for (let c = 7; c <= 9; c++) for (let r = 1; r <= 6; r++) arm.push([c, r]);
    for (let c = 7; c <= 9; c++) for (let r = 10; r <= 15; r++) arm.push([c, r]);
    for (let r = 7; r <= 9; r++) for (let c = 1; c <= 6; c++) arm.push([c, r]);
    for (let r = 7; r <= 9; r++) for (let c = 10; c <= 15; c++) arm.push([c, r]);
    for (const [c, r] of arm) {
      el("rect", {
        x: c - 1 + 0.04, y: r - 1 + 0.04, width: 0.92, height: 0.92, rx: 0.1,
        fill: special.get(`${c},${r}`) || "var(--paper-cell)", stroke: "var(--ink)", "stroke-width": 0.025,
      }, svg);
    }

    // safe squares: a small star
    const star = (cx, cy, light) => {
      const pts = [];
      for (let i = 0; i < 10; i++) {
        const a = -Math.PI / 2 + (i * Math.PI) / 5;
        const rr = i % 2 ? 0.12 : 0.28;
        pts.push(`${(cx + rr * Math.cos(a)).toFixed(3)},${(cy + rr * Math.sin(a)).toFixed(3)}`);
      }
      el("polygon", { points: pts.join(" "), fill: light ? "rgba(255,255,255,0.85)" : "var(--ink-strong)" }, svg);
    };
    for (const c of board.safe) {
      const [cx, cy] = centerOf(c);
      const key = `${c[0]},${c[1]}`;
      star(cx, cy, special.has(key) && !special.get(key).includes("idle"));
    }

    // centre: the two finishing triangles
    el("polygon", { points: "6,9 9,9 7.5,7.5", fill: "var(--red-zone)" }, svg);
    el("polygon", { points: "6,6 9,6 7.5,7.5", fill: "var(--yellow-zone)" }, svg);
    el("polygon", { points: "6,6 6,9 7.5,7.5", fill: "var(--idle)" }, svg);
    el("polygon", { points: "9,6 9,9 7.5,7.5", fill: "var(--idle)" }, svg);
    el("rect", { x: 6, y: 6, width: 3, height: 3, fill: "none", stroke: "var(--ink)", "stroke-width": 0.03 }, svg);

    // layers
    els.ghosts = el("g", {}, svg);
    els.pieces = el("g", {}, svg);
    els.pieceNodes = [[], []];
    for (const player of [HUMAN, AGENT]) {
      for (let i = 0; i < 4; i++) {
        const g = el("g", { class: "piece", "data-player": player, "data-piece": i }, els.pieces);
        const body = el("g", { filter: "url(#piece-shadow)" }, g);
        el("circle", { r: 0.34, fill: `url(#lacquer-${player === HUMAN ? "red" : "yellow"})` }, body);
        el("circle", { r: 0.34, fill: "none", stroke: player === HUMAN ? "#7f2418" : "#946311", "stroke-width": 0.03, "stroke-opacity": 0.6 }, body);
        el("circle", { r: 0.17, fill: "none", stroke: "rgba(255,255,255,0.35)", "stroke-width": 0.035 }, body);
        el("ellipse", { cx: -0.1, cy: -0.13, rx: 0.12, ry: 0.07, fill: "rgba(255,255,255,0.45)" }, body);
        const num = el("text", {
          class: "piece-num", x: 0, y: 0.002, "text-anchor": "middle", "dominant-baseline": "central",
          fill: player === HUMAN ? "#fff7ef" : "#4a3208",
        }, g);
        num.textContent = String(i + 1);
        el("circle", { class: "halo", r: 0.44 }, g);
        if (player === HUMAN) {
          g.addEventListener("click", () => onPieceClick(i));
          g.addEventListener("mouseenter", () => onPieceHover(i));
          g.addEventListener("mouseleave", () => drawGhosts([]));
          g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPieceClick(i); } });
        }
        els.pieceNodes[player].push(g);
      }
    }
  }

  /** Board point (centre) for a piece of `player` at track position `pos`. */
  function pointFor(player, piece, pos) {
    if (pos === -1) return centerOf(board.yards[player][piece]);
    return centerOf(board.paths[player][pos]);
  }

  function layoutPieces(overrides = {}) {
    const groups = new Map();
    for (const player of [HUMAN, AGENT]) {
      for (let i = 0; i < 4; i++) {
        const key = `${player}:${i}`;
        const pos = key in overrides ? overrides[key] : game.pos[player][i];
        const [x, y] = pointFor(player, i, pos);
        const k = pos === -1 ? `yard${player}:${i}` : `${x},${y}`;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push({ player, i, x, y });
      }
    }
    for (const list of groups.values()) {
      const n = list.length;
      const offs = n === 1 ? [[0, 0]] : n === 2 ? [[-0.17, 0], [0.17, 0]]
        : [[-0.17, -0.17], [0.17, -0.17], [-0.17, 0.17], [0.17, 0.17], [0, 0], [0, 0], [0, 0], [0, 0]];
      const s = n === 1 ? 1 : 0.68;
      list.forEach((p, j) => {
        const node = els.pieceNodes[p.player][p.i];
        node.style.transform = `translate(${p.x + offs[j][0]}px, ${p.y + offs[j][1]}px) scale(${s})`;
      });
    }
  }

  /** The signature: faint rings on the squares a player is considering, sized by preference. */
  function drawGhosts(items) {
    els.ghosts.innerHTML = "";
    for (const it of items) {
      const [x, y] = pointFor(it.player, it.piece, it.to);
      const w = Math.max(0.12, Math.min(1, it.weight));
      el("circle", {
        class: "ghost", cx: x, cy: y, r: 0.2 + 0.22 * w,
        fill: it.player === HUMAN ? "rgba(196,65,47,0.14)" : "rgba(224,168,58,0.16)",
        stroke: it.player === HUMAN ? "#a8331f" : "#b27a14",
        "stroke-width": 0.03 + 0.05 * w, opacity: 0.35 + 0.65 * w,
      }, els.ghosts);
    }
  }

  async function animateMove(ev) {
    const player = ev.player, piece = ev.piece;
    const key = `${player}:${piece}`;
    const steps = [];
    if (ev.from === -1) steps.push(0);
    else for (let p = ev.from + 1; p <= ev.to; p++) steps.push(p);
    const capturedKey = ev.captured ? `${1 - player}:${ev.captured.piece}` : null;
    const over = {};
    if (capturedKey) over[capturedKey] = ev.captured.from;          // captured piece stays until we land
    for (const p of steps) {
      over[key] = p;
      layoutPieces(over);
      await wait(steps.length > 8 ? 70 : 110);
    }
    if (capturedKey) {
      await wait(120);
      delete over[capturedKey];
    }
    delete over[key];
    layoutPieces(over);
  }

  // ------------------------------------------------------------------- dice
  const PIPS = { 1: [4], 2: [0, 8], 3: [0, 4, 8], 4: [0, 2, 6, 8], 5: [0, 2, 4, 6, 8], 6: [0, 2, 3, 5, 6, 8] };

  function dieNode(value) {
    const d = document.createElement("button");
    d.className = "die";
    d.type = "button";
    for (let i = 0; i < 9; i++) d.appendChild(document.createElement("i"));
    setFace(d, value);
    return d;
  }
  function setFace(d, value) {
    [...d.children].forEach((pip, i) => pip.classList.toggle("on", (PIPS[value] || []).includes(i)));
    d.setAttribute("aria-label", `Die showing ${value}`);
  }

  function renderDice({ who = game.turn, rolling = false } = {}) {
    const box = $("dice");
    box.innerHTML = "";
    if (!revealed) return;
    if (!game.roll.length && !rolling) {
      const s = document.createElement("span");
      s.className = "dice-empty";
      s.textContent = game.lastRollWasForfeit ? "Three sixes, turn lost" : "";
      box.appendChild(s);
      return;
    }
    game.roll.forEach((v, di) => {
      const d = dieNode(v);
      if (who === AGENT) d.classList.add("agent");
      const usable = who === HUMAN && phase === "human-move" && game.actions().some((a) => a.di === di);
      if (usable) {
        d.classList.add("choosable");
        d.addEventListener("click", () => { selectedDie = di; refreshHuman(); });
      } else d.tabIndex = -1;
      if (di === selectedDie && who === HUMAN && phase === "human-move") d.classList.add("selected");
      box.appendChild(d);
    });
  }

  async function rollAnimation(who) {
    const box = $("dice");
    box.innerHTML = "";
    const n = Math.max(1, game.roll.length);
    const nodes = [];
    for (let i = 0; i < n; i++) {
      const d = dieNode(1 + Math.floor(Math.random() * 6));
      if (who === AGENT) d.classList.add("agent");
      d.classList.add("rolling");
      d.tabIndex = -1;
      box.appendChild(d);
      nodes.push(d);
    }
    for (let k = 0; k < 5; k++) {
      await wait(55);
      nodes.forEach((d) => setFace(d, 1 + Math.floor(Math.random() * 6)));
    }
    nodes.forEach((d) => d.classList.remove("rolling"));
    await wait(160);
  }

  // ----------------------------------------------------------------- status
  function setStatus(title, sub = "") {
    $("status-title").textContent = title;
    $("status-sub").textContent = sub;
    $("player-you").classList.toggle("active", !game.done && game.turn === HUMAN);
    $("player-agent").classList.toggle("active", !game.done && game.turn === AGENT);
  }

  function setRoll(enabled, label = "Roll") {
    $("roll").disabled = !enabled;
    $("roll-label").textContent = label;
  }

  const POS_NAME = (p) => (p === 56 ? "home" : p >= 51 ? `home column ${p - 50}` : `square ${p}`);

  function describe(ev) {
    if (ev.type === "pass") return "No legal move, passes";
    let s = ev.from === -1 ? `piece ${ev.piece + 1} enters` : `piece ${ev.piece + 1} to ${POS_NAME(ev.to)}`;
    if (ev.captured) s += ", captures";
    if (ev.win) s += ", wins";
    return s;
  }

  function log(player, die, text, decisionIndex = null) {
    const li = document.createElement("li");
    li.className = player === HUMAN ? "you" : "agent";
    li.innerHTML = `<span class="who">${player === HUMAN ? "You" : "Agent"}</span><span></span>`;
    const label = die ? `${die} · ${text}` : text;
    if (decisionIndex != null) {
      const b = document.createElement("button");
      b.className = "log-open";
      b.textContent = label;
      b.title = "Show what the agent saw";
      b.addEventListener("click", () => showDecision(decisionIndex));
      li.lastChild.appendChild(b);
    } else li.lastChild.textContent = label;
    $("log").prepend(li);
  }

  // ---------------------------------------------------------- agent panel
  const decisions = [];          // every agent decision of the current game
  let viewing = null;            // index of a past decision on display, null = latest

  /** The agent's own estimate of its winning chance, 0..1. */
  function estimateOf(thought) {
    if (thought.kind === "policy") {
      const view = L.viewOf(game);
      const lead = (view.me.reduce((s, p) => s + p + 1, 0) - view.opp.reduce((s, p) => s + p + 1, 0)) / 228;
      // the critic was trained with 0.5 x race-lead shaping, so its outcome estimate is V + 0.5 * lead
      return (Math.min(1, Math.max(-1, thought.value + 0.5 * lead)) + 1) / 2;
    }
    return thought.chosen.winChance;
  }

  function recordDecision(thought, die) {
    const d = {
      n: decisions.length + 1, kind: thought.kind, die,
      candidates: thought.candidates.map((c) => ({ ...c })), chosen: thought.chosen.a,
      estimate: estimateOf(thought), captured: thought.chosen.captured,
    };
    decisions.push(d);
    return decisions.length - 1;
  }

  function showDecision(index) {
    viewing = index === decisions.length - 1 ? null : index;
    renderDecision(decisions[index], viewing != null);
    drawChart();
  }

  function renderDecision(d, past) {
    const list = $("candidates");
    list.innerHTML = "";
    const policy = d.kind === "policy";
    $("insight-kind").textContent = policy ? "move probabilities" : "win chance per move";
    const distinct = new Set(d.candidates.map((c) => `${c.die}:${c.from}:${c.to}`)).size;
    $("decision-label").textContent = (past ? `Move ${d.n} of ${decisions.length}` : `Latest · move ${d.n}`) +
      ` · ${distinct} option${distinct > 1 ? "s" : ""}`;
    $("decision-latest").hidden = !past;
    // pieces on the same square give the same board, so they are one choice: merge them
    const groups = new Map();
    for (const c of d.candidates) {
      const key = `${c.die}:${c.from}:${c.to}`;
      if (!groups.has(key)) groups.set(key, { ...c, pieces: [], prob: 0, chosen: false });
      const g = groups.get(key);
      g.pieces.push(c.piece + 1);
      g.prob += c.prob || 0;
      if (c.a === d.chosen) g.chosen = true;
    }
    const cands = [...groups.values()].sort((a, b) => b.score - a.score);
    const shown = cands.slice(0, 6);
    const names = (ps) => (ps.length === 1 ? `Piece ${ps[0]}` : `Piece ${ps.slice(0, -1).join(", ")} or ${ps[ps.length - 1]}`);
    for (const c of shown) {
      const li = document.createElement("li");
      li.className = "cand" + (c.chosen ? " chosen" : "") + (past ? " past" : "");
      const val = policy ? c.prob : c.winChance;
      const where = c.from === -1 ? "enters" : c.to === 56 ? "reaches home" : `to ${c.to >= 51 ? "home column " + (c.to - 50) : "square " + c.to}`;
      li.innerHTML = `<div class="cand-move"><span class="die-chip">${c.die}</span>${names(c.pieces)} ${where}` +
        `${c.captured ? ' <span class="cand-tag">· captures</span>' : ""}</div>` +
        `<div class="cand-val">${(val * 100).toFixed(val < 0.1 ? 1 : 0)}%</div>` +
        `<div class="cand-bar"><span style="width:${(val * 100).toFixed(1)}%"></span></div>`;
      list.appendChild(li);
    }
    if (cands.length > shown.length) {
      const rest = cands.slice(shown.length);
      const more = document.createElement("li");
      more.className = "empty";
      more.textContent = policy
        ? `${rest.length} more share ${(rest.reduce((s, c) => s + c.prob, 0) * 100).toFixed(1)}%`
        : `${rest.length} more with lower estimates`;
      list.appendChild(more);
    }
    showEstimate(d.estimate);
  }

  function drawChart() {
    const box = $("chart");
    box.innerHTML = "";
    const W = box.clientWidth || 280, H = box.clientHeight || 128;
    const padL = 32, padR = 8, padT = 8, padB = 18;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Agent's estimated winning chance after each of its moves" }, box);
    const y = (p) => padT + (1 - p) * (H - padT - padB);
    const n = decisions.length;
    const x = (i) => padL + (n <= 1 ? (W - padL - padR) / 2 : (i * (W - padL - padR)) / (n - 1));
    for (const [p, cls] of [[0, "grid"], [0.5, "mid"], [1, "grid"]]) {
      el("line", { class: cls, x1: padL, x2: W - padR, y1: y(p), y2: y(p) }, svg);
      const t = el("text", { class: "axis", x: padL - 6, y: y(p) + 4, "text-anchor": "end" }, svg);
      t.textContent = `${p * 100}%`;
    }
    const tl = el("text", { class: "axis", x: W - padR, y: H - 2, "text-anchor": "end" }, svg);
    tl.textContent = n ? `move ${n}` : "";
    if (!n) return;
    const pts = decisions.map((d, i) => [x(i), y(d.estimate)]);
    if (n > 1) {
      el("path", { class: "area", d: `M${pts[0][0]},${y(0)} ` + pts.map((p) => `L${p[0]},${p[1]}`).join(" ") + ` L${pts[n - 1][0]},${y(0)} Z` }, svg);
      el("path", { class: "line", d: "M" + pts.map((p) => `${p[0]},${p[1]}`).join(" L") }, svg);
    }
    const sel = viewing != null ? viewing : n - 1;
    decisions.forEach((d, i) => {
      if (d.captured || i === sel) el("circle", { class: "pt" + (d.captured && i !== sel ? " capture" : ""), cx: pts[i][0], cy: pts[i][1], r: i === sel ? 4.5 : 3.5 }, svg);
    });
    // hover layer: one hit column per decision, bigger than the mark
    const tip = document.createElement("div");
    tip.className = "tip";
    box.appendChild(tip);
    const cursor = el("line", { class: "cursor", y1: padT, y2: H - padB, opacity: 0 }, svg);
    const colW = n <= 1 ? W - padL - padR : (W - padL - padR) / (n - 1);
    decisions.forEach((d, i) => {
      const r = el("rect", { class: "hit", x: pts[i][0] - colW / 2, y: 0, width: colW, height: H }, svg);
      r.addEventListener("mouseenter", () => {
        cursor.setAttribute("x1", pts[i][0]); cursor.setAttribute("x2", pts[i][0]); cursor.setAttribute("opacity", 1);
        tip.textContent = `Move ${d.n} · ${Math.round(d.estimate * 100)}%${d.captured ? " · capture" : ""}`;
        tip.style.left = `${pts[i][0]}px`; tip.style.top = `${pts[i][1]}px`;
        tip.classList.add("on");
      });
      r.addEventListener("mouseleave", () => { tip.classList.remove("on"); cursor.setAttribute("opacity", 0); });
      r.addEventListener("click", () => showDecision(i));
    });
  }

  function chartSummary(final = false) {
    if (!decisions.length) return;
    const est = decisions.map((d) => d.estimate);
    const hi = est.indexOf(Math.max(...est)), lo = est.indexOf(Math.min(...est));
    const caps = decisions.filter((d) => d.captured).length;
    $("chart-note").textContent = final
      ? `Ended at ${Math.round(est[est.length - 1] * 100)}%. Highest ${Math.round(est[hi] * 100)}% at move ${hi + 1}, lowest ${Math.round(est[lo] * 100)}% at move ${lo + 1}` +
        (caps ? `. Hollow points are its ${caps} capture${caps > 1 ? "s" : ""}` : "")
      : `${decisions.length} move${decisions.length > 1 ? "s" : ""} so far. Click a point to see that decision`;
  }

  function showEstimate(p) {
    if (p == null) { $("estimate").textContent = "–"; $("estimate-bar").style.width = "0"; return; }
    $("estimate").textContent = `${Math.round(p * 100)}%`;
    $("estimate-bar").style.width = `${(p * 100).toFixed(1)}%`;
  }

  // ------------------------------------------------------------ turn flow
  function humanMovesFor(di) {
    return game.actions().filter((a) => di == null || a.di === di);
  }

  function refreshHuman() {
    const acts = game.actions();
    const movable = new Set(humanMovesFor(selectedDie).map((a) => a.piece));
    els.pieceNodes[HUMAN].forEach((n, i) => {
      const ok = phase === "human-move" && (movable.has(i) || acts.some((a) => a.piece === i));
      n.classList.toggle("movable", ok);
      n.setAttribute("tabindex", ok ? "0" : "-1");
      n.setAttribute("role", ok ? "button" : "img");
      n.setAttribute("aria-label", `Your piece ${i + 1}${ok ? ", movable" : ""}`);
    });
    renderDice({ who: HUMAN });
    if (phase === "human-move") {
      const die = selectedDie != null ? game.roll[selectedDie] : null;
      const values = [...new Set(acts.map((a) => a.die))];
      setStatus("Your turn", values.length > 1 ? `Pick a die, then a piece to move ${die}` : `Pick a piece to move ${die}`);
    }
  }

  function onPieceHover(piece) {
    if (phase !== "human-move") return;
    const a = pickHumanAction(piece);
    drawGhosts(a ? [{ player: HUMAN, piece, to: a.to, weight: 0.85 }] : []);
  }

  function pickHumanAction(piece) {
    const acts = game.actions().filter((a) => a.piece === piece);
    if (!acts.length) return null;
    return acts.find((a) => a.di === selectedDie) || acts[0];
  }

  async function onPieceClick(piece) {
    if (phase !== "human-move") return;
    const a = pickHumanAction(piece);
    if (!a) return;
    phase = "busy";
    drawGhosts([]);
    refreshHuman();
    const t = token;
    const ev = game.step({ di: a.di, piece: a.piece });
    log(HUMAN, ev.die, describe(ev));
    renderDice({ who: HUMAN });
    await animateMove(ev);
    if (t !== token) return;
    afterMove(ev);
  }

  function afterMove(ev) {
    if (game.done) return finish();
    if (game.turn === HUMAN) {
      if (ev.bonus) { revealed = false; renderDice(); startHumanRoll(ev.captured ? "Capture, roll again" : "Piece home, roll again"); }
      else startHumanMove();
    } else agentTurn();
  }

  function startHumanRoll(sub = "Roll the dice") {
    phase = "human-roll";
    revealed = false;
    selectedDie = null;
    refreshHuman();
    renderDice();
    setStatus("Your turn", sub);
    setRoll(true, "Roll");
  }

  async function onRoll() {
    if (game && game.done) return newGame();
    if (phase !== "human-roll") return;
    phase = "busy";
    setRoll(false);
    const t = token;
    await rollAnimation(HUMAN);
    if (t !== token) return;
    revealed = true;
    game.lastRollWasForfeit = game.roll.length === 0;
    startHumanMove();
  }

  async function startHumanMove() {
    const acts = game.actions();
    if (!acts.length) {
      phase = "busy";
      renderDice({ who: HUMAN });
      setStatus("Your turn", game.roll.length ? "No legal move with this roll" : "Three sixes, turn lost");
      const t = token;
      const forfeit = game.roll.length === 0;
      await wait(1100);
      if (t !== token) return;
      game.step(null);
      log(HUMAN, null, forfeit ? "Three sixes, turn lost" : "No legal move, passes");
      return agentTurn();
    }
    phase = "human-move";
    selectedDie = acts[0].di;
    setRoll(false, "Roll");
    refreshHuman();
  }

  async function agentTurn() {
    phase = "agent";
    revealed = false;
    refreshHuman();
    setRoll(false);
    const t = token;
    setStatus(`${currentModel().name}'s turn`, "Rolling");
    await wait(350);
    if (t !== token) return;
    await rollAnimation(AGENT);
    if (t !== token) return;
    revealed = true;
    game.lastRollWasForfeit = game.roll.length === 0;
    await agentMoves(t);
  }

  async function agentMoves(t) {
    while (!game.done && game.turn === AGENT) {
      renderDice({ who: AGENT });
      const acts = game.actions();
      if (!acts.length) {
        setStatus(`${currentModel().name}'s turn`, game.roll.length ? "No legal move" : "Three sixes, turn lost");
        const forfeit = game.roll.length === 0;
        await wait(1000);
        if (t !== token) return;
        game.step(null);
        log(AGENT, null, forfeit ? "Three sixes, turn lost" : "No legal move, passes");
        break;
      }
      const { action, thought } = await decide();
      if (t !== token) return;
      let decisionIndex = null;
      if (thought) {
        decisionIndex = recordDecision(thought, Math.floor(thought.chosen.a / 4) + 1);
        viewing = null;
        renderDecision(decisions[decisionIndex], false);
        drawChart();
        chartSummary();
        const mx = Math.max(...thought.candidates.map((c) => (thought.kind === "policy" ? c.prob : c.winChance)));
        drawGhosts(thought.candidates.map((c) => ({
          player: AGENT, piece: c.piece, to: c.to,
          weight: (thought.kind === "policy" ? c.prob : c.winChance) / (mx || 1),
        })));
        markAgentDie(action.di);
        setStatus(`${currentModel().name}'s turn`, `Considering ${thought.candidates.length} move${thought.candidates.length > 1 ? "s" : ""}`);
        await wait(thought.candidates.length > 1 ? 900 : 450);
      } else {
        markAgentDie(action.di);
        await wait(450);
      }
      if (t !== token) return;
      drawGhosts([]);
      const ev = game.step(action);
      log(AGENT, ev.die, describe(ev), decisionIndex);
      renderDice({ who: AGENT });
      await animateMove(ev);
      if (t !== token) return;
      if (game.done) return finish();
      if (ev.bonus && game.turn === AGENT) {
        setStatus(`${currentModel().name}'s turn`, ev.captured ? "Captured, rolls again" : "Piece home, rolls again");
        await wait(500);
        if (t !== token) return;
        revealed = false;
        await rollAnimation(AGENT);
        if (t !== token) return;
        revealed = true;
      }
    }
    if (t !== token || game.done) return;
    await wait(250);
    startHumanRoll();
  }

  function markAgentDie(di) {
    [...$("dice").children].forEach((d, i) => d.classList.toggle("selected", i === di));
  }

  async function decide() {
    const m = currentModel();
    await new Promise((r) => setTimeout(r, 16));                 // let the status paint first
    if (m.kind === "heuristic" || m.kind === "random") {
      return { action: agent.thinkGame(game), thought: null };
    }
    const view = L.viewOf(game);
    const thought = m.kind === "policy" ? agent.think(view, { greedy: settings.style === "greedy" }) : agent.think(view);
    return { action: L.toAction(game, thought.chosen.a), thought };
  }

  function finish() {
    phase = "over";
    refreshHuman();
    drawGhosts([]);
    const youWon = game.winner === HUMAN;
    if (youWon) score.you++; else score.agent++;
    $("score-you").textContent = score.you;
    $("score-agent").textContent = score.agent;
    setStatus(youWon ? "You won" : `${currentModel().name} won`, `${score.you}–${score.agent} this session`);
    chartSummary(true);
    setRoll(true, "Play again");
  }

  // ------------------------------------------------------------- settings
  function currentModel() { return DATA.models.find((m) => m.id === settings.opponent) || DATA.models[0]; }

  function loadModel(m) {
    return new Promise((resolve, reject) => {
      if (m.kind === "heuristic") return resolve(new L.HeuristicAgent());
      if (m.kind === "random") return resolve(new L.RandomAgent());
      const ready = () => resolve(L.makeAgent(globalThis.LUDO_MODELS[m.id]));
      if (globalThis.LUDO_MODELS && globalThis.LUDO_MODELS[m.id]) return ready();
      const s = document.createElement("script");
      s.src = m.file;
      s.onload = ready;
      s.onerror = () => reject(new Error("could not load " + m.file));
      document.body.appendChild(s);
    });
  }

  function renderOpponents() {
    const box = $("opponents");
    box.innerHTML = "";
    for (const m of DATA.models) {
      const b = document.createElement("button");
      b.className = "opponent";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(m.id === settings.opponent));
      b.innerHTML = `<span class="opponent-name"></span><span class="opponent-rate">${(m.vsMilestone2 * 100).toFixed(1)}%</span><span class="opponent-desc"></span>`;
      b.querySelector(".opponent-name").textContent = m.name;
      b.querySelector(".opponent-desc").textContent = m.description;
      b.addEventListener("click", () => {
        if (settings.opponent === m.id) return;
        settings.opponent = m.id;
        localStorage.setItem("ludo.opponent", m.id);
        renderOpponents();
        newGame();
      });
      box.appendChild(b);
    }
    $("style-group").style.display = currentModel().kind === "policy" ? "" : "none";
  }

  function bindSegmented(id, key, onChange) {
    const box = $(id);
    const sync = () => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.value === settings[key])));
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      settings[key] = b.dataset.value;
      localStorage.setItem(`ludo.${key}`, settings[key]);
      sync();
      if (onChange) onChange();
    }));
    sync();
  }

  async function newGame() {
    token++;
    const t = token;
    const m = currentModel();
    $("agent-name").textContent = m.name;
    setRoll(false);
    $("log").innerHTML = "";
    decisions.length = 0;
    viewing = null;
    $("decision-label").textContent = "Latest decision";
    $("decision-latest").hidden = true;
    const learned = !(m.kind === "heuristic" || m.kind === "random");
    $("chart-note").textContent = learned ? "Fills in as the agent plays. Click a point to see that decision" : "This opponent does not estimate its chances";
    drawChart();
    $("candidates").innerHTML = `<li class="empty">${m.kind === "heuristic" || m.kind === "random" ? "This opponent has no learned preferences to show" : "The agent's options appear here on its turn"}</li>`;
    showEstimate(null);
    const start = settings.starter === "random" ? (Math.random() < 0.5 ? HUMAN : AGENT) : settings.starter === "agent" ? AGENT : HUMAN;
    game = new L.Game({ startTurn: start });
    revealed = false;
    selectedDie = null;
    layoutPieces();
    drawGhosts([]);
    renderDice();
    if (!agent || agent.__id !== m.id) {
      phase = "busy";
      setStatus("Loading", `${m.name}${m.bytes > 2e6 ? `, ${(m.bytes / 1e6).toFixed(1)} MB` : ""}`);
      try {
        agent = await loadModel(m);
        agent.__id = m.id;
      } catch (e) {
        setStatus("Could not load this model", e.message);
        return;
      }
      if (t !== token) return;
    }
    if (start === HUMAN) startHumanRoll();
    else agentTurn();
  }

  // ------------------------------------------------------------------- init
  function init() {
    drawBoard();
    renderOpponents();
    bindSegmented("starter", "starter", newGame);
    bindSegmented("style", "style");
    bindSegmented("pace", "pace");
    $("roll").addEventListener("click", onRoll);
    $("new-game").addEventListener("click", newGame);
    $("decision-latest").addEventListener("click", () => decisions.length && showDecision(decisions.length - 1));
    window.addEventListener("resize", () => drawChart());
    document.addEventListener("keydown", (e) => {
      if (e.target.closest && e.target.closest("input, textarea")) return;
      if ((e.key === " " || e.key === "Enter") && (phase === "human-roll" || phase === "over") && !e.target.closest(".piece, .opponent, .segmented, .die")) {
        e.preventDefault();
        onRoll();
      }
      if (phase === "human-move" && /^[1-4]$/.test(e.key)) onPieceClick(Number(e.key) - 1);
    });
    newGame();
  }

  init();
})();
