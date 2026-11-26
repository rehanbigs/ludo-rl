/* Ludo RL web player: board rendering, turn flow, agent insight and dice statistics.
 * Each seat (0 = red, 1 = yellow) is controlled either by the person playing or by an agent:
 *   "play"  mode: red is you, yellow is the chosen opponent
 *   "watch" mode: both seats are agents */
(function () {
  "use strict";
  const L = globalThis.LudoRL;
  const DATA = globalThis.LUDO_DATA;
  const SVGNS = "http://www.w3.org/2000/svg";
  const RED = 0, YELLOW = 1;
  const COLOR_NAME = ["Red", "Yellow"];
  const LINE = ["#d65a45", "#e0a83a"];
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ state
  const stored = (k, d) => localStorage.getItem(`ludo.${k}`) || d;
  const settings = {
    mode: stored("mode", "play"),
    opponent: stored("opponent", "ppo_final"),
    red: stored("red", "ppo_final"),
    yellow: stored("yellow", "td_search"),
    assign: stored("assign", "red"),
    starter: stored("starter", "human"),
    style: stored("style", "greedy"),
    pace: stored("pace", "normal"),
    start: stored("start", "0"),
  };
  const save = (k) => localStorage.setItem(`ludo.${k}`, settings[k]);
  const zero = () => [0, 0, 0, 0, 0, 0];
  const session = {
    play: { wins: [0, 0], dice: [zero(), zero()] },
    watch: { wins: [0, 0], dice: [zero(), zero()] },
  };
  const agents = new Map();                 // model id -> loaded agent
  let seats = [null, null];                 // { human: true } or { human: false, model, agent }
  let game = null;
  let phase = "idle";                       // human-roll | human-move | agent | over | busy
  let revealed = false;
  let selectedDie = null;
  let paused = false;
  let token = 0;                            // cancels pending work when a new game starts
  const els = {};

  const paceFactor = () => ({ normal: 1, fast: 0.45, fastest: 0.15 }[settings.pace] || 1);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function wait(ms) {
    await sleep(ms * paceFactor());
    while (paused && settings.mode === "watch") await sleep(100);
  }
  const watching = () => settings.mode === "watch";

  // ------------------------------------------------------------- naming
  const modelById = (id) => DATA.models.find((m) => m.id === id) || DATA.models[0];
  function modelIdFor(seat) {
    if (watching()) return seat === RED ? settings.red : settings.yellow;
    return seat === YELLOW ? settings.opponent : null;
  }
  function nameOf(seat) {
    if (!watching()) return seat === RED ? "You" : modelById(settings.opponent).name;
    return modelById(modelIdFor(seat)).name;
  }
  function shortName(seat) {
    if (!watching()) return seat === RED ? "You" : "Agent";
    return COLOR_NAME[seat];
  }
  /** "PPO final" in play mode, "Red · PPO final" when watching. */
  function longName(seat) {
    return watching() ? `${COLOR_NAME[seat]} · ${nameOf(seat)}` : nameOf(seat);
  }

  // ------------------------------------------------------------------ board
  const board = DATA.board;
  const cell = (c) => [c[0] - 1, c[1] - 1];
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

    el("rect", { x: -0.35, y: -0.35, width: 15.7, height: 15.7, rx: 0.55, fill: "#e3d8c1" }, svg);
    el("rect", { x: -0.1, y: -0.1, width: 15.2, height: 15.2, rx: 0.35, fill: "var(--paper)" }, svg);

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

    const special = new Map();
    for (let r = 10; r <= 14; r++) special.set(`8,${r}`, "var(--red-zone)");
    for (let r = 2; r <= 6; r++) special.set(`8,${r}`, "var(--yellow-zone)");
    special.set("7,14", "var(--red-zone)");
    special.set("9,2", "var(--yellow-zone)");
    for (let c = 2; c <= 6; c++) special.set(`${c},8`, "var(--idle)");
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

    el("polygon", { points: "6,9 9,9 7.5,7.5", fill: "var(--red-zone)" }, svg);
    el("polygon", { points: "6,6 9,6 7.5,7.5", fill: "var(--yellow-zone)" }, svg);
    el("polygon", { points: "6,6 6,9 7.5,7.5", fill: "var(--idle)" }, svg);
    el("polygon", { points: "9,6 9,9 7.5,7.5", fill: "var(--idle)" }, svg);
    el("rect", { x: 6, y: 6, width: 3, height: 3, fill: "none", stroke: "var(--ink)", "stroke-width": 0.03 }, svg);

    els.ghosts = el("g", {}, svg);
    els.pieces = el("g", {}, svg);
    els.pieceNodes = [[], []];
    for (const seat of [RED, YELLOW]) {
      for (let i = 0; i < 4; i++) {
        const g = el("g", { class: "piece", "data-player": seat, "data-piece": i }, els.pieces);
        const body = el("g", { filter: "url(#piece-shadow)" }, g);
        el("circle", { r: 0.34, fill: `url(#lacquer-${seat === RED ? "red" : "yellow"})` }, body);
        el("circle", { r: 0.34, fill: "none", stroke: seat === RED ? "#7f2418" : "#946311", "stroke-width": 0.03, "stroke-opacity": 0.6 }, body);
        el("circle", { r: 0.17, fill: "none", stroke: "rgba(255,255,255,0.35)", "stroke-width": 0.035 }, body);
        el("ellipse", { cx: -0.1, cy: -0.13, rx: 0.12, ry: 0.07, fill: "rgba(255,255,255,0.45)" }, body);
        const num = el("text", {
          class: "piece-num", x: 0, y: 0.002, "text-anchor": "middle", "dominant-baseline": "central",
          fill: seat === RED ? "#fff7ef" : "#4a3208",
        }, g);
        num.textContent = String(i + 1);
        el("circle", { class: "halo", r: 0.44 }, g);
        if (seat === RED) {
          g.addEventListener("click", () => onPieceClick(i));
          g.addEventListener("mouseenter", () => onPieceHover(i));
          g.addEventListener("mouseleave", () => phase === "human-move" && drawGhosts([]));
          g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPieceClick(i); } });
        }
        els.pieceNodes[seat].push(g);
      }
    }
  }

  function pointFor(seat, piece, pos) {
    if (pos === -1) return centerOf(board.yards[seat][piece]);
    return centerOf(board.paths[seat][pos]);
  }

  function layoutPieces(overrides = {}) {
    const groups = new Map();
    for (const seat of [RED, YELLOW]) {
      for (let i = 0; i < 4; i++) {
        const key = `${seat}:${i}`;
        const pos = key in overrides ? overrides[key] : game.pos[seat][i];
        const [x, y] = pointFor(seat, i, pos);
        const k = pos === -1 ? `yard${seat}:${i}` : `${x},${y}`;
        if (!groups.has(k)) groups.set(k, []);
        groups.get(k).push({ seat, i, x, y });
      }
    }
    for (const list of groups.values()) {
      const n = list.length;
      const offs = n === 1 ? [[0, 0]] : n === 2 ? [[-0.17, 0], [0.17, 0]]
        : [[-0.17, -0.17], [0.17, -0.17], [-0.17, 0.17], [0.17, 0.17], [0, 0], [0, 0], [0, 0], [0, 0]];
      const s = n === 1 ? 1 : 0.68;
      list.forEach((p, j) => {
        els.pieceNodes[p.seat][p.i].style.transform = `translate(${p.x + offs[j][0]}px, ${p.y + offs[j][1]}px) scale(${s})`;
      });
    }
  }

  /** The signature: faint rings on the squares a player is considering, sized by preference. */
  function drawGhosts(items) {
    els.ghosts.innerHTML = "";
    for (const it of items) {
      const [x, y] = pointFor(it.seat, it.piece, it.to);
      const w = Math.max(0.12, Math.min(1, it.weight));
      el("circle", {
        class: "ghost", cx: x, cy: y, r: 0.2 + 0.22 * w,
        fill: it.seat === RED ? "rgba(196,65,47,0.14)" : "rgba(224,168,58,0.16)",
        stroke: it.seat === RED ? "#a8331f" : "#b27a14",
        "stroke-width": 0.03 + 0.05 * w, opacity: 0.35 + 0.65 * w,
      }, els.ghosts);
    }
  }

  async function animateMove(ev) {
    const key = `${ev.player}:${ev.piece}`;
    const steps = [];
    if (ev.from === -1) steps.push(0);
    else for (let p = ev.from + 1; p <= ev.to; p++) steps.push(p);
    const capturedKey = ev.captured ? `${1 - ev.player}:${ev.captured.piece}` : null;
    const over = {};
    if (capturedKey) over[capturedKey] = ev.captured.from;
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

  function dieNode(value, seat) {
    const d = document.createElement("button");
    d.className = "die" + (seat === YELLOW ? " yellow" : "");
    d.type = "button";
    for (let i = 0; i < 9; i++) d.appendChild(document.createElement("i"));
    setFace(d, value);
    return d;
  }
  function setFace(d, value) {
    [...d.children].forEach((pip, i) => pip.classList.toggle("on", (PIPS[value] || []).includes(i)));
    d.setAttribute("aria-label", `Die showing ${value}`);
  }

  function renderDice(seat = game.turn) {
    const box = $("dice");
    box.innerHTML = "";
    if (!revealed) return;
    if (!game.roll.length) {
      const s = document.createElement("span");
      s.className = "dice-empty";
      s.textContent = game.lastRollWasForfeit ? "Three sixes, turn lost" : "";
      box.appendChild(s);
      return;
    }
    const humanTurn = seats[seat] && seats[seat].human && phase === "human-move";
    game.roll.forEach((v, di) => {
      const d = dieNode(v, seat);
      const usable = humanTurn && game.actions().some((a) => a.di === di);
      if (usable) {
        d.classList.add("choosable");
        d.addEventListener("click", () => { selectedDie = di; refreshHuman(); });
      } else d.tabIndex = -1;
      if (humanTurn && di === selectedDie) d.classList.add("selected");
      box.appendChild(d);
    });
  }

  async function rollAnimation(seat) {
    const box = $("dice");
    box.innerHTML = "";
    const n = Math.max(1, game.roll.length);
    const nodes = [];
    for (let i = 0; i < n; i++) {                        // decorative faces while "rolling"; the result is already drawn
      const d = dieNode(1 + Math.floor(Math.random() * 6), seat);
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

  /** Every die the engine draws is counted here, for both sides, from the same generator. */
  function countDice(seat, values) {
    const counts = session[settings.mode].dice[seat];
    for (const v of values) counts[v - 1] += 1;
    renderSession();
  }

  // ----------------------------------------------------------------- status
  function setStatus(title, sub = "") {
    $("status-title").textContent = title;
    $("status-sub").textContent = sub;
    for (const seat of [RED, YELLOW]) $(`player-${seat}`).classList.toggle("active", !!game && !game.done && game.turn === seat);
  }

  function setPrimary(enabled, label) {
    $("roll").disabled = !enabled;
    $("roll-label").textContent = label;
  }

  const POS_NAME = (p) => (p === 56 ? "home" : p >= 51 ? `home column ${p - 50}` : `square ${p}`);

  function describe(ev) {
    let s = ev.from === -1 ? `piece ${ev.piece + 1} enters` : `piece ${ev.piece + 1} to ${POS_NAME(ev.to)}`;
    if (ev.captured) s += ", captures";
    if (ev.win) s += ", wins";
    return s;
  }

  function log(seat, die, text, decisionIndex = null) {
    const li = document.createElement("li");
    li.className = seat === RED ? "red" : "yellow";
    li.innerHTML = `<span class="who"></span><span></span>`;
    li.firstChild.textContent = shortName(seat);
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

  function renderSession() {
    const s = session[settings.mode];
    for (const seat of [RED, YELLOW]) {
      $(`name-${seat}`).textContent = watching() ? COLOR_NAME[seat] : seat === RED ? "You" : "Agent";
      $(`wins-${seat}`).textContent = s.wins[seat];
      const c = s.dice[seat];
      const n = c.reduce((a, b) => a + b, 0);
      $(`avg-${seat}`).textContent = n ? (c.reduce((t, x, i) => t + x * (i + 1), 0) / n).toFixed(2) : "–";
      $(`six-${seat}`).textContent = n ? `${((100 * c[5]) / n).toFixed(1)}%` : "–";
      $(`avg-${seat}`).title = n ? `${n} dice rolled` : "";
    }
    const n0 = s.dice[RED].reduce((a, b) => a + b, 0), n1 = s.dice[YELLOW].reduce((a, b) => a + b, 0);
    const who = (seat) => (watching() ? COLOR_NAME[seat] : seat === RED ? "You" : "The agent");
    $("dice-note").textContent = (n0 + n1
      ? `This game: ${who(RED).toLowerCase()} ${watching() || who(RED) !== "You" ? "has" : "have"} rolled ${n0} ${n0 === 1 ? "die" : "dice"}, ${who(YELLOW).toLowerCase()} ${n1}. Small samples swing a lot. `
      : "") + "Both sides roll the same fair die, from the browser's cryptographic generator. A fair die averages 3.5 with 16.7% sixes";
  }

  // ---------------------------------------------------------- agent panel
  const decisions = [];
  let viewing = null;

  function estimateOf(thought) {
    if (thought.kind === "policy") {
      const view = L.viewOf(game);
      const lead = (view.me.reduce((s, p) => s + p + 1, 0) - view.opp.reduce((s, p) => s + p + 1, 0)) / 228;
      // the critic was trained with 0.5 x race-lead shaping, so its outcome estimate is V + 0.5 * lead
      return (Math.min(1, Math.max(-1, thought.value + 0.5 * lead)) + 1) / 2;
    }
    return thought.chosen.winChance;
  }

  function recordDecision(seat, thought) {
    const n = decisions.filter((d) => d.seat === seat).length + 1;
    decisions.push({
      seat, n, kind: thought.kind,
      candidates: thought.candidates.map((c) => ({ ...c })), chosen: thought.chosen.a,
      estimate: estimateOf(thought), captured: thought.chosen.captured,
    });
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
    const groups = new Map();
    for (const c of d.candidates) {
      const key = `${c.die}:${c.from}:${c.to}`;
      if (!groups.has(key)) groups.set(key, { ...c, pieces: [], prob: 0, chosen: false });
      const g = groups.get(key);
      g.pieces.push(c.piece + 1);
      g.prob += c.prob || 0;
      if (c.a === d.chosen) g.chosen = true;
    }
    const total = decisions.filter((x) => x.seat === d.seat).length;
    const who = watching() ? `${COLOR_NAME[d.seat]} · ` : "";
    $("decision-label").textContent = `${who}${past ? `move ${d.n} of ${total}` : `latest, move ${d.n}`} · ${groups.size} option${groups.size > 1 ? "s" : ""}`;
    $("decision-latest").hidden = !past;
    const cands = [...groups.values()].sort((a, b) => b.score - a.score);
    const shown = cands.slice(0, 6);
    const names = (ps) => (ps.length === 1 ? `Piece ${ps[0]}` : `Piece ${ps.slice(0, -1).join(", ")} or ${ps[ps.length - 1]}`);
    for (const c of shown) {
      const li = document.createElement("li");
      li.className = "cand" + (c.chosen ? " chosen" : "") + (d.seat === RED ? " red" : "");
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
    $("estimate-label").textContent = `${watching() ? COLOR_NAME[d.seat] + "'s" : "Its"} winning chance, by its own estimate`;
    $("estimate-bar").style.background = LINE[d.seat];
    showEstimate(d.estimate);
  }

  function showEstimate(p) {
    if (p == null) { $("estimate").textContent = "–"; $("estimate-bar").style.width = "0"; return; }
    $("estimate").textContent = `${Math.round(p * 100)}%`;
    $("estimate-bar").style.width = `${(p * 100).toFixed(1)}%`;
  }

  function agentSeats() { return [RED, YELLOW].filter((s) => seats[s] && !seats[s].human && seats[s].model.kind !== "heuristic" && seats[s].model.kind !== "random"); }

  function renderLegend() {
    const box = $("chart-legend");
    box.innerHTML = "";
    const list = agentSeats();
    if (list.length < 2) return;                     // a single series is named by the title
    for (const s of list) {
      const span = document.createElement("span");
      span.innerHTML = `<span class="dot" style="background:${LINE[s]}"></span>`;
      span.append(COLOR_NAME[s]);
      box.appendChild(span);
    }
  }

  function drawChart() {
    const box = $("chart");
    box.innerHTML = "";
    const W = box.clientWidth || 280, H = box.clientHeight || 128;
    const padL = 32, padR = 8, padT = 8, padB = 18;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Each agent's estimated winning chance after each of its moves" }, box);
    const y = (p) => padT + (1 - p) * (H - padT - padB);
    const N = decisions.length;
    const x = (i) => padL + (N <= 1 ? (W - padL - padR) / 2 : (i * (W - padL - padR)) / (N - 1));
    for (const [p, cls] of [[0, "grid"], [0.5, "mid"], [1, "grid"]]) {
      el("line", { class: cls, x1: padL, x2: W - padR, y1: y(p), y2: y(p) }, svg);
      const t = el("text", { class: "axis", x: padL - 6, y: y(p) + 4, "text-anchor": "end" }, svg);
      t.textContent = `${p * 100}%`;
    }
    const tl = el("text", { class: "axis", x: W - padR, y: H - 2, "text-anchor": "end" }, svg);
    tl.textContent = N ? `${N} decision${N === 1 ? "" : "s"}` : "";
    if (!N) return;
    const pts = decisions.map((d, i) => [x(i), y(d.estimate)]);
    const series = [RED, YELLOW].map((s) => decisions.map((d, i) => (d.seat === s ? i : -1)).filter((i) => i >= 0));
    const single = series.filter((s) => s.length).length === 1;
    series.forEach((idx, s) => {
      if (idx.length > 1) {
        if (single) el("path", { class: "area", d: `M${pts[idx[0]][0]},${y(0)} ` + idx.map((i) => `L${pts[i][0]},${pts[i][1]}`).join(" ") + ` L${pts[idx[idx.length - 1]][0]},${y(0)} Z` }, svg);
        el("path", { class: "line", stroke: LINE[s], d: "M" + idx.map((i) => `${pts[i][0]},${pts[i][1]}`).join(" L") }, svg);
      }
    });
    const sel = viewing != null ? viewing : N - 1;
    decisions.forEach((d, i) => {
      if (d.captured || i === sel) {
        const capture = d.captured && i !== sel;
        el("circle", { class: "pt" + (capture ? " capture" : ""), cx: pts[i][0], cy: pts[i][1], r: i === sel ? 4.5 : 3.5,
          fill: capture ? "var(--surface-1)" : LINE[d.seat], stroke: capture ? LINE[d.seat] : "var(--surface-1)" }, svg);
      }
    });
    const tip = document.createElement("div");
    tip.className = "tip";
    box.appendChild(tip);
    const cursor = el("line", { class: "cursor", y1: padT, y2: H - padB, opacity: 0 }, svg);
    const colW = N <= 1 ? W - padL - padR : (W - padL - padR) / (N - 1);
    decisions.forEach((d, i) => {
      const r = el("rect", { class: "hit", x: pts[i][0] - colW / 2, y: 0, width: colW, height: H }, svg);
      r.addEventListener("mouseenter", () => {
        cursor.setAttribute("x1", pts[i][0]); cursor.setAttribute("x2", pts[i][0]); cursor.setAttribute("opacity", 1);
        tip.textContent = `${watching() ? COLOR_NAME[d.seat] + " · " : ""}move ${d.n} · ${Math.round(d.estimate * 100)}%${d.captured ? " · capture" : ""}`;
        tip.style.left = `${pts[i][0]}px`; tip.style.top = `${pts[i][1]}px`;
        tip.classList.add("on");
      });
      r.addEventListener("mouseleave", () => { tip.classList.remove("on"); cursor.setAttribute("opacity", 0); });
      r.addEventListener("click", () => showDecision(i));
    });
  }

  function chartSummary(final = false) {
    if (!decisions.length) return;
    if (!final) { $("chart-note").textContent = `${decisions.length} decision${decisions.length === 1 ? "" : "s"} so far. Click a point to see one`; return; }
    const parts = [];
    for (const s of agentSeats()) {
      const est = decisions.filter((d) => d.seat === s).map((d) => d.estimate);
      if (!est.length) continue;
      const hi = est.indexOf(Math.max(...est)), lo = est.indexOf(Math.min(...est));
      parts.push(`${watching() ? COLOR_NAME[s] : "The agent"} ended at ${Math.round(est[est.length - 1] * 100)}%, ` +
        `highest ${Math.round(est[hi] * 100)}% at move ${hi + 1}, lowest ${Math.round(est[lo] * 100)}% at move ${lo + 1}`);
    }
    const caps = decisions.filter((d) => d.captured).length;
    $("chart-note").textContent = parts.join(". ") + (caps ? `. Hollow points are captures` : "");
  }

  // ------------------------------------------------------- human turn flow
  function refreshHuman() {
    const humanSeat = seats[RED] && seats[RED].human;
    const acts = humanSeat && phase === "human-move" ? game.actions() : [];
    els.pieceNodes[RED].forEach((n, i) => {
      const ok = acts.some((a) => a.piece === i);
      n.classList.toggle("movable", ok);
      n.setAttribute("tabindex", ok ? "0" : "-1");
      n.setAttribute("role", ok ? "button" : "img");
      n.setAttribute("aria-label", `${humanSeat ? "Your" : "Red"} piece ${i + 1}${ok ? ", movable" : ""}`);
    });
    if (phase === "human-move") {
      renderDice(RED);
      const die = selectedDie != null ? game.roll[selectedDie] : null;
      const values = [...new Set(acts.map((a) => a.die))];
      setStatus("Your turn", values.length > 1 ? `Pick a die, then a piece to move ${die}` : `Pick a piece to move ${die}`);
    }
  }

  function pickHumanAction(piece) {
    const acts = game.actions().filter((a) => a.piece === piece);
    if (!acts.length) return null;
    return acts.find((a) => a.di === selectedDie) || acts[0];
  }

  function onPieceHover(piece) {
    if (phase !== "human-move") return;
    const a = pickHumanAction(piece);
    drawGhosts(a ? [{ seat: RED, piece, to: a.to, weight: 0.85 }] : []);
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
    log(RED, ev.die, describe(ev));
    renderDice(RED);
    await animateMove(ev);
    if (t !== token) return;
    if (game.done) return finish();
    if (game.turn === RED) {
      if (ev.bonus) { revealed = false; renderDice(); startHumanRoll(ev.captured ? "Capture, roll again" : "Piece home, roll again"); }
      else startHumanMove();
    } else runTurn();
  }

  function startHumanRoll(sub = "Roll the dice") {
    phase = "human-roll";
    revealed = false;
    selectedDie = null;
    refreshHuman();
    renderDice();
    setStatus("Your turn", sub);
    setPrimary(true, "Roll");
  }

  async function startHumanMove() {
    const acts = game.actions();
    if (!acts.length) {
      phase = "busy";
      renderDice(RED);
      setStatus("Your turn", game.roll.length ? "No legal move with this roll" : "Three sixes, turn lost");
      const t = token;
      const forfeit = game.roll.length === 0;
      await wait(1100);
      if (t !== token) return;
      game.step(null);
      log(RED, null, forfeit ? "Three sixes, turn lost" : "No legal move, passes");
      return runTurn();
    }
    phase = "human-move";
    selectedDie = acts[0].di;
    setPrimary(false, "Roll");
    refreshHuman();
  }

  // ------------------------------------------------------- agent turn flow
  async function decide(seat) {
    const ctrl = seats[seat];
    await sleep(16);                                  // let the status paint first
    if (ctrl.model.kind === "heuristic" || ctrl.model.kind === "random") return { action: ctrl.agent.thinkGame(game), thought: null };
    const view = L.viewOf(game);
    const thought = ctrl.model.kind === "policy" ? ctrl.agent.think(view, { greedy: settings.style === "greedy" }) : ctrl.agent.think(view);
    return { action: L.toAction(game, thought.chosen.a), thought };
  }

  function markDie(di) {
    [...$("dice").children].forEach((d, i) => d.classList.toggle("selected", i === di));
  }

  async function agentTurn(seat) {
    phase = "agent";
    revealed = false;
    refreshHuman();
    if (!watching()) setPrimary(false, "Roll");
    const t = token;
    setStatus(`${longName(seat)} to move`, "Rolling");
    await wait(350);
    if (t !== token) return;
    await rollAnimation(seat);
    if (t !== token) return;
    revealed = true;
    game.lastRollWasForfeit = game.roll.length === 0;

    while (!game.done && game.turn === seat) {
      renderDice(seat);
      if (!game.actions().length) {
        setStatus(`${longName(seat)} to move`, game.roll.length ? "No legal move" : "Three sixes, turn lost");
        const forfeit = game.roll.length === 0;
        await wait(1000);
        if (t !== token) return;
        game.step(null);
        log(seat, null, forfeit ? "Three sixes, turn lost" : "No legal move, passes");
        break;
      }
      const { action, thought } = await decide(seat);
      if (t !== token) return;
      let decisionIndex = null;
      if (thought) {
        decisionIndex = recordDecision(seat, thought);
        viewing = null;
        renderDecision(decisions[decisionIndex], false);
        drawChart();
        chartSummary();
        const val = (c) => (thought.kind === "policy" ? c.prob : c.winChance);
        const mx = Math.max(...thought.candidates.map(val));
        drawGhosts(thought.candidates.map((c) => ({ seat, piece: c.piece, to: c.to, weight: val(c) / (mx || 1) })));
        markDie(action.di);
        const options = new Set(thought.candidates.map((c) => `${c.die}:${c.from}:${c.to}`)).size;
        setStatus(`${longName(seat)} to move`, `Considering ${options} option${options > 1 ? "s" : ""}`);
        await wait(options > 1 ? 900 : 450);
      } else {
        markDie(action.di);
        await wait(450);
      }
      if (t !== token) return;
      drawGhosts([]);
      const ev = game.step(action);
      log(seat, ev.die, describe(ev), decisionIndex);
      renderDice(seat);
      await animateMove(ev);
      if (t !== token) return;
      if (game.done) return finish();
      if (ev.bonus && game.turn === seat) {
        setStatus(`${longName(seat)} to move`, ev.captured ? "Captured, rolls again" : "Piece home, rolls again");
        await wait(500);
        if (t !== token) return;
        revealed = false;
        await rollAnimation(seat);
        if (t !== token) return;
        revealed = true;
      }
    }
    if (t !== token || game.done) return;
    await wait(250);
    if (t !== token) return;
    runTurn();
  }

  function runTurn() {
    if (game.done) return finish();
    const seat = game.turn;
    if (seats[seat].human) startHumanRoll();
    else agentTurn(seat);
  }

  function finish() {
    phase = "over";
    refreshHuman();
    drawGhosts([]);
    const s = session[settings.mode];
    s.wins[game.winner] += 1;
    renderSession();
    const title = !watching() && game.winner === RED ? "You won" : `${longName(game.winner)} won`;
    setStatus(title, `${shortName(RED)} ${s.wins[RED]} – ${s.wins[YELLOW]} ${shortName(YELLOW)} this session`);
    chartSummary(true);
    paused = false;
    setPrimary(true, watching() ? "Watch again" : "Play again");
  }

  // ------------------------------------------------------------- primary action
  function onPrimary() {
    if (!game) return;
    if (phase === "over") return newGame();
    if (watching()) {
      paused = !paused;
      setPrimary(true, paused ? "Resume" : "Pause");
      if (paused) $("status-sub").textContent = "Paused";
      return;
    }
    onRollButton();
  }

  async function onRollButton() {
    if (phase !== "human-roll") return;
    phase = "busy";
    setPrimary(false, "Roll");
    const t = token;
    await rollAnimation(RED);
    if (t !== token) return;
    revealed = true;
    game.lastRollWasForfeit = game.roll.length === 0;
    startHumanMove();
  }

  // ------------------------------------------------------------- settings
  function loadAgent(m) {
    return new Promise((resolve, reject) => {
      if (agents.has(m.id)) return resolve(agents.get(m.id));
      const done = (a) => { agents.set(m.id, a); resolve(a); };
      if (m.kind === "heuristic") return done(new L.HeuristicAgent());
      if (m.kind === "random") return done(new L.RandomAgent());
      if (globalThis.LUDO_MODELS && globalThis.LUDO_MODELS[m.id]) return done(L.makeAgent(globalThis.LUDO_MODELS[m.id]));
      const s = document.createElement("script");
      s.src = m.file;
      s.onload = () => done(L.makeAgent(globalThis.LUDO_MODELS[m.id]));
      s.onerror = () => reject(new Error("could not load " + m.file));
      document.body.appendChild(s);
    });
  }

  function renderOpponents() {
    const box = $("opponents");
    box.innerHTML = "";
    $("players-title").textContent = watching() ? "Agents" : "Opponent";
    $("assign").hidden = !watching();
    for (const m of DATA.models) {
      const b = document.createElement("button");
      b.className = "opponent";
      b.setAttribute("role", "radio");
      const target = watching() ? settings[settings.assign] : settings.opponent;
      b.setAttribute("aria-checked", String(m.id === target));
      b.innerHTML = `<span class="opponent-name"><span class="opponent-marks"></span><span class="label"></span></span>` +
        `<span class="opponent-rate">${(m.vsMilestone2 * 100).toFixed(1)}%</span><span class="opponent-desc"></span>`;
      b.querySelector(".label").textContent = m.name;
      b.querySelector(".opponent-desc").textContent = m.description;
      const marks = b.querySelector(".opponent-marks");
      const mark = (cls) => { const d = document.createElement("span"); d.className = `dot ${cls}`; marks.appendChild(d); };
      if (watching()) {
        if (m.id === settings.red) mark("dot-you");
        if (m.id === settings.yellow) mark("dot-agent");
      } else if (m.id === settings.opponent) mark("dot-agent");
      if (!marks.children.length) marks.remove();
      b.addEventListener("click", () => {
        const key = watching() ? settings.assign : "opponent";
        if (settings[key] === m.id) return;
        settings[key] = m.id;
        save(key);
        renderOpponents();
        newGame();
      });
      box.appendChild(b);
    }
  }

  function bindSegmented(id, key, onChange) {
    const box = $(id);
    const sync = () => box.querySelectorAll("button").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.value === settings[key])));
    box.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      if (settings[key] === b.dataset.value) return;
      settings[key] = b.dataset.value;
      save(key);
      sync();
      if (onChange) onChange();
    }));
    sync();
    return sync;
  }

  function applyModeLabels() {
    const starter = $("starter").querySelectorAll("button");
    starter[0].textContent = watching() ? "Red" : "You";
    starter[1].textContent = watching() ? "Yellow" : "Agent";
    $("insight-title").textContent = watching() ? "What the agents see" : "What the agent sees";
    $("chart-title").textContent = watching() ? "Estimates over the game" : "Its estimate over the game";
    document.title = watching() ? "Ludo RL · agents playing each other" : "Ludo RL · play against a trained agent";
  }

  async function newGame() {
    token++;
    const t = token;
    paused = false;
    applyModeLabels();
    renderOpponents();
    setPrimary(false, watching() ? "Pause" : "Roll");
    $("log").innerHTML = "";
    decisions.length = 0;
    viewing = null;
    $("decision-label").textContent = "Latest decision";
    $("decision-latest").hidden = true;
    showEstimate(null);
    for (const seat of [RED, YELLOW]) $(`chip-${seat}`).textContent = watching() ? `${COLOR_NAME[seat]} · ${nameOf(seat)}` : nameOf(seat);

    const start = settings.starter === "random" ? (Math.random() < 0.5 ? RED : YELLOW) : settings.starter === "agent" ? YELLOW : RED;
    session[settings.mode].dice = [zero(), zero()];          // dice statistics are per game; wins are per session
    game = new L.Game({ startTurn: start, onRoll: countDice, piecesOut: Number(settings.start) });
    revealed = false;
    selectedDie = null;
    layoutPieces();
    drawGhosts([]);
    renderDice();
    renderSession();

    // controllers
    const next = [];
    for (const seat of [RED, YELLOW]) {
      const id = modelIdFor(seat);
      if (id == null) { next.push({ human: true }); continue; }
      const m = modelById(id);
      let agent = agents.get(m.id);
      if (!agent) {
        phase = "busy";
        setStatus("Loading", `${m.name}${m.bytes > 2e6 ? `, ${(m.bytes / 1e6).toFixed(1)} MB` : ""}`);
        try { agent = await loadAgent(m); } catch (e) { setStatus("Could not load this model", e.message); return; }
        if (t !== token) return;
      }
      next.push({ human: false, model: m, agent });
    }
    seats = next;
    $("style-group").style.display = seats.some((s) => !s.human && s.model.kind === "policy") ? "" : "none";
    renderLegend();
    const learned = agentSeats().length > 0;
    $("candidates").innerHTML = `<li class="empty">${learned ? (watching() ? "Each agent's options appear here on its turn" : "The agent's options appear here on its turn") : "This opponent has no learned preferences to show"}</li>`;
    $("chart-note").textContent = learned ? "Fills in as the agents play. Click a point to see that decision" : "This opponent does not estimate its chances";
    drawChart();
    if (watching()) setPrimary(true, "Pause");
    runTurn();
  }

  // ------------------------------------------------------------------- init
  function init() {
    drawBoard();
    bindSegmented("mode", "mode", newGame);
    bindSegmented("assign", "assign", renderOpponents);
    bindSegmented("starter", "starter", newGame);
    bindSegmented("start", "start", newGame);
    bindSegmented("style", "style");
    bindSegmented("pace", "pace");
    $("roll").addEventListener("click", onPrimary);
    $("new-game").addEventListener("click", newGame);
    $("decision-latest").addEventListener("click", () => decisions.length && showDecision(decisions.length - 1));
    window.addEventListener("resize", () => drawChart());
    document.addEventListener("keydown", (e) => {
      if (e.target.closest && e.target.closest("input, textarea")) return;
      const onControl = e.target.closest && e.target.closest(".piece, .opponent, .segmented, .die, .log-open, .link, #new-game");
      if ((e.key === " " || e.key === "Enter") && !onControl && (phase === "human-roll" || phase === "over" || watching())) {
        e.preventDefault();
        onPrimary();
      }
      if (phase === "human-move" && /^[1-4]$/.test(e.key)) onPieceClick(Number(e.key) - 1);
    });
    newGame();
  }

  init();
})();
