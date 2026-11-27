/* Ludo RL web player: board rendering, turn flow, agent insight and dice statistics.
 * 2, 3 or 4 players. Seat k is the k-th colour in turn order (red, green, yellow, blue; with two
 * players red and yellow). Each seat is the person playing or an agent:
 *   "play"  mode: red is you, every other colour is an agent
 *   "watch" mode: every colour is an agent */
(function () {
  "use strict";
  const L = globalThis.LudoRL;
  const DATA = globalThis.LUDO_DATA;
  const SVGNS = "http://www.w3.org/2000/svg";
  const RED = 0;                            // the person's seat in play mode
  const COLORS = ["red", "green", "yellow", "blue"];
  const SEAT_COLORS = { 2: ["red", "yellow"], 3: ["red", "green", "yellow"], 4: ["red", "green", "yellow", "blue"] };
  const NAME = { red: "Red", green: "Green", yellow: "Yellow", blue: "Blue" };
  // series colours, validated for the dark surface (all pairs, colour-vision deficiencies included)
  const LINE = { red: "#c8434b", green: "#1fa08a", yellow: "#c69229", blue: "#7a8ee6" };
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ state
  const stored = (k, d) => localStorage.getItem(`ludo.${k}`) || d;
  const settings = {
    mode: stored("mode", "play"),
    players: stored("players", "2"),
    assign: stored("assign", "yellow"),
    starter: stored("starter", "red"),
    style: stored("style", "greedy"),
    pace: stored("pace", "normal"),
    start: stored("start", "0"),
  };
  if (settings.starter === "human") settings.starter = "red";       // values from the 2-player version
  if (settings.starter === "agent") settings.starter = "yellow";
  // the model behind each colour, per mode
  const picks = {
    play: {
      green: stored("play.green", "ppo_multi"),
      yellow: stored("play.yellow", stored("opponent", "ppo_multi")),
      blue: stored("play.blue", "ppo_multi"),
    },
    watch: {
      red: stored("watch.red", stored("red", "ppo_multi")),
      green: stored("watch.green", "heuristic"),
      yellow: stored("watch.yellow", stored("yellow", "ppo_final")),
      blue: stored("watch.blue", "heuristic"),
    },
  };
  const DEFAULT_PICK = { play: { green: "ppo_multi", yellow: "ppo_multi", blue: "ppo_multi" },
    watch: { red: "ppo_multi", green: "heuristic", yellow: "ppo_final", blue: "heuristic" } };
  for (const mode of Object.keys(picks)) {               // choices saved for models this page no longer has
    for (const c of Object.keys(picks[mode])) {
      if (!DATA.models.some((m) => m.id === picks[mode][c])) picks[mode][c] = DEFAULT_PICK[mode][c];
    }
  }
  const save = (k) => localStorage.setItem(`ludo.${k}`, settings[k]);
  const zero = () => [0, 0, 0, 0, 0, 0];
  // wins per colour for the session, dice per colour for the current game; one record per mode and player count
  const sessions = {};
  const sessionFor = () => {
    const k = `${settings.mode}:${settings.players}`;
    if (!sessions[k]) sessions[k] = { wins: {}, dice: {} };
    return sessions[k];
  };
  const agents = new Map();                 // model id -> loaded agent
  let seats = [];                           // { human: true } or { human: false, model, agent }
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
  const nPlayers = () => (game ? game.players : Number(settings.players));
  const setupColors = () => SEAT_COLORS[Number(settings.players)];
  const colorOf = (seat) => SEAT_COLORS[nPlayers()][seat];
  const seatList = () => SEAT_COLORS[nPlayers()].map((_, s) => s);
  const isHuman = (seat) => !watching() && seat === RED;
  const duel = () => nPlayers() === 2 && !watching();   // you against one agent: "You" and "Agent"

  // ------------------------------------------------------------- naming
  const modelById = (id) => DATA.models.find((m) => m.id === id) || DATA.models[0];
  /** colours whose model the person chooses: every agent colour of the current setup */
  const agentColors = () => setupColors().filter((c) => watching() || c !== "red");
  function modelIdFor(seat) {
    return isHuman(seat) ? null : picks[settings.mode][colorOf(seat)];
  }
  function nameOf(seat) {
    return isHuman(seat) ? "You" : modelById(modelIdFor(seat)).name;
  }
  /** "You" and "Agent" in a 2-player game against an agent, otherwise the colour. */
  function shortName(seat) {
    if (isHuman(seat)) return "You";
    return duel() ? "Agent" : NAME[colorOf(seat)];
  }
  /** "PPO final" against a single agent, "Green · PPO final" otherwise. */
  function longName(seat) {
    if (isHuman(seat)) return "You";
    return duel() ? nameOf(seat) : `${NAME[colorOf(seat)]} · ${nameOf(seat)}`;
  }

  // ------------------------------------------------------------------ board
  const board = DATA.board;
  // The 52-cell loop counted from red's start: red's track, then the one cell red skips (yellow's 25).
  const LOOP = board.paths[0].slice(0, 51).concat([board.paths[1][25]]);
  const START = { red: 0, green: 13, yellow: 26, blue: 39 };
  const HOME = {                                       // home column (51-55) and finish (56)
    red: board.paths[0].slice(51), yellow: board.paths[1].slice(51),
    green: [[2, 8], [3, 8], [4, 8], [5, 8], [6, 8], [7, 8]],
    blue: [[14, 8], [13, 8], [12, 8], [11, 8], [10, 8], [9, 8]],
  };
  const PATHS = {};
  for (const c of COLORS) PATHS[c] = [...Array(51).keys()].map((p) => LOOP[(p + START[c]) % 52]).concat(HOME[c]);
  const YARDS = {
    red: board.yards[0], yellow: board.yards[1],
    green: [[3, 3], [4, 3], [3, 4], [4, 4]], blue: [[12, 12], [13, 12], [12, 13], [13, 13]],
  };
  const YARD_ORIGIN = { red: [0, 9], green: [0, 0], yellow: [9, 0], blue: [9, 9] };
  const LACQUER = {                                    // light, base, dark, rim, number
    red: ["#ef7b66", "#c4412f", "#7f2418", "#7f2418", "#fff7ef"],
    yellow: ["#f8d98b", "#e0a83a", "#9c6a12", "#946311", "#4a3208"],
    green: ["#6fd1b4", "#1f9a7c", "#0d5a48", "#0d5a48", "#f1fffa"],
    blue: ["#aebcf6", "#5470cc", "#2a3b86", "#2a3b86", "#f5f7ff"],
  };
  const GHOST = {                                      // fill, stroke
    red: ["rgba(196,65,47,0.14)", "#a8331f"], yellow: ["rgba(224,168,58,0.16)", "#b27a14"],
    green: ["rgba(31,154,124,0.15)", "#13755e"], blue: ["rgba(84,112,204,0.15)", "#3d55a8"],
  };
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
    for (const c of COLORS) mkGrad(`lacquer-${c}`, ...LACQUER[c].slice(0, 3));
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
    const active = new Set(SEAT_COLORS[nPlayers()]);
    for (const c of COLORS) {
      const [x, y] = YARD_ORIGIN[c];
      if (active.has(c)) yard(x, y, `var(--${c}-zone)`, `var(--${c}-soft)`, true);
      else yard(x, y, "var(--idle)", null, false);
    }

    const special = new Map();
    for (const c of COLORS) {
      const zone = active.has(c) ? `var(--${c}-zone)` : "var(--idle)";
      for (const h of HOME[c].slice(0, 5)) special.set(`${h[0]},${h[1]}`, zone);
      if (active.has(c)) special.set(PATHS[c][0].join(","), zone);
    }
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
    // two players keep the original safe squares; with more, the four starts and four stars
    const safe = nPlayers() === 2 ? board.safe : [...L.SAFE_CELLS].map((i) => LOOP[i]);
    for (const c of safe) {
      const [cx, cy] = centerOf(c);
      const key = `${c[0]},${c[1]}`;
      star(cx, cy, special.has(key) && !special.get(key).includes("idle"));
    }

    const tri = { red: "6,9 9,9 7.5,7.5", yellow: "6,6 9,6 7.5,7.5", green: "6,6 6,9 7.5,7.5", blue: "9,6 9,9 7.5,7.5" };
    for (const c of COLORS) el("polygon", { points: tri[c], fill: active.has(c) ? `var(--${c}-zone)` : "var(--idle)" }, svg);
    el("rect", { x: 6, y: 6, width: 3, height: 3, fill: "none", stroke: "var(--ink)", "stroke-width": 0.03 }, svg);

    els.ghosts = el("g", {}, svg);
    els.pieces = el("g", {}, svg);
    els.pieceNodes = [];
    for (const seat of seatList()) {
      const color = colorOf(seat);
      els.pieceNodes.push([]);
      for (let i = 0; i < 4; i++) {
        const g = el("g", { class: "piece", "data-player": seat, "data-piece": i }, els.pieces);
        const body = el("g", { filter: "url(#piece-shadow)" }, g);
        el("circle", { r: 0.34, fill: `url(#lacquer-${color})` }, body);
        el("circle", { r: 0.34, fill: "none", stroke: LACQUER[color][3], "stroke-width": 0.03, "stroke-opacity": 0.6 }, body);
        el("circle", { r: 0.17, fill: "none", stroke: "rgba(255,255,255,0.35)", "stroke-width": 0.035 }, body);
        el("ellipse", { cx: -0.1, cy: -0.13, rx: 0.12, ry: 0.07, fill: "rgba(255,255,255,0.45)" }, body);
        const num = el("text", {
          class: "piece-num", x: 0, y: 0.002, "text-anchor": "middle", "dominant-baseline": "central",
          fill: LACQUER[color][4],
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
    const c = colorOf(seat);
    return centerOf(pos === -1 ? YARDS[c][piece] : PATHS[c][pos]);
  }

  function layoutPieces(overrides = {}) {
    const groups = new Map();
    for (const seat of seatList()) {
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
      // up to 4 share a square in a 2x2; more (several colours on the finish) in a 3x3
      const grid = (k, d) => [...Array(k * k).keys()].map((j) => [((j % k) - (k - 1) / 2) * d, (Math.floor(j / k) - (k - 1) / 2) * d]);
      const offs = n === 1 ? [[0, 0]] : n === 2 ? [[-0.17, 0], [0.17, 0]] : n <= 4 ? grid(2, 0.34) : grid(Math.ceil(Math.sqrt(n)), 0.28);
      const s = n === 1 ? 1 : n <= 4 ? 0.68 : 0.5;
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
        fill: GHOST[colorOf(it.seat)][0],
        stroke: GHOST[colorOf(it.seat)][1],
        "stroke-width": 0.03 + 0.05 * w, opacity: 0.35 + 0.65 * w,
      }, els.ghosts);
    }
  }

  async function animateMove(ev) {
    const key = `${ev.player}:${ev.piece}`;
    const steps = [];
    if (ev.from === -1) steps.push(0);
    else for (let p = ev.from + 1; p <= ev.to; p++) steps.push(p);
    const capturedKey = ev.captured ? `${ev.captured.player}:${ev.captured.piece}` : null;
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
    d.className = "die";
    d.style.setProperty("--seat", LINE[colorOf(seat)]);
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
    const s = sessionFor(), c = colorOf(seat);
    const counts = s.dice[c] || (s.dice[c] = zero());
    for (const v of values) counts[v - 1] += 1;
    renderSession();
  }

  // ----------------------------------------------------------------- status
  function setStatus(title, sub = "") {
    $("status-title").textContent = title;
    $("status-sub").textContent = sub;
    $("players").querySelectorAll(".player").forEach((n, seat) => n.classList.toggle("active", !!game && !game.done && game.turn === seat));
  }

  function setPrimary(enabled, label) {
    $("roll").disabled = !enabled;
    $("roll-label").textContent = label;
  }

  const POS_NAME = (p) => (p === 56 ? "home" : p >= 51 ? `home column ${p - 50}` : `square ${p}`);

  function describe(ev) {
    let s = ev.from === -1 ? `piece ${ev.piece + 1} enters` : `piece ${ev.piece + 1} to ${POS_NAME(ev.to)}`;
    if (ev.captured) s += nPlayers() > 2 ? `, captures ${colorOf(ev.captured.player)}` : ", captures";
    if (ev.win) s += ", wins";
    return s;
  }

  function log(seat, die, text, decisionIndex = null) {
    const li = document.createElement("li");
    li.style.setProperty("--seat", LINE[colorOf(seat)]);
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
    const s = sessionFor();
    const body = $("session-body");
    body.innerHTML = "";
    const rolled = [];
    for (const seat of seatList()) {
      const color = colorOf(seat);
      const c = s.dice[color] || zero();
      const n = c.reduce((a, b) => a + b, 0);
      rolled.push(n);
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><span class="dot" style="background:${LINE[color]}"></span><span></span></td>` +
        `<td class="num">${s.wins[color] || 0}</td>` +
        `<td class="num"${n ? ` title="${n} dice rolled"` : ""}>${n ? (c.reduce((t, x, i) => t + x * (i + 1), 0) / n).toFixed(2) : "–"}</td>` +
        `<td class="num">${n ? `${((100 * c[5]) / n).toFixed(1)}%` : "–"}</td>`;
      tr.firstChild.lastChild.textContent = shortName(seat);
      body.appendChild(tr);
    }
    const total = rolled.reduce((a, b) => a + b, 0);
    const dice = (n) => `${n} ${n === 1 ? "die" : "dice"}`;
    const parts = seatList().map((seat, i) => {
      const who = isHuman(seat) ? "you" : duel() ? "the agent" : NAME[colorOf(seat)].toLowerCase();
      return i === 0 ? `${who} ${isHuman(seat) ? "have" : "has"} rolled ${dice(rolled[i])}` : `${who} ${rolled[i]}`;
    });
    $("dice-note").textContent = (total ? `This game: ${parts.join(", ")}. Small samples swing a lot. ` : "") +
      "Every side rolls the same fair die, from the browser's cryptographic generator. A fair die averages 3.5 with 16.7% sixes";
  }

  // ---------------------------------------------------------- agent panel
  const decisions = [];
  let viewing = null;

  function estimateOf(thought) {
    if (thought.kind === "policy") {
      // the critic was trained with 0.5 x race-lead shaping, so its outcome estimate is V + 0.5 * lead
      const lead = L.raceLead(L.viewOf(game));
      const e = thought.value + 0.5 * lead;
      if (thought.seated) {
        // trained on +1 for a win and -1/(N-1) for a loss: P(win) = (E (N-1) + 1) / N
        const n = nPlayers();
        return Math.min(1, Math.max(0, (e * (n - 1) + 1) / n));
      }
      return (Math.min(1, Math.max(-1, e)) + 1) / 2;
    }
    return thought.chosen.winChance;
  }
  /** true when every learned agent at the table gives real N-player winning chances */
  const calibrated = () => nPlayers() === 2 || agentSeats().every((s) => seats[s].agent.seated);

  function recordDecision(seat, thought) {
    const n = decisions.filter((d) => d.seat === seat).length + 1;
    decisions.push({
      seat, n, kind: thought.kind,
      candidates: thought.candidates.map((c) => ({ ...c })), chosen: thought.chosen.a,
      estimate: estimateOf(thought), captured: thought.chosen.captured,
      attention: thought.seated && nPlayers() > 2 ? thought.attention.map((w, k) => ({ seat: (seat + 1 + k) % nPlayers(), w })) : null,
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
    const who = duel() ? "" : `${NAME[colorOf(d.seat)]} · `;
    $("decision-label").textContent = `${who}${past ? `move ${d.n} of ${total}` : `latest, move ${d.n}`} · ${groups.size} option${groups.size > 1 ? "s" : ""}`;
    $("decision-latest").hidden = !past;
    const cands = [...groups.values()].sort((a, b) => b.score - a.score);
    const shown = cands.slice(0, 6);
    const names = (ps) => (ps.length === 1 ? `Piece ${ps[0]}` : `Piece ${ps.slice(0, -1).join(", ")} or ${ps[ps.length - 1]}`);
    for (const c of shown) {
      const li = document.createElement("li");
      li.className = "cand" + (c.chosen ? " chosen" : "");
      li.style.setProperty("--seat", LINE[colorOf(d.seat)]);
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
    const whose = duel() ? "Its" : `${NAME[colorOf(d.seat)]}'s`;
    const real = nPlayers() === 2 || seats[d.seat].agent.seated;
    $("estimate-label").textContent = real
      ? `${whose} winning chance, by its own estimate`
      : `${whose} 2-player estimate, averaged over rivals`;
    $("estimate-bar").style.background = LINE[colorOf(d.seat)];
    showEstimate(d.estimate);
    renderAttention(d.attention);
  }

  /** Which rivals the multiplayer network weighs most when judging its position (learned attention). */
  function renderAttention(att) {
    const box = $("attention");
    box.innerHTML = "";
    box.hidden = !att;
    if (!att) return;
    const label = document.createElement("span");
    label.className = "attention-label";
    label.textContent = "Watching";
    box.appendChild(label);
    for (const a of [...att].sort((x, y) => y.w - x.w)) {
      const span = document.createElement("span");
      span.innerHTML = `<span class="dot" style="background:${LINE[colorOf(a.seat)]}"></span>`;
      span.append(`${isHuman(a.seat) ? "you" : NAME[colorOf(a.seat)].toLowerCase()} ${Math.round(a.w * 100)}%`);
      box.appendChild(span);
    }
  }

  function showEstimate(p) {
    if (p == null) { $("estimate").textContent = "–"; $("estimate-bar").style.width = "0"; return; }
    $("estimate").textContent = `${Math.round(p * 100)}%`;
    $("estimate-bar").style.width = `${(p * 100).toFixed(1)}%`;
  }

  function agentSeats() { return seatList().filter((s) => seats[s] && !seats[s].human && seats[s].model.kind !== "heuristic" && seats[s].model.kind !== "random"); }

  function renderLegend() {
    const box = $("chart-legend");
    box.innerHTML = "";
    const list = agentSeats();
    if (list.length < 2) return;                     // a single series is named by the title
    for (const s of list) {
      const span = document.createElement("span");
      span.innerHTML = `<span class="dot" style="background:${LINE[colorOf(s)]}"></span>`;
      span.append(NAME[colorOf(s)]);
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
    const fair = calibrated() ? 1 / nPlayers() : 0.5;     // dashed line: a fair share
    for (const [p, cls] of [[0, "grid"], [fair, "mid"], [1, "grid"]]) {
      el("line", { class: cls, x1: padL, x2: W - padR, y1: y(p), y2: y(p) }, svg);
      const t = el("text", { class: "axis", x: padL - 6, y: y(p) + 4, "text-anchor": "end" }, svg);
      t.textContent = `${Math.round(p * 100)}%`;
    }
    const tl = el("text", { class: "axis", x: W - padR, y: H - 2, "text-anchor": "end" }, svg);
    tl.textContent = N ? `${N} decision${N === 1 ? "" : "s"}` : "";
    if (!N) return;
    const pts = decisions.map((d, i) => [x(i), y(d.estimate)]);
    const series = seatList().map((s) => decisions.map((d, i) => (d.seat === s ? i : -1)).filter((i) => i >= 0));
    const single = series.filter((s) => s.length).length === 1;
    series.forEach((idx, s) => {
      if (idx.length > 1) {
        if (single) el("path", { class: "area", d: `M${pts[idx[0]][0]},${y(0)} ` + idx.map((i) => `L${pts[i][0]},${pts[i][1]}`).join(" ") + ` L${pts[idx[idx.length - 1]][0]},${y(0)} Z` }, svg);
        el("path", { class: "line", stroke: LINE[colorOf(s)], d: "M" + idx.map((i) => `${pts[i][0]},${pts[i][1]}`).join(" L") }, svg);
      }
    });
    const sel = viewing != null ? viewing : N - 1;
    decisions.forEach((d, i) => {
      if (d.captured || i === sel) {
        const capture = d.captured && i !== sel;
        el("circle", { class: "pt" + (capture ? " capture" : ""), cx: pts[i][0], cy: pts[i][1], r: i === sel ? 4.5 : 3.5,
          fill: capture ? "var(--surface-1)" : LINE[colorOf(d.seat)], stroke: capture ? LINE[colorOf(d.seat)] : "var(--surface-1)" }, svg);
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
        tip.textContent = `${duel() ? "" : NAME[colorOf(d.seat)] + " · "}move ${d.n} · ${Math.round(d.estimate * 100)}%${d.captured ? " · capture" : ""}`;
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
      parts.push(`${duel() ? "The agent" : NAME[colorOf(s)]} ended at ${Math.round(est[est.length - 1] * 100)}%, ` +
        `highest ${Math.round(est[hi] * 100)}% at move ${hi + 1}, lowest ${Math.round(est[lo] * 100)}% at move ${lo + 1}`);
    }
    const caps = decisions.filter((d) => d.captured).length;
    $("chart-note").textContent = parts.join(". ") + (caps ? `. Hollow points are captures` : "") +
      (nPlayers() > 2 && !calibrated() ? ". Agents trained for two players give 2-player estimates: read them as trends" : "");
  }

  // ------------------------------------------------------- human turn flow
  function refreshHuman() {
    const humanSeat = !!(seats[RED] && seats[RED].human);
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
    const thought = ctrl.agent.kind === "policy" ? ctrl.agent.think(view, { greedy: settings.style === "greedy" }) : ctrl.agent.think(view);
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
    const s = sessionFor(), wc = colorOf(game.winner);
    s.wins[wc] = (s.wins[wc] || 0) + 1;
    renderSession();
    const title = isHuman(game.winner) ? "You won" : `${longName(game.winner)} won`;
    const w = (seat) => s.wins[colorOf(seat)] || 0;
    setStatus(title, nPlayers() === 2
      ? `${shortName(0)} ${w(0)} – ${w(1)} ${shortName(1)} this session`
      : `Wins this session: ${seatList().map((seat) => `${shortName(seat).toLowerCase()} ${w(seat)}`).join(", ")}`);
    chartSummary(true);
    paused = false;
    setPrimary(true, watching() ? "Watch again" : "Play again");
  }

  // ------------------------------------------------------------- primary action
  function onPrimary() {
    if (!game) return;
    if (phase === "over") return newGame();
    if (phase === "ready") {                                 // agents only: start when asked
      setPrimary(true, "Pause");
      runTurn();
      return;
    }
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
    const colors = agentColors();
    if (!colors.includes(settings.assign)) settings.assign = colors[colors.length > 1 && !watching() ? 1 : 0] || colors[0];
    $("players-title").textContent = colors.length > 1 ? "Agents" : "Opponent";
    const n = Number(settings.players);
    $("rate-meta").textContent = `vs ${n - 1} heuristic bot${n > 2 ? "s" : ""}`;
    $("rate-meta").title = `Win rate against heuristic bots in every other seat, ${n} players (fair share ${Math.round(100 / n)}%)`;
    renderAssign(colors);
    for (const m of DATA.models) {
      const b = document.createElement("button");
      b.className = "opponent";
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(m.id === picks[settings.mode][settings.assign]));
      b.innerHTML = `<span class="opponent-name"><span class="opponent-marks"></span><span class="label"></span></span>` +
        `<span class="opponent-rate">${rateOf(m, n)}</span><span class="opponent-desc"></span>`;
      b.querySelector(".label").textContent = m.name;
      b.querySelector(".opponent-desc").textContent = m.description;
      const marks = b.querySelector(".opponent-marks");
      for (const c of colors) {
        if (picks[settings.mode][c] !== m.id) continue;
        const d = document.createElement("span");
        d.className = "dot";
        d.style.background = LINE[c];
        d.title = NAME[c];
        marks.appendChild(d);
      }
      if (!marks.children.length) marks.remove();
      b.addEventListener("click", () => {
        const c = settings.assign;
        if (picks[settings.mode][c] === m.id) return;
        picks[settings.mode][c] = m.id;
        localStorage.setItem(`ludo.${settings.mode}.${c}`, m.id);
        renderOpponents();
        newGame();
      });
      box.appendChild(b);
    }
  }

  /** Win rate against heuristic bots at an n-player table, as shown next to each model. */
  function rateOf(m, n) {
    const r = m.vsHeuristic && m.vsHeuristic[n];
    return r == null ? "–" : `${(r * 100).toFixed(1)}%`;
  }

  /** The colour the opponent list assigns a model to: one button per agent colour. */
  function renderAssign(colors) {
    const box = $("assign");
    box.innerHTML = "";
    box.hidden = colors.length < 2;
    box.classList.toggle("tight", colors.length > 3);
    for (const c of colors) {
      const b = document.createElement("button");
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(c === settings.assign));
      b.innerHTML = `<span class="dot" style="background:${LINE[c]}"></span>`;
      b.append(NAME[c]);
      b.addEventListener("click", () => {
        if (settings.assign === c) return;
        settings.assign = c;
        save("assign");
        renderOpponents();
      });
      box.appendChild(b);
    }
  }

  /** Who starts: one button per colour ("You" for yours), and Random. */
  function renderStarter() {
    const box = $("starter");
    box.innerHTML = "";
    const colors = setupColors();
    if (settings.starter !== "random" && !colors.includes(settings.starter)) settings.starter = "red";
    const options = colors.map((c, seat) => [c, isHuman(seat) ? "You" : duel() ? "Agent" : NAME[c]]);
    options.push(["random", "Random"]);
    box.classList.toggle("tight", options.length > 3);
    const tight = options.length > 3;
    for (const [value, label] of options) {
      const b = document.createElement("button");
      b.setAttribute("role", "radio");
      b.setAttribute("aria-checked", String(value === settings.starter));
      if (tight && LINE[value] && label !== "You") {        // colours as dots when five options share the row
        b.innerHTML = `<span class="dot" style="background:${LINE[value]}"></span>`;
        b.setAttribute("aria-label", label);
        b.title = label;
      } else b.textContent = label;
      b.addEventListener("click", () => {
        if (settings.starter === value) return;
        settings.starter = value;
        save("starter");
        renderStarter();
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
    const many = watching() || nPlayers() > 2;
    $("insight-title").textContent = many ? "What the agents see" : "What the agent sees";
    $("chart-title").textContent = many ? "Estimates over the game" : "Its estimate over the game";
    document.title = watching() ? "Ludo RL · agents playing each other" : "Ludo RL · play against trained agents";
  }

  function renderPlayers() {
    const box = $("players");
    box.innerHTML = "";
    for (const seat of seatList()) {
      const chip = document.createElement("span");
      chip.className = "player";
      chip.innerHTML = `<span class="dot" style="background:${LINE[colorOf(seat)]}"></span><span></span>`;
      chip.lastChild.textContent = isHuman(seat) ? "You" : duel() ? nameOf(seat) : nPlayers() > 2 ? nameOf(seat) : longName(seat);
      chip.title = longName(seat);
      box.appendChild(chip);
    }
    box.classList.toggle("many", nPlayers() > 2);
  }

  async function newGame() {
    token++;
    const t = token;
    paused = false;
    const n = Number(settings.players);
    const colors = SEAT_COLORS[n];
    const start = settings.starter === "random" ? Math.floor(Math.random() * n) : Math.max(0, colors.indexOf(settings.starter));
    sessionFor().dice = {};                                   // dice statistics are per game; wins are per session
    game = new L.Game({ players: n, startTurn: start, onRoll: countDice, piecesOut: Number(settings.start) });
    drawBoard();
    applyModeLabels();
    renderOpponents();
    renderStarter();
    renderPlayers();
    setPrimary(false, watching() ? "Start" : "Roll");
    $("log").innerHTML = "";
    decisions.length = 0;
    viewing = null;
    $("decision-label").textContent = "Latest decision";
    $("decision-latest").hidden = true;
    showEstimate(null);
    renderAttention(null);
    revealed = false;
    selectedDie = null;
    seats = seatList().map((seat) => (isHuman(seat) ? { human: true } : null));
    layoutPieces();
    drawGhosts([]);
    renderDice();
    renderSession();

    // controllers
    const next = [];
    for (const seat of seatList()) {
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
    $("style-group").style.display = seats.some((s) => !s.human && s.agent.kind === "policy") ? "" : "none";
    renderLegend();
    const learned = agentSeats().length > 0;
    const many = watching() || n > 2;
    $("candidates").innerHTML = `<li class="empty">${learned ? (many ? "Each agent's options appear here on its turn" : "The agent's options appear here on its turn") : many ? "These agents have no learned preferences to show" : "This opponent has no learned preferences to show"}</li>`;
    $("chart-note").textContent = learned
      ? (n > 2 && !calibrated() ? "Agents trained for two players score each move against every rival. Click a point to see a decision" : "Fills in as the agents play. The dashed line is a fair share. Click a point to see a decision")
      : "This opponent does not estimate its chances";
    drawChart();
    if (watching()) {                                         // nothing moves until Start is pressed
      phase = "ready";
      setStatus("Ready", "Press Start to watch the agents play");
      setPrimary(true, "Start");
      return;
    }
    runTurn();
  }

  // ------------------------------------------------------------------- init
  function init() {
    bindSegmented("mode", "mode", newGame);
    bindSegmented("player-count", "players", newGame);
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
      if ((e.key === " " || e.key === "Enter") && !onControl && (phase === "human-roll" || phase === "over" || phase === "ready" || watching())) {
        e.preventDefault();
        onPrimary();
      }
      if (phase === "human-move" && /^[1-4]$/.test(e.key)) onPieceClick(Number(e.key) - 1);
    });
    newGame();
  }

  init();
})();
