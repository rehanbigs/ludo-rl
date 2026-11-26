/* Ludo RL in the browser: rules, encoding, networks and agents.
 * A port of ludo_rl/game.py, ludo_rl/afterstate.py, ludo_rl/search.py and the heuristic bot,
 * checked against the Python code by web/tests/parity.test.js.
 * Plain script: attaches to globalThis.LudoRL, and to module.exports under Node. */
(function (root) {
  "use strict";

  const DESTINATION = 56;
  const SAFE = new Set([0, 8, 13, 21, 25, 26, 34, 39, 47, 51, 52, 53, 54, 55, 56]);

  // ------------------------------------------------------------------ dice
  /** A fair die from the platform's cryptographic generator. Rejection sampling keeps every
   *  face at exactly 1/6 (252 = 42 x 6, so values 252-255 are redrawn). Nothing else in the
   *  program, the agents included, can see or influence it. */
  function fairDie() {
    const c = root.crypto;
    if (c && c.getRandomValues) {
      const b = new Uint8Array(1);
      do c.getRandomValues(b); while (b[0] >= 252);
      return 1 + (b[0] % 6);
    }
    return 1 + Math.floor(Math.random() * 6);
  }

  // ------------------------------------------------------------------ rules
  function convertToOpponent(pos) {
    if (pos <= -1 || pos > 50 || pos === 25) return -2;
    return pos <= 24 ? pos + 26 : pos - 26;
  }

  class Game {
    /** @param {object} opts { rng, startTurn, rollProvider, onRoll, piecesOut }
     *  rng: optional seeded generator for tests; by default dice come from fairDie().
     *  onRoll(player, dice, forfeited): called for every roll, for dice statistics. */
    constructor(opts = {}) {
      this.die = opts.rng ? () => 1 + Math.floor(opts.rng() * 6) : fairDie;
      this.rollProvider = opts.rollProvider || null;
      this.onRoll = opts.onRoll || null;
      // piecesOut: how many pieces each player starts with on its start square (0 = standard game)
      const out = Math.max(0, Math.min(4, opts.piecesOut || 0));
      this.pos = [0, 1].map(() => [0, 1, 2, 3].map((i) => (i < out ? 0 : -1)));
      this.turn = opts.startTurn || 0;
      this.done = false;
      this.winner = -1;
      this.roll = this.rollDice();
    }

    rollDice() {
      if (this.rollProvider) return this.rollProvider();
      const r = [];
      for (let i = 0; i < 3; i++) {
        const v = this.die();
        r.push(v);
        if (v !== 6) break;
        if (r.length === 3) {                       // three sixes: the turn is lost
          if (this.onRoll) this.onRoll(this.turn, r, true);
          return [];
        }
      }
      if (this.onRoll) this.onRoll(this.turn, r, false);
      return r;
    }

    static validMove(pos, die) {
      if (pos === -1) return die === 6;
      return pos + die <= DESTINATION;
    }

    /** Legal actions in engine order: for each pending die, for each piece. */
    actions() {
      if (this.done) return [];
      const mine = this.pos[this.turn];
      const out = [];
      this.roll.forEach((die, di) => {
        mine.forEach((p, piece) => {
          if (Game.validMove(p, die)) out.push({ di, piece, die, from: p, to: p === -1 ? 0 : p + die });
        });
      });
      return out;
    }

    /** Apply an action ({di, piece}) or pass (null when no legal move). Returns what happened. */
    step(action) {
      if (this.done) return { type: "over" };
      const legal = this.actions();
      if (action == null) {
        if (legal.length) throw new Error("a legal move exists; pass is not allowed");
        const player = this.turn;
        this.changeTurn();
        return { type: "pass", player };
      }
      if (!legal.some((a) => a.di === action.di && a.piece === action.piece)) throw new Error("illegal move");

      const me = this.turn;
      const die = this.roll.splice(action.di, 1)[0];
      const from = this.pos[me][action.piece];
      const to = from === -1 ? 0 : from + die;
      this.pos[me][action.piece] = to;
      const ev = { type: "move", player: me, piece: action.piece, die, from, to, captured: null, bonus: false, win: false };

      const q = convertToOpponent(to);
      const opp = this.pos[1 - me];
      for (let i = 0; i < 4; i++) {
        if (opp[i] === q && !SAFE.has(opp[i])) {
          ev.captured = { piece: i, from: opp[i] };
          opp[i] = -1;
          break;
        }
      }
      if (ev.captured) {
        ev.bonus = true;
        this.roll = this.roll.concat(this.rollDice());
        return ev;
      }
      if (this.pos[me].every((p) => p === DESTINATION)) {
        this.done = true;
        this.winner = me;
        ev.win = true;
        return ev;
      }
      if (to === DESTINATION) {
        ev.bonus = true;
        this.roll = this.roll.concat(this.rollDice());
        return ev;
      }
      if (this.roll.length === 0) this.changeTurn();
      return ev;
    }

    changeTurn() {
      this.turn = 1 - this.turn;
      this.roll = this.rollDice();
    }

    diceCounts() {
      const d = [0, 0, 0, 0, 0, 0];
      for (const r of this.roll) d[r - 1] += 1;
      return d;
    }

    clone() {
      const g = Object.create(Game.prototype);
      Object.assign(g, this, { pos: [this.pos[0].slice(), this.pos[1].slice()], roll: this.roll.slice() });
      return g;
    }
  }

  // ------------------------------------------------------------- encoding
  const ENC_DIM = 58 + 59 + 6 + 1 + 2;

  function encode(me, opp, dice, bonus, out, off = 0) {
    out = out || new Float32Array(ENC_DIM);
    for (let i = 0; i < ENC_DIM; i++) out[off + i] = 0;
    for (const p of me) out[off + Math.min(Math.max(p + 1, 0), 57)] += 0.5;
    for (const p of opp) {
      let b;
      if (p < 0) b = 0;
      else if (p <= 50) b = 1 + ((p + 26) % 52);
      else if (p <= 55) b = 53 + (p - 51);
      else b = 58;
      out[off + 58 + b] += 0.5;
    }
    for (let v = 0; v < 6; v++) out[off + 117 + v] = dice[v] * 0.5;
    out[off + 123] = bonus ? 1 : 0;
    let sm = 0, so = 0;
    for (let i = 0; i < 4; i++) { sm += me[i] + 1; so += opp[i] + 1; }
    out[off + 124] = sm / 228;
    out[off + 125] = so / 228;
    return out;
  }

  /** Exact result of move index a = (die - 1) * 4 + piece. */
  function applyMove(me, opp, dice, a) {
    const v = Math.floor(a / 4) + 1, p = a % 4;
    const old = me[p];
    const nw = Math.min(old === -1 ? 0 : old + v, 56);
    const me2 = me.slice();
    me2[p] = nw;
    const q = nw <= 24 ? nw + 26 : nw - 26;
    const hittable = nw >= 0 && nw <= 50 && nw !== 25 && !SAFE.has(Math.min(Math.max(q, 0), 56));
    const opp2 = opp.slice();
    let captured = false;
    if (hittable) {
      for (let i = 0; i < 4; i++) {
        if (opp2[i] === q) { opp2[i] = -1; captured = true; break; }
      }
    }
    const dice2 = dice.slice();
    dice2[v - 1] = Math.max(dice2[v - 1] - 1, 0);
    const won = me2.every((x) => x === 56);
    const bonus = captured || (!won && nw === 56);
    return { me: me2, opp: opp2, dice: dice2, bonus, captured, won };
  }

  function legalMask(me, dice) {
    const m = new Array(24).fill(false);
    for (let v = 1; v <= 6; v++) {
      if (dice[v - 1] <= 0) continue;
      for (let p = 0; p < 4; p++) {
        const x = me[p];
        if ((x === -1 && v === 6) || (x >= 0 && x + v <= 56)) m[(v - 1) * 4 + p] = true;
      }
    }
    return m;
  }

  // -------------------------------------------------------------- networks
  function decode(t) {
    const bin = typeof atob === "function" ? atob(t.data) : Buffer.from(t.data, "base64").toString("binary");
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return { shape: t.shape, data: new Float32Array(bytes.buffer) };
  }

  class MLP {
    constructor(packed) {
      this.layers = packed.map((l) => ({
        w: decode(l.w), b: decode(l.b),
        ln_w: l.ln_w ? decode(l.ln_w) : null, ln_b: l.ln_b ? decode(l.ln_b) : null,
      }));
    }

    /** x: Float32Array of length in_dim -> Float32Array of out_dim */
    forward(x) {
      let h = x;
      for (const l of this.layers) {
        const [out, inp] = l.w.shape;
        const W = l.w.data, B = l.b.data;
        const y = new Float32Array(out);
        for (let o = 0; o < out; o++) {
          let s = B[o];
          const row = o * inp;
          for (let i = 0; i < inp; i++) s += W[row + i] * h[i];
          y[o] = s;
        }
        if (l.ln_w) {
          let mean = 0;
          for (let i = 0; i < out; i++) mean += y[i];
          mean /= out;
          let v = 0;
          for (let i = 0; i < out; i++) v += (y[i] - mean) * (y[i] - mean);
          const inv = 1 / Math.sqrt(v / out + 1e-5);
          const g = l.ln_w.data, bb = l.ln_b.data;
          for (let i = 0; i < out; i++) {
            const z = (y[i] - mean) * inv * g[i] + bb[i];
            y[i] = z / (1 + Math.exp(-z)); // SiLU
          }
        }
        h = y;
      }
      return h;
    }
  }

  // ---------------------------------------------------------------- agents
  const ROLL_OUTCOMES = (() => {
    const outs = [];
    for (let v = 1; v <= 5; v++) { const d = [0, 0, 0, 0, 0, 0]; d[v - 1] = 1; outs.push([d, 1 / 6]); }
    for (let v = 1; v <= 5; v++) { const d = [0, 0, 0, 0, 0, 0]; d[5] = 1; d[v - 1] = 1; outs.push([d, 1 / 36]); }
    for (let v = 1; v <= 5; v++) { const d = [0, 0, 0, 0, 0, 0]; d[5] = 2; d[v - 1] = 1; outs.push([d, 1 / 216]); }
    outs.push([[0, 0, 0, 0, 0, 0], 1 / 216]);
    return outs;
  })();

  function viewOf(game) {
    const t = game.turn;
    return { me: game.pos[t].slice(), opp: game.pos[1 - t].slice(), dice: game.diceCounts() };
  }

  /** Engine action for move index a, using the first pending die with that value. */
  function toAction(game, a) {
    const v = Math.floor(a / 4) + 1, piece = a % 4;
    const di = game.roll.indexOf(v);
    return { di, piece };
  }

  function legalMoveIndices(view) {
    const m = legalMask(view.me, view.dice);
    const out = [];
    m.forEach((ok, a) => ok && out.push(a));
    return out;
  }

  function moveInfo(view, a) {
    const v = Math.floor(a / 4) + 1, piece = a % 4;
    const from = view.me[piece];
    const r = applyMove(view.me, view.opp, view.dice, a);
    return { a, die: v, piece, from, to: r.me[piece], captured: r.captured, bonus: r.bonus, won: r.won };
  }

  class PolicyAgent {
    constructor(model) {
      this.actor = new MLP(model.actor);
      this.critic = new MLP(model.critic);
      this.kind = "policy";
    }

    scores(view, moves) {
      const enc = new Float32Array(ENC_DIM);
      return moves.map((a) => {
        const r = applyMove(view.me, view.opp, view.dice, a);
        return this.actor.forward(encode(r.me, r.opp, r.dice, r.bonus, enc))[0];
      });
    }

    value(view) {
      return this.critic.forward(encode(view.me, view.opp, view.dice, false))[0];
    }

    /** Returns candidates with probabilities and the chosen move index. */
    think(view, { greedy = true, rng = Math.random } = {}) {
      const moves = legalMoveIndices(view);
      const s = this.scores(view, moves);
      const mx = Math.max(...s);
      const ex = s.map((x) => Math.exp(x - mx));
      const z = ex.reduce((a, b) => a + b, 0);
      const cands = moves.map((a, i) => ({ ...moveInfo(view, a), score: s[i], prob: ex[i] / z }));
      let chosen;
      if (greedy) chosen = cands.reduce((b, c) => (c.score > b.score ? c : b));
      else {
        let u = rng(), acc = 0;
        chosen = cands[cands.length - 1];
        for (const c of cands) { acc += c.prob; if (u <= acc) { chosen = c; break; } }
      }
      return { kind: "policy", candidates: cands, chosen, value: this.value(view) };
    }
  }

  class ValueAgent {
    constructor(model) {
      this.net = new MLP(model.value);
      this.search = !!model.search;
      this.kind = "value";
    }

    v(me, opp, dice, bonus) {
      return Math.tanh(this.net.forward(encode(me, opp, dice, bonus))[0]);
    }

    /** best move value for the mover, or null when no legal move */
    bestReply(me, opp, dice) {
      let best = null;
      for (let a = 0; a < 24; a++) {
        if (!legalMask(me, dice)[a]) continue;
        const r = applyMove(me, opp, dice, a);
        const val = r.won ? 1 : this.v(r.me, r.opp, r.dice, r.bonus);
        if (best === null || val > best) best = val;
      }
      return best;
    }

    moveValue(view, a) {
      const r = applyMove(view.me, view.opp, view.dice, a);
      if (r.won) return 1;
      const own = this.v(r.me, r.opp, r.dice, r.bonus);
      if (!this.search) return own;
      if (r.bonus) {
        let s = 0;
        for (const [add, p] of ROLL_OUTCOMES) {
          const d = r.dice.map((x, i) => x + add[i]);
          const b = this.bestReply(r.me, r.opp, d);
          s += p * (b === null ? own : b);
        }
        return s;
      }
      if (legalMask(r.me, r.dice).some(Boolean)) return this.bestReply(r.me, r.opp, r.dice);
      let s = 0;
      for (const [add, p] of ROLL_OUTCOMES) {
        const b = this.bestReply(r.opp, r.me, add);
        s += p * (b === null ? own : -b);
      }
      return s;
    }

    think(view) {
      const moves = legalMoveIndices(view);
      const cands = moves.map((a) => {
        const v = this.moveValue(view, a);
        return { ...moveInfo(view, a), score: v, winChance: (v + 1) / 2 };
      });
      const chosen = cands.reduce((b, c) => (c.score > b.score ? c : b));
      return { kind: "value", candidates: cands, chosen };
    }
  }

  /** The original heuristic bot (policies.HeuristicPolicy): scores every move with the first die. */
  class HeuristicAgent {
    constructor() { this.kind = "heuristic"; }
    thinkGame(game, rng = Math.random) {
      const acts = game.actions();
      const mine = game.pos[game.turn], theirs = game.pos[1 - game.turn];
      const dice = game.roll.length ? game.roll[0] : 0;
      const oppLocs = theirs.filter((p) => p !== -1 && p <= 50).map((p) => (p <= 24 ? p + 26 : p - 26));
      let best = -99999, bestA = acts[0];
      for (const a of acts) {
        const cur = mine[a.piece];
        let s = 0;
        if (cur === -1) s += 60;
        else {
          const t = cur + dice;
          if (t === DESTINATION) s += 200;
          if (oppLocs.includes(t) && !SAFE.has(t)) s += 150;
          if (SAFE.has(t) && !SAFE.has(cur)) s += 50;
          s += t * 0.5;
          if (SAFE.has(cur) && !SAFE.has(t)) s -= 30;
          if (oppLocs.some((op) => t - op > 0 && t - op <= 6)) s -= 20;
        }
        s += rng() * 2;
        if (s > best) { best = s; bestA = a; }
      }
      return bestA;
    }
  }

  class RandomAgent {
    constructor() { this.kind = "random"; }
    thinkGame(game, rng = Math.random) {
      const acts = game.actions();
      return acts[Math.floor(rng() * acts.length)];
    }
  }

  function makeAgent(model) {
    if (model.kind === "policy") return new PolicyAgent(model);
    if (model.kind === "value") return new ValueAgent(model);
    throw new Error("unknown model kind " + model.kind);
  }

  const api = {
    DESTINATION, SAFE, Game, fairDie, ENC_DIM, encode, applyMove, legalMask, MLP, PolicyAgent, ValueAgent,
    HeuristicAgent, RandomAgent, makeAgent, viewOf, toAction, legalMoveIndices, moveInfo, ROLL_OUTCOMES,
  };
  root.LudoRL = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
