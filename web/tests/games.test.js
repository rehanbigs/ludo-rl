// Full games for every opponent in the web player: legality, termination and thinking time.
//   node web/tests/games.test.js
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const web = path.resolve(__dirname, "..");
const L = require(path.join(web, "js", "ludo.js"));
vm.runInThisContext(fs.readFileSync(path.join(web, "data", "data.js"), "utf8"));
for (const f of fs.readdirSync(path.join(web, "models"))) vm.runInThisContext(fs.readFileSync(path.join(web, "models", f), "utf8"));

function seeded(seed) {           // small deterministic RNG (mulberry32)
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function chooser(model) {
  if (model.kind === "heuristic") { const a = new L.HeuristicAgent(); return (g, rng) => ({ act: a.thinkGame(g, rng) }); }
  if (model.kind === "random") { const a = new L.RandomAgent(); return (g, rng) => ({ act: a.thinkGame(g, rng) }); }
  const agent = L.makeAgent(globalThis.LUDO_MODELS[model.id]);
  return (g) => {
    const th = agent.think(L.viewOf(g));
    const sum = th.kind === "policy" ? th.candidates.reduce((s, c) => s + c.prob, 0) : 1;
    if (Math.abs(sum - 1) > 1e-6) throw new Error(`probabilities sum to ${sum}`);
    return { act: L.toAction(g, th.chosen.a), thought: th };
  };
}

let failed = false;
const heur = chooser({ kind: "heuristic" });
for (const model of globalThis.LUDO_DATA.models) {
  const me = chooser(model);
  const games = model.kind === "value" ? 12 : 40;
  let wins = 0, decisions = 0, thinkMs = 0, maxMs = 0, steps = 0;
  for (let k = 0; k < games; k++) {
    const rng = seeded(1000 + k);
    const g = new L.Game({ rng, startTurn: k % 2 });
    const agentSeat = 0;
    for (let s = 0; !g.done; s++) {
      if (s > 5000) throw new Error("game did not end");
      const acts = g.actions();
      if (!acts.length) { g.step(null); continue; }
      let r;
      if (g.turn === agentSeat) {
        const t0 = process.hrtime.bigint();
        r = me(g, rng);
        const ms = Number(process.hrtime.bigint() - t0) / 1e6;
        thinkMs += ms; maxMs = Math.max(maxMs, ms); decisions++;
      } else r = heur(g, rng);
      if (!acts.some((a) => a.di === r.act.di && a.piece === r.act.piece)) {
        failed = true;
        console.error(`FAIL ${model.id}: illegal move`, r.act);
        break;
      }
      g.step(r.act);
      steps++;
    }
    if (g.winner === agentSeat) wins++;
  }
  console.log(`${model.name.padEnd(20)} ${games} games vs heuristic: won ${wins} | ` +
    `${decisions} decisions, ${(thinkMs / Math.max(decisions, 1)).toFixed(2)} ms average, ${maxMs.toFixed(1)} ms slowest`);
}

// 3 and 4 players: every opponent, all four pieces each, captures across colours
for (const players of [3, 4]) {
  for (const model of globalThis.LUDO_DATA.models) {
    const me = chooser(model);
    const games = model.kind === "value" ? 4 : 12;
    let wins = 0, caps = 0, thinkMs = 0, decisions = 0;
    for (let k = 0; k < games; k++) {
      const rng = seeded(5000 + 97 * players + k);
      const g = new L.Game({ players, rng, startTurn: k % players, piecesOut: k % 3 === 2 ? 1 : 0 });
      for (let s = 0; !g.done; s++) {
        if (s > 20000) throw new Error("game did not end");
        const acts = g.actions();
        if (!acts.length) { g.step(null); continue; }
        let r;
        if (g.turn === 0) {
          const t0 = process.hrtime.bigint();
          r = me(g, rng);
          thinkMs += Number(process.hrtime.bigint() - t0) / 1e6; decisions++;
        } else r = heur(g, rng);
        if (!acts.some((a) => a.di === r.act.di && a.piece === r.act.piece)) {
          failed = true;
          console.error(`FAIL ${players}p ${model.id}: illegal move`, r.act);
          break;
        }
        const ev = g.step(r.act);
        if (ev.captured) {
          caps++;
          if (ev.captured.player === ev.player || g.pos[ev.captured.player][ev.captured.piece] !== -1) { failed = true; console.error("bad capture", ev); }
        }
      }
      if (g.winner === 0) wins++;
      if (!g.pos[g.winner].every((p) => p === 56)) { failed = true; console.error("winner not home"); }
    }
    console.log(`${players} players  ${model.name.padEnd(20)} ${games} games vs heuristics: won ${wins}, ` +
      `${(caps / games).toFixed(1)} captures/game, ${(thinkMs / Math.max(decisions, 1)).toFixed(2)} ms per decision`);
  }
}
if (failed) process.exit(1);
console.log("all games finished with legal moves only");
