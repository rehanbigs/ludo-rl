// 3 and 4 players: web/js/ludo.js against ludo_rl/multi.py (fixtures from scripts/export_multi_fixtures.py).
//   node web/tests/multi.test.js
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const web = path.resolve(__dirname, "..");
const L = require(path.join(web, "js", "ludo.js"));
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures_multi.json"), "utf8"));
for (const f of fs.readdirSync(path.join(web, "models"))) vm.runInThisContext(fs.readFileSync(path.join(web, "models", f), "utf8"));

let failures = 0;
const check = (ok, msg) => { if (!ok) { failures++; if (failures < 15) console.error("FAIL", msg); } };
if (fx.cell25 !== L.OPP_CELL25) throw new Error("cell-25 marker differs");

// 1. engine: replay every game with the recorded dice and moves
let steps = 0;
for (const g of fx.games) {
  let k = 0;
  const game = new L.Game({ players: g.players, piecesOut: g.piecesOut, rollProvider: () => g.rolls[k++].slice() });
  for (const s of g.steps) {
    let act = null;
    if (s.action) act = { di: game.roll.indexOf(s.action[0]), piece: s.action[1] };
    game.step(act);
    steps++;
    check(JSON.stringify(game.pos) === JSON.stringify(s.pos), `${g.players}p pos ${JSON.stringify(game.pos)} vs ${JSON.stringify(s.pos)}`);
    check(game.done === s.done, "done flag");
    if (!s.done) check(game.turn === s.turn, `turn ${game.turn} vs ${s.turn}`);
  }
  check(k === g.rolls.length, "every recorded roll used");
}
console.log(`engine: ${fx.games.length} games with 3 and 4 players, ${steps} steps replayed`);

// 2. views and move scores
const ppo = L.makeAgent(globalThis.LUDO_MODELS.ppo_final);
const td = globalThis.LUDO_MODELS.td_search ? L.makeAgent({ ...globalThis.LUDO_MODELS.td_search, search: false }) : null;
const seated = globalThis.LUDO_MODELS.ppo_multi ? L.makeAgent(globalThis.LUDO_MODELS.ppo_multi) : null;
let worstP = 0, worstV = 0, worstS = 0, n = 0, ns = 0;
for (const st of fx.states) {
  const game = new L.Game({ players: st.players });
  game.pos = st.pos.map((p) => p.slice());
  game.turn = st.turn;
  game.roll = st.dice.flatMap((c, v) => Array(c).fill(v + 1));
  const view = L.viewOf(game);
  check(JSON.stringify(view.opp) === JSON.stringify(st.opp), `view ${JSON.stringify(view.opp)} vs ${JSON.stringify(st.opp)}`);
  check(JSON.stringify(L.legalMoveIndices(view)) === JSON.stringify(st.moves), "legal moves");
  const s = ppo.scores(view, st.moves);
  st.moves.forEach((a, i) => {
    worstP = Math.max(worstP, Math.abs(s[i] - st.ppo[i]));
    if (td) worstV = Math.max(worstV, Math.abs(td.moveValue(view, a) - st.td[i]));
    n++;
  });
  if (seated && st.seated) {
    const ss = seated.scores(view, st.moves);
    st.moves.forEach((a, i) => { worstS = Math.max(worstS, Math.abs(ss[i] - st.seated[i])); ns++; });
    const { value, attention } = seated.assess(view);
    worstS = Math.max(worstS, Math.abs(value - st.seated_value), ...attention.map((w, k) => Math.abs(w - st.seated_attention[k])));
  }
}
if (fx.states.some((st) => st.seated)) {
  check(seated, "fixtures have ppo_multi scores but web/models/ppo_multi.js is missing");
  check(worstS < 1e-3, `ppo_multi differs: ${worstS}`);
  console.log(`ppo_multi (2-4 players): ${ns} move scores, values and attention, worst abs difference ${worstS.toExponential(2)}`);
}
check(worstP < 1e-3 && worstV < 1e-3, `scores differ: policy ${worstP}, value ${worstV}`);
console.log(`scores: ${fx.states.length} positions, ${n} moves, worst abs difference policy ${worstP.toExponential(2)}` +
  (td ? `, value ${worstV.toExponential(2)}` : " (no value model in web/models)"));
if (failures) { console.error(`${failures} failures`); process.exit(1); }
console.log("3- and 4-player parity checks passed");
