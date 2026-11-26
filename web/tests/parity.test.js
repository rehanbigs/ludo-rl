// Checks web/js/ludo.js against outputs recorded from the Python code (scripts/export_web.py).
//   node web/tests/parity.test.js
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const web = path.resolve(__dirname, "..");
const L = require(path.join(web, "js", "ludo.js"));
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "fixtures.json"), "utf8"));
for (const f of fs.readdirSync(path.join(web, "models"))) {
  vm.runInThisContext(fs.readFileSync(path.join(web, "models", f), "utf8"));
}

let failures = 0;
const check = (ok, msg) => { if (!ok) { failures++; if (failures < 15) console.error("FAIL", msg); } };
const close = (a, b, tol) => Math.abs(a - b) <= tol;

// 1. engine: replay recorded games with the same dice
let moves = 0;
for (const g of fx.games) {
  let k = 0;
  const game = new L.Game({ rollProvider: () => g.rolls[k++].slice() });
  for (const s of g.steps) {
    const act = s.action ? { di: s.action[0], piece: s.action[1] } : null;
    game.step(act);
    moves++;
    check(JSON.stringify(game.pos) === JSON.stringify(s.pos), `game pos ${JSON.stringify(game.pos)} vs ${JSON.stringify(s.pos)}`);
    check(game.done === s.done, "done flag");
    if (!s.done) check(game.turn === s.turn, "turn");
    check(JSON.stringify(game.roll.slice().sort()) === JSON.stringify(s.roll.slice().sort()), "roll");
  }
}
console.log(`engine: ${fx.games.length} games, ${moves} steps replayed`);

// 2. legal mask and encoding
fx.states.forEach((st, i) => {
  const m = L.legalMask(st.me, st.dice);
  check(m.every((x, a) => (x ? 1 : 0) === fx.mask[i][a]), `mask state ${i}`);
  const e = L.encode(st.me, st.opp, st.dice, false);
  check(e.every((x, j) => close(x, fx.encode[i][j], 1e-6)), `encode state ${i}`);
});
console.log(`encoding: ${fx.states.length} states`);

// 3. exact move results
for (const af of fx.afterstates) {
  const st = fx.states[af.k];
  const r = L.applyMove(st.me, st.opp, st.dice, af.a);
  check(JSON.stringify(r.me) === JSON.stringify(af.me) && JSON.stringify(r.opp) === JSON.stringify(af.opp) &&
        JSON.stringify(r.dice) === JSON.stringify(af.dice) && r.bonus === af.bonus, `afterstate k=${af.k} a=${af.a}`);
}
console.log(`afterstates: ${fx.afterstates.length} moves`);

// 4. networks
for (const [id, out] of Object.entries(fx.models)) {
  const agent = L.makeAgent(globalThis.LUDO_MODELS[id]);
  let worst = 0, n = 0;
  fx.states.forEach((st, i) => {
    const view = { me: st.me, opp: st.opp, dice: st.dice };
    const moves = L.legalMoveIndices(view);
    if (!moves.length) return;
    if (out.logits) {
      const s = agent.scores(view, moves);
      moves.forEach((a, j) => { worst = Math.max(worst, Math.abs(s[j] - out.logits[i][a])); n++; });
      worst = Math.max(worst, Math.abs(agent.value(view) - out.value[i]));
    } else {
      moves.forEach((a) => { worst = Math.max(worst, Math.abs(agent.moveValue(view, a) - out.move_values[i][a])); n++; });
    }
  });
  check(worst < 2e-3, `${id} worst abs diff ${worst}`);
  console.log(`${id}: ${n} move scores, worst abs difference ${worst.toExponential(2)}`);
}

if (failures) { console.error(`${failures} failures`); process.exit(1); }
console.log("all parity checks passed");
