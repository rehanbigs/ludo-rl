// Dice fairness: the die itself, and the dice each side actually gets in real games.
//   node web/tests/dice.test.js
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const web = path.resolve(__dirname, "..");
const L = require(path.join(web, "js", "ludo.js"));
for (const f of ["ppo_final.js"]) vm.runInThisContext(fs.readFileSync(path.join(web, "models", f), "utf8"));

const CRIT_5DF = 11.07;   // chi-square, 5 degrees of freedom, p = 0.05
const chi2 = (counts) => {
  const n = counts.reduce((a, b) => a + b, 0);
  return counts.reduce((s, c) => s + (c - n / 6) ** 2 / (n / 6), 0);
};
const fmt = (c) => {
  const n = c.reduce((a, b) => a + b, 0);
  const mean = c.reduce((s, x, i) => s + x * (i + 1), 0) / n;
  return `${String(n).padStart(7)} dice | faces ${c.map((x) => (100 * x / n).toFixed(1).padStart(4) + "%").join(" ")} | mean ${mean.toFixed(3)} | chi2 ${chi2(c).toFixed(2)}`;
};
let failed = false;

// 1. the die
const faces = [0, 0, 0, 0, 0, 0];
for (let i = 0; i < 600000; i++) faces[L.fairDie() - 1]++;
console.log("die alone        " + fmt(faces));
if (chi2(faces) > CRIT_5DF * 2) { failed = true; console.error("FAIL: die is not uniform"); }

// 2. dice per side in real games: PPO final against the heuristic bot (standing in for a person)
const agent = L.makeAgent(globalThis.LUDO_MODELS.ppo_final);
const heur = new L.HeuristicAgent();
const bySide = { agent: [0, 0, 0, 0, 0, 0], other: [0, 0, 0, 0, 0, 0] };
const byResult = { winner: [0, 0, 0, 0, 0, 0], loser: [0, 0, 0, 0, 0, 0] };
let agentWins = 0;
const GAMES = 400;
for (let k = 0; k < GAMES; k++) {
  const agentSeat = k % 2;
  const perSeat = [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]];
  const g = new L.Game({ startTurn: k % 3 === 0 ? 1 : 0, onRoll: (seat, dice) => dice.forEach((v) => perSeat[seat][v - 1]++) });
  while (!g.done) {
    const acts = g.actions();
    if (!acts.length) { g.step(null); continue; }
    if (g.turn === agentSeat) g.step(L.toAction(g, agent.think(L.viewOf(g)).chosen.a));
    else g.step(heur.thinkGame(g));
  }
  if (g.winner === agentSeat) agentWins++;
  perSeat[agentSeat].forEach((x, i) => (bySide.agent[i] += x));
  perSeat[1 - agentSeat].forEach((x, i) => (bySide.other[i] += x));
  perSeat[g.winner].forEach((x, i) => (byResult.winner[i] += x));
  perSeat[1 - g.winner].forEach((x, i) => (byResult.loser[i] += x));
}
console.log(`\n${GAMES} games, PPO final vs heuristic bot; the agent won ${agentWins} (${(100 * agentWins / GAMES).toFixed(1)}%)`);
console.log("agent's dice     " + fmt(bySide.agent));
console.log("opponent's dice  " + fmt(bySide.other));
// 2 x 6 contingency test: do the two sides get differently distributed dice?
const tot = bySide.agent.map((a, i) => a + bySide.other[i]);
const nA = bySide.agent.reduce((a, b) => a + b, 0), nO = bySide.other.reduce((a, b) => a + b, 0), N = nA + nO;
let x2 = 0;
for (let i = 0; i < 6; i++) {
  const eA = (tot[i] * nA) / N, eO = (tot[i] * nO) / N;
  x2 += (bySide.agent[i] - eA) ** 2 / eA + (bySide.other[i] - eO) ** 2 / eO;
}
console.log(`same distribution for both sides? chi2 ${x2.toFixed(2)} (5 df, ${x2 < CRIT_5DF ? "no detectable difference" : "DIFFERENT"})`);
if (x2 > CRIT_5DF * 2 || chi2(bySide.agent) > CRIT_5DF * 2) { failed = true; console.error("FAIL: dice differ between sides"); }
console.log("\nsplit by result instead of by side:");
console.log("winners' dice    " + fmt(byResult.winner));
console.log("losers' dice     " + fmt(byResult.loser));
if (failed) process.exit(1);
console.log("\ndice are fair and identical for both sides");
