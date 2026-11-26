// The board drawing data must trace the track exactly.
//   node web/tests/board.test.js
"use strict";
const fs = require("fs");
const path = require("path");
const vm = require("vm");
vm.runInThisContext(fs.readFileSync(path.join(__dirname, "..", "data", "data.js"), "utf8"));
const [red, yellow] = globalThis.LUDO_DATA.board.paths;
const key = (c) => `${c[0]},${c[1]}`;
const homeCols = new Set([10, 11, 12, 13, 14, 2, 3, 4, 5, 6].map((r) => `8,${r}`));
const fails = [];

for (const [name, p] of [["red", red], ["yellow", yellow]]) {
  for (let i = 1; i < 57; i++) {
    const dx = Math.abs(p[i][0] - p[i - 1][0]), dy = Math.abs(p[i][1] - p[i - 1][1]);
    if (!((dx + dy === 1) || (dx === 1 && dy === 1))) fails.push(`${name} jumps ${i - 1}->${i}`);
  }
  for (let i = 0; i <= 50; i++) if (homeCols.has(key(p[i]))) fails.push(`${name} track square ${i} drawn in a home column`);
}
for (let q = 0; q <= 50; q++) {
  if (q === 25) continue;
  const r = q <= 24 ? q + 26 : q - 26;
  if (key(red[r]) !== key(yellow[q])) fails.push(`yellow ${q} and red ${r} are different cells`);
}
if (fails.length) { console.error(fails.join("\n")); process.exit(1); }
console.log("board paths: neighbouring steps only, home lanes clean, both tracks aligned");
