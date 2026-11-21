import assert from "node:assert/strict";
import { Terminal } from "../ui/terminal.js";

const lines = (t) => Array.from({ length: t.rows }, (_, y) => String.fromCharCode(...Array.from({ length: t.cols },
  (_, x) => t.cells[((t.top + y) % t.rows) * t.cols + x] & 255)));
const t = new Terminal(4, 3), storage = t.cells;
assert.deepEqual(lines(t), ["    ", "    ", "    "]);
assert.deepEqual([t.x, t.y, t.top], [0, 0, 0]);
t.write("abcd\nefgh\nijkl\nmnop");
assert.deepEqual(lines(t), ["efgh", "ijkl", "mnop"]);
assert.equal(t.cells, storage);
assert.equal(t.top, 1);
t.write("q");
assert.deepEqual(lines(t), ["ijkl", "mnop", "q   "]);
t.write("\rX\bY");
assert.deepEqual(lines(t), ["ijkl", "mnop", "Y   "]);
t.write("\x1b[2J\x1b[H\x1b[9"); t.write("3mA\x1b[44mB\x1b[0mC");
assert.deepEqual(lines(t), ["ABC ", "    ", "    "]);
const at = (x, y = 0) => t.cells[((t.top + y) % t.rows) * t.cols + x];
assert.equal(at(0), 65 | (11 << 8));
assert.equal(at(1), 66 | (11 << 8) | (4 << 16));
assert.equal(at(2), 67 | (7 << 8));
const version = t.version;
t.write("\x1b[2;2H");
assert.equal(t.version, version);
assert.deepEqual([t.x, t.y], [1, 1]);
t.write("\x1b]title\x1b"); t.write("\\Z");
assert.equal(lines(t)[1], " Z  ");
t.clear(); t.write("A\tBé🙂");
assert.deepEqual(lines(t), ["A   ", "    ", "B?? "]);

// Compare ring scrolling against an ordinary array that actually shifts its lines.
const ring = new Terminal(80, 25), cells = ring.cells;
const reference = Array.from({ length: 25 }, () => Array(80).fill(32));
let x = 0, y = 0, seed = 9;
const line = () => { x = 0; if (++y === 25) { y--; reference.shift(); reference.push(Array(80).fill(32)); } };
const put = (c) => { if (x === 80) line(); reference[y][x++] = c; };
for (let i = 0; i < 50000; i++) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  const c = seed % 23 === 0 ? 10 : seed % 29 === 0 ? 13 : seed % 31 === 0 ? 8 : seed % 37 === 0 ? 9 : 32 + seed % 95;
  ring.write(String.fromCharCode(c));
  if (c === 10) line();
  else if (c === 13) x = 0;
  else if (c === 8) x = Math.max(0, x - 1);
  else if (c === 9) { const n = 8 - x % 8; for (let j = 0; j < n; j++) put(32); }
  else put(c);
}
assert.deepEqual(lines(ring), reference.map((r) => String.fromCharCode(...r)));
assert.deepEqual([ring.x, ring.y], [x, y]);
assert.equal(ring.cells, cells);
assert.equal(ring.cells.byteLength, 8000);
console.log("Terminal checks passed: wrap, scrolling, controls, split ANSI, colors, fixed storage and 50,000-character reference comparison.");
