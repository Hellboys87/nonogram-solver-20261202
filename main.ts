// Nonogram solver, hand-written from scratch.
// Strategy: exact line solving with forward/backward DP (a cell is forced when it
// has the same value in every placement consistent with the known cells), iterated
// to a fixed point, plus deterministic depth-first search with backtracking when
// line solving stalls. No clock, no unseeded randomness: every decision is a pure
// function of the puzzle, so repeated runs are byte-identical.
//
// Grid encoding: 0 = unknown, 1 = filled, 2 = empty.
// Run as: node main.ts  (reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR, else /input /output)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (line: string): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]!));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// Scratch buffers, allocated once per puzzle and reused by every line solve,
// so the hot loops allocate nothing.
// ---------------------------------------------------------------------------

interface Scratch {
  emptyPref: Int32Array;
  blockOk: Uint8Array;
  f0: Uint8Array;
  f1: Uint8Array;
  b0: Uint8Array;
  b1: Uint8Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  lineBuf: Int8Array;
  forced: Int8Array;
  queue: Int32Array;
  inQueue: Uint8Array;
}

let scratch: Scratch | null = null;

function initScratch(width: number, height: number, rows: number[][], cols: number[][]): void {
  const maxN = Math.max(width, height);
  let maxK = 0;
  for (const c of rows) maxK = Math.max(maxK, c.length);
  for (const c of cols) maxK = Math.max(maxK, c.length);
  const stride = maxN + 1;
  const w = maxK + 1;
  scratch = {
    emptyPref: new Int32Array(maxN + 1),
    blockOk: new Uint8Array(maxK * stride),
    f0: new Uint8Array((maxN + 1) * w),
    f1: new Uint8Array((maxN + 1) * w),
    b0: new Uint8Array((maxN + 1) * w),
    b1: new Uint8Array((maxN + 1) * w),
    canFill: new Uint8Array(maxN),
    canEmpty: new Uint8Array(maxN),
    lineBuf: new Int8Array(maxN),
    forced: new Int8Array(maxN),
    queue: new Int32Array(width * height + height + width + 16),
    inQueue: new Uint8Array(height + width),
  };
}

// ---------------------------------------------------------------------------
// Line solver (forward/backward DP over placements)
// ---------------------------------------------------------------------------
//
// For one line of length n with block clues b[0..k-1] and known cells:
//   blockOk[j][s] -- block j may occupy [s, s+len) (none of its cells known-empty).
//   f0[i][j] -- first j blocks placed inside [0, i), ending in a gap
//               (cell i-1 empty, or i == 0).
//   f1[i][j] -- first j blocks placed inside [0, i), with block j-1 ending
//               exactly at i (cells [i-len, i) are that block).
//   b0/b1 -- the same idea from the right.
// A block may only start from a gap state, which enforces >= 1 empty cell
// between consecutive blocks. A cell can be filled iff some live placement
// covers it; it can be empty iff some live placement leaves it uncovered.
// Forced = one of the two is impossible.
// Returns: 1 = new cells forced (in `forced`), 0 = no new info, -1 = contradiction.
// `forced` is filled for every cell; the caller only applies values that differ.

function solveLine(cells: Int8Array, clue: number[], forced: Int8Array): number {
  const n = cells.length;
  const k = clue.length;
  if (k === 0) {
    // No blocks: every cell must be empty.
    let anyNew = false;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) return -1;
      forced[i] = EMPTY;
      if (cells[i] === UNKNOWN) anyNew = true;
    }
    return anyNew ? 1 : 0;
  }

  const s = scratch!;
  const emptyPref = s.emptyPref;
  const blockOk = s.blockOk;
  const f0 = s.f0;
  const f1 = s.f1;
  const b0 = s.b0;
  const b1 = s.b1;
  const canFill = s.canFill;
  const canEmpty = s.canEmpty;

  // Prefix sums of known-empty cells, for O(1) "block contains no known-empty".
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const stride = n + 1;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * stride;
    for (let st = 0; st + len <= n; st++) {
      blockOk[base + st] = emptyPref[st + len] - emptyPref[st] === 0 ? 1 : 0;
    }
  }

  const w = k + 1;
  // Zero only the DP boundary entries the loops never write (rows f0/f1 at 0
  // and b0/b1 at n); every other entry is assigned by the loops below, so no
  // full-array fill is needed when the scratch buffers are reused.
  for (let j = 0; j <= k; j++) {
    f0[j] = 0;
    f1[j] = 0;
    b0[n * w + j] = 0;
    b1[n * w + j] = 0;
  }
  f0[0] = 1;
  for (let i = 0; i < n; i++) {
    const gapOk = cells[i] !== FILLED;
    for (let j = 0; j <= k; j++) {
      f0[(i + 1) * w + j] = gapOk && (f0[i * w + j] || (j > 0 && f1[i * w + j])) ? 1 : 0;
      if (j > 0) {
        const len = clue[j - 1]!;
        const st = i + 1 - len;
        f1[(i + 1) * w + j] = st >= 0 && blockOk[(j - 1) * stride + st] && f0[st * w + (j - 1)] ? 1 : 0;
      }
    }
  }
  if (!f0[n * w + k] && !f1[n * w + k]) return -1; // no consistent placement
  b0[n * w + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const gapOk = cells[i] !== FILLED;
    for (let j = 0; j <= k; j++) {
      b0[i * w + j] = gapOk && (b0[(i + 1) * w + j] || (j < k && b1[(i + 1) * w + j])) ? 1 : 0;
      if (j < k) {
        const len = clue[j]!;
        b1[i * w + j] = i + len <= n && blockOk[j * stride + i] && b0[(i + len) * w + (j + 1)] ? 1 : 0;
      }
    }
  }

  // canFill: a live placement covers the cell. canEmpty: a live placement skips it.
  // canFill via a sliding window per block: a block start s is live when the
  // blocks before it fit on its left and the blocks after it on its right.
  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * stride;
    let window = 0;
    for (let i = 0; i < n; i++) {
      if (i + len <= n && blockOk[base + i] && f0[i * w + j] && b0[(i + len) * w + (j + 1)]) window++;
      if (i - len >= 0) {
        const s = i - len;
        if (blockOk[base + s] && f0[s * w + j] && b0[(s + len) * w + (j + 1)]) window--;
      }
      if (window > 0) canFill[i] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    if (cells[i] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if ((f0[i * w + j] || (j > 0 && f1[i * w + j])) && (b0[(i + 1) * w + j] || (j < k && b1[(i + 1) * w + j]))) {
        canEmpty[i] = 1;
        break;
      }
    }
  }

  let anyNew = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) {
      // Known cell must be possible in at least one placement, else contradiction.
      if (cells[i] === FILLED && !canFill[i]) return -1;
      if (cells[i] === EMPTY && !canEmpty[i]) return -1;
      forced[i] = cells[i];
      continue;
    }
    if (canFill[i] && !canEmpty[i]) { forced[i] = FILLED; anyNew = true; }
    else if (canEmpty[i] && !canFill[i]) { forced[i] = EMPTY; anyNew = true; }
    else if (!canFill[i] && !canEmpty[i]) return -1;
    else forced[i] = UNKNOWN;
  }
  return anyNew ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation with a work queue of dirty lines.
// Line ids: 0..H-1 are rows, H..H+W-1 are columns.
// Returns: 1 = solved (no unknowns), 0 = stuck (unknowns remain, consistent),
//         -1 = contradiction.
// ---------------------------------------------------------------------------

function propagate(grid: Int8Array, width: number, height: number, rows: number[][], cols: number[][], dirty: number[] | null = null): number {
  const totalLines = height + width;
  const s = scratch!;
  const inQueue = s.inQueue;
  const queue = s.queue;
  const lineBuf = s.lineBuf;
  const forced = s.forced;
  inQueue.fill(0, 0, totalLines);
  let head = 0;
  let tail = 0;
  const enqueue = (id: number): void => {
    if (!inQueue[id]) { queue[tail++] = id; inQueue[id] = 1; }
  };
  if (dirty === null) {
    // Full pass: every line is dirty (used for the initial call).
    for (let id = 0; id < totalLines; id++) enqueue(id);
  } else {
    // Incremental pass: only the lines touching the changed cell can gain
    // new information, because the grid was already at a fixed point.
    for (const id of dirty) enqueue(id);
  }

  while (head < tail) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    const isRow = id < height;
    const idx = isRow ? id : id - height;
    const len = isRow ? width : height;
    const clue = isRow ? rows[idx]! : cols[idx]!;

    // Copy the line; count unknowns as we go. A line with no unknowns is
    // already consistent (it was verified when its last cell was forced) and
    // can never change again, so skip the DP entirely.
    let unknowns = 0;
    if (isRow) {
      const base = idx * width;
      for (let i = 0; i < len; i++) { lineBuf[i] = grid[base + i]!; if (lineBuf[i] === UNKNOWN) unknowns++; }
    } else {
      for (let i = 0; i < len; i++) { lineBuf[i] = grid[i * width + idx]!; if (lineBuf[i] === UNKNOWN) unknowns++; }
    }
    if (unknowns === 0) continue;

    const r = solveLine(lineBuf.subarray(0, len), clue, forced);
    if (r === -1) return -1;
    if (r === 0) continue;

    // Apply newly forced cells; enqueue the perpendicular lines they touch.
    for (let i = 0; i < len; i++) {
      const v = forced[i]!;
      if (v === UNKNOWN) continue;
      let pos: number;
      let perpId: number;
      if (isRow) { pos = idx * width + i; perpId = height + i; }
      else { pos = i * width + idx; perpId = i; }
      if (grid[pos] === UNKNOWN) {
        grid[pos] = v;
        enqueue(perpId);
      } else if (grid[pos] !== v) {
        return -1;
      }
    }
  }

  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

// ---------------------------------------------------------------------------
// Search: DFS with backtracking, node budget scaled to puzzle size.
// ---------------------------------------------------------------------------

let nodeBudget = 0;
let nodesUsed = 0;

function pickBranch(grid: Int8Array, width: number, height: number, rows: number[][], cols: number[][]): number {
  // Cheapest useful heuristic: branch on the first unknown cell of the line
  // (row or column) with the fewest unknown cells left. Counting unknowns is
  // O(W*H) with no DP and no allocation, so it stays cheap at every node.
  let bestUnknowns = Infinity;
  let bestPos = -1;
  for (let y = 0; y < height; y++) {
    let unknowns = 0;
    let first = -1;
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] === UNKNOWN) { unknowns++; if (first < 0) first = y * width + x; }
    }
    if (unknowns > 0 && unknowns < bestUnknowns) { bestUnknowns = unknowns; bestPos = first; }
  }
  for (let x = 0; x < width; x++) {
    let unknowns = 0;
    let first = -1;
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] === UNKNOWN) { unknowns++; if (first < 0) first = y * width + x; }
    }
    if (unknowns > 0 && unknowns < bestUnknowns) { bestUnknowns = unknowns; bestPos = first; }
  }
  if (bestPos >= 0) return bestPos;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return i;
  return -1;
}

function search(grid: Int8Array, width: number, height: number, rows: number[][], cols: number[][], dirty: number[] | null = null): Int8Array | null {
  nodesUsed++;
  if (nodesUsed > nodeBudget) return null;
  const status = propagate(grid, width, height, rows, cols, dirty);
  if (status === 1) return grid;
  if (status === -1) return null;
  // Stuck: branch on the most constrained line's first unknown cell, FILLED first.
  const pos = pickBranch(grid, width, height, rows, cols);
  if (pos < 0) return null;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[pos] = value;
    const solved = search(next, width, height, rows, cols, [Math.floor(pos / width), height + (pos % width)]);
    if (solved) return solved;
    if (nodesUsed > nodeBudget) return null;
  }
  return null;
}

function solvePuzzle(p: { width: number; height: number; rows: number[][]; cols: number[][] }): Int8Array {
  const { width, height, rows, cols } = p;
  const cells = width * height;
  initScratch(width, height, rows, cols);
  // Node budget scales INVERSELY with puzzle size: the cost of one search node
  // grows with the grid, so a fixed node count would let big puzzles eat the
  // whole 60 s wall. This keeps the worst-case total for a 10-puzzle set near
  // ~30 s on this machine while still giving every puzzle thousands of nodes
  // (the practice puzzles that this search can solve need under 200).
  // Deterministic (no clock involved).
  nodeBudget = Math.max(3000, Math.min(40000, Math.floor(12000000 / cells)));
  nodesUsed = 0;
  const grid = new Int8Array(cells); // all UNKNOWN
  const solved = search(grid, width, height, rows, cols);
  if (solved) return solved;
  // Budget exhausted or unsolvable: fall back to the line-solved partial grid
  // with remaining unknowns emptied, so the output format stays valid.
  const partial = new Int8Array(cells);
  propagate(partial, width, height, rows, cols);
  for (let i = 0; i < cells; i++) if (partial[i] === UNKNOWN) partial[i] = EMPTY;
  return partial;
}

// ---------------------------------------------------------------------------
// Main: solve every puzzle in the input dir, write solution.txt for each.
// ---------------------------------------------------------------------------

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    try {
      const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
      const puzzle = parsePuzzle(text);
      const grid = solvePuzzle(puzzle);
      const lines: string[] = [];
      for (let y = 0; y < puzzle.height; y++) {
        let row = '';
        for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
        lines.push(row);
      }
      mkdirSync(join(outputDir, id), { recursive: true });
      writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
    } catch {
      // Never let one bad puzzle stop the rest; emit a format-valid empty grid
      // if we can still read its size, otherwise skip it.
      try {
        const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
        const [width, height] = text.split('\n')[0]!.trim().split(/\s+/).map(Number);
        const rows = Array.from({ length: height }, () => '.'.repeat(width));
        mkdirSync(join(outputDir, id), { recursive: true });
        writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
      } catch { /* ignore */ }
    }
  }
}

main();
