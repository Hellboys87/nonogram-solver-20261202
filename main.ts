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
  cnt0: Int32Array;
  cnt1: Int32Array;
  dc0: Int32Array;
  dc1: Int32Array;
  dch: Int8Array;
  suf: Float64Array;
  colPref: Int32Array;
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
    cnt0: new Int32Array((maxN + 1) * w),
    cnt1: new Int32Array((maxN + 1) * w),
    dc0: new Int32Array((maxN + 1) * w),
    dc1: new Int32Array((maxN + 1) * w),
    dch: new Int8Array((maxN + 1) * w),
    suf: new Float64Array((maxN + 2) * w),
    colPref: new Int32Array(maxN + 1),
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
// Line-placement branching (REVISER): count and enumerate the placements of
// one line that are consistent with its known cells, using the same
// forward/backward DP shape as solveLine (boolean version) but with capped
// counts. A full-line branch forces dozens of cells at once, so one branch
// cascades far more than a single-cell guess.
// ---------------------------------------------------------------------------

const COUNT_CAP = 100000; // counts saturate here; only "small" matters
const BRANCH_CAP = 16; // branch on a line with at most this many placements
// (Small counts only: i001-i004 branch on count-2 lines and solve at once,
// while i006's 28-108-placement lines make full-line branching wander —
// there the single-cell fallback (which solved i006 in 88 nodes) wins.
// Counts in the thousands on the big puzzles are far above the cap, so
// those fall back and fail fast, leaving time for the LS/LNS shot.)
const DEBUG = process.env.NONOGRAM_DEBUG === '1';
let debugBranchLogs = 0;

// Number of placements of `clue` consistent with `cells`, capped at COUNT_CAP.
// 0 means contradiction. Same recurrence as solveLine's DP, with counts.
function countPlacements(cells: Int8Array, clue: number[]): number {
  const n = cells.length;
  const k = clue.length;
  const s = scratch!;
  const emptyPref = s.emptyPref;
  const blockOk = s.blockOk;
  const c0 = s.cnt0;
  const c1 = s.cnt1;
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
  for (let j = 0; j <= k; j++) {
    c0[j] = 0;
    c1[j] = 0;
    c0[n * w + j] = 0;
    c1[n * w + j] = 0;
  }
  c0[0] = 1;
  for (let i = 0; i < n; i++) {
    const gapOk = cells[i] !== FILLED;
    for (let j = 0; j <= k; j++) {
      const sum = c0[i * w + j] + c1[i * w + j];
      c0[(i + 1) * w + j] = gapOk ? (sum >= COUNT_CAP ? COUNT_CAP : sum) : 0;
      if (j > 0) {
        const len = clue[j - 1]!;
        const st = i + 1 - len;
        c1[(i + 1) * w + j] = st >= 0 && blockOk[(j - 1) * stride + st] ? c0[st * w + (j - 1)] : 0;
      } else {
        c1[(i + 1) * w + j] = 0;
      }
    }
  }
  const total = c0[n * w + k] + c1[n * w + k];
  return total >= COUNT_CAP ? COUNT_CAP : total;
}

// Fill the boolean forward/backward DP tables in scratch for one line.
// Same computation as solveLine's DP part, factored out so enumeration can
// prune with it. Returns false when no placement is consistent.
function computeLineDP(cells: Int8Array, clue: number[]): boolean {
  const n = cells.length;
  const k = clue.length;
  const s = scratch!;
  const emptyPref = s.emptyPref;
  const blockOk = s.blockOk;
  const f0 = s.f0;
  const f1 = s.f1;
  const b0 = s.b0;
  const b1 = s.b1;
  if (k === 0) {
    for (let i = 0; i < n; i++) if (cells[i] === FILLED) return false;
    return true;
  }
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
  if (!f0[n * w + k] && !f1[n * w + k]) return false;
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
  return true;
}

// Enumerate every consistent placement of one line as an array of block start
// positions, in deterministic (lexicographic) order. Returns null when the
// line is inconsistent or the placement count exceeds `cap`.
function enumeratePlacements(cells: Int8Array, clue: number[], cap: number): number[][] | null {
  const n = cells.length;
  const k = clue.length;
  if (!computeLineDP(cells, clue)) return null;
  if (k === 0) return [[]];
  const s = scratch!;
  const f0 = s.f0;
  const b0 = s.b0;
  const blockOk = s.blockOk;
  const stride = n + 1;
  const w = k + 1;
  const filledPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  // Minimum cells the blocks j..k-1 need (blocks plus one mandatory gap each).
  const sufMin = new Array<number>(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) sufMin[j] = sufMin[j + 1] + clue[j]! + (j + 1 < k ? 1 : 0);
  const out: number[][] = [];
  const starts: number[] = new Array<number>(k).fill(0);
  let overCap = false;
  const rec = (j: number, pos: number): void => {
    if (overCap) return;
    // The cell right after the previous block is a mandatory gap: if it is
    // known-filled, this whole branch is dead. (The gap checks below cover
    // [pos, st) and the tail, but never this single cell.)
    if (j > 0 && cells[pos - 1] === FILLED) return;
    if (j === k) {
      // No filled cell may be left uncovered after the last block. (pos can
      // exceed n when the last block ends exactly at the line's end.)
      if (filledPref[n] - filledPref[Math.min(pos, n)] === 0) {
        out.push(starts.slice());
        if (out.length >= cap) overCap = true;
      }
      return;
    }
    const len = clue[j]!;
    const maxS = n - sufMin[j]!;
    for (let st = pos; st <= maxS; st++) {
      // Gap cells [pos, st) must not cover a known-filled cell; the gap only
      // grows with st, so a violation here ends the loop for this block.
      if (filledPref[st] - filledPref[pos] !== 0) break;
      if (!f0[st * w + j]) continue;
      if (!blockOk[j * stride + st]) continue;
      if (!b0[(st + len) * w + (j + 1)]) continue;
      starts[j] = st;
      rec(j + 1, st + len + 1);
      if (overCap) return;
    }
  };
  rec(0, 0);
  return overCap ? null : out;
}

interface LineBranch {
  isRow: boolean;
  idx: number;
  placements: number[][];
  count: number;
}

// Pick the line (row or column) with the fewest consistent placements > 1,
// as long as that count is within BRANCH_CAP. Returns null when every line
// with unknowns has either 1 placement (already forced by propagation) or
// more than BRANCH_CAP placements.
function pickLineBranch(grid: Int8Array, width: number, height: number, rows: number[][], cols: number[][]): LineBranch | null {
  const s = scratch!;
  const lineBuf = s.lineBuf;
  let best: LineBranch | null = null;
  let bestCount = BRANCH_CAP + 1;
  let minAny = Infinity;
  const consider = (isRow: boolean, idx: number, len: number, clue: number[]): void => {
    let unknowns = 0;
    if (isRow) {
      const base = idx * width;
      for (let i = 0; i < len; i++) { lineBuf[i] = grid[base + i]!; if (lineBuf[i] === UNKNOWN) unknowns++; }
    } else {
      for (let i = 0; i < len; i++) { lineBuf[i] = grid[i * width + idx]!; if (lineBuf[i] === UNKNOWN) unknowns++; }
    }
    if (unknowns === 0) return;
    const count = countPlacements(lineBuf.subarray(0, len), clue);
    if (count >= 2 && count < minAny) minAny = count;
    if (count >= 2 && count < bestCount) {
      const placements = enumeratePlacements(lineBuf.subarray(0, len), clue, BRANCH_CAP + 1);
      if (placements && placements.length === count) {
        bestCount = count;
        best = { isRow, idx, placements, count };
      }
    }
  };
  for (let y = 0; y < height; y++) consider(true, y, width, rows[y]!);
  for (let x = 0; x < width; x++) consider(false, x, height, cols[x]!);
  if (DEBUG && debugBranchLogs < 8) {
    debugBranchLogs++;
    console.error(`[dbg] pickLineBranch -> ${best ? `${best.isRow ? 'row' : 'col'} ${best.idx} count=${best.count}` : `none (minAny=${minAny})`}`);
  }
  return best;
}

function setLineCell(grid: Int8Array, width: number, isRow: boolean, idx: number, i: number, v: number): void {
  grid[isRow ? idx * width + i : i * width + idx] = v;
}

// ---------------------------------------------------------------------------
// Local-search fallback (REVISER): when exact DFS fails, search over row
// placements. A state assigns every row one placement satisfying its clue
// exactly, so rows are always satisfied; the cost is the sum over columns
// of the minimum Hamming distance to a valid column placement. Moves shift
// one block by one cell inside its row, or re-sample a whole row.
// Simulated annealing with a PRNG seeded purely from the puzzle content
// (FNV-1a over the clues), so repeated runs are byte-identical.
// ---------------------------------------------------------------------------

function fnvSeed(rows: number[][], cols: number[][], width: number, height: number): number {
  let h = 0x811c9dc5;
  const mix = (v: number): void => {
    h ^= v & 0xff; h = Math.imul(h, 0x01000193);
    h ^= (v >>> 8) & 0xff; h = Math.imul(h, 0x01000193);
  };
  mix(width); mix(height);
  for (const c of rows) for (const v of c) mix(v + 1);
  for (const c of cols) for (const v of c) mix(v + 1);
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const SAMPLE_CAP = 1e12;

// Sample one placement of `clue` in a line of length n, roughly uniformly,
// via suffix placement counts (capped). Returns block start positions.
function samplePlacement(clue: number[], n: number, rand: () => number): number[] {
  const k = clue.length;
  const s = scratch!;
  const suf = s.suf;
  const w = k + 1;
  // suf[i][j]: # ways to place blocks j..k-1 inside [i, n) (next block may
  // start at i, or cell i stays empty). suf[i][j] = suf[i+1][j] +
  // suf[i+len_j+1][j+1] (block j at [i, i+len_j), cell i+len_j is its gap).
  for (let j = 0; j <= k; j++) {
    suf[n * w + j] = j === k ? 1 : 0;
    suf[(n + 1) * w + j] = j === k ? 1 : 0;
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let v = suf[(i + 1) * w + j];
      if (j < k) {
        const len = clue[j]!;
        if (i + len <= n) v += suf[(i + len + 1) * w + (j + 1)];
      }
      suf[i * w + j] = v >= SAMPLE_CAP ? SAMPLE_CAP : v;
    }
  }
  const starts: number[] = [];
  let i = 0;
  let j = 0;
  while (j < k && i <= n) {
    const len = clue[j]!;
    const wEmpty = suf[(i + 1) * w + j];
    const wBlock = i + len <= n ? suf[(i + len + 1) * w + (j + 1)] : 0;
    const total = wEmpty + wBlock;
    if (total <= 0) break; // infeasible clue; cannot happen for valid puzzles
    if (rand() * total < wBlock) {
      starts.push(i);
      i = i + len + 1;
      j++;
    } else {
      i++;
    }
  }
  return starts;
}

// DP for one column's minimum Hamming distance to a valid placement.
// Fills scratch dc0/dc1/dch; returns the minimum distance.
function columnCostDP(grid: Int8Array, width: number, x: number, height: number, clue: number[]): number {
  const n = height;
  const k = clue.length;
  const INF = 1e9;
  const s = scratch!;
  const dc0 = s.dc0;
  const dc1 = s.dc1;
  const dch = s.dch;
  const pref = s.colPref;
  pref[0] = 0;
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (grid[i * width + x] === FILLED ? 1 : 0);
  const w = k + 1;
  for (let j = 0; j <= k; j++) { dc0[j] = INF; dc1[j] = INF; dch[j] = 0; }
  dc0[0] = 0;
  for (let i = 0; i < n; i++) {
    const gapCost = grid[i * width + x] === FILLED ? 1 : 0;
    for (let j = 0; j <= k; j++) {
      const a = dc0[i * w + j];
      const b = dc1[i * w + j];
      const prev = a < b ? a : b;
      dc0[(i + 1) * w + j] = prev >= INF ? INF : prev + gapCost;
      dch[(i + 1) * w + j] = a <= b ? 0 : 1;
      if (j > 0) {
        const len = clue[j - 1]!;
        const st = i + 1 - len;
        if (st >= 0) {
          const base = dc0[st * w + (j - 1)];
          // Block cells that are currently empty each cost 1 to flip.
          dc1[(i + 1) * w + j] = base >= INF ? INF : base + (len - (pref[st + len] - pref[st]));
        } else {
          dc1[(i + 1) * w + j] = INF;
        }
      } else {
        dc1[(i + 1) * w + j] = INF;
      }
    }
  }
  const a = dc0[n * w + k];
  const b = dc1[n * w + k];
  return a < b ? a : b;
}

// Minimum Hamming distance between column x's current cells and any
// placement of its clue. 0 means the column is satisfied.
function columnCost(grid: Int8Array, width: number, x: number, height: number, clue: number[]): number {
  return columnCostDP(grid, width, x, height, clue);
}

// The valid placement of column x closest (Hamming) to its current cells:
// writes FILLED/EMPTY into `out` (length height) and returns the distance.
function columnDesired(grid: Int8Array, width: number, x: number, height: number, clue: number[], out: Int8Array): number {
  const cost = columnCostDP(grid, width, x, height, clue);
  const n = height;
  const k = clue.length;
  const s = scratch!;
  const dc0 = s.dc0;
  const dc1 = s.dc1;
  const dch = s.dch;
  const w = k + 1;
  for (let i = 0; i < n; i++) out[i] = EMPTY;
  let i = n;
  let j = k;
  let kind = dc1[n * w + k] < dc0[n * w + k] ? 1 : 0; // 1 = block ends at i
  while (i > 0) {
    if (kind === 1) {
      const len = clue[j - 1]!;
      const st = i - len;
      for (let t = st; t < i; t++) out[t] = FILLED;
      i = st;
      j--;
      kind = 0;
    } else {
      // Gap state at i: cell i-1 is empty; step back to the previous state.
      const ch = dch[i * w + j];
      i--;
      kind = ch;
    }
    if (j === 0 && kind === 0) {
      // No blocks left; the rest of the column (cells [0, i)) is empty.
      break;
    }
  }
  return cost;
}

// Check a complete grid against every row and column clue.
function verifyGrid(grid: Int8Array, width: number, height: number, rows: number[][], cols: number[][]): boolean {
  const clueOf = (get: (i: number) => number, n: number, clue: number[]): boolean => {
    let run = 0;
    let bi = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  };
  for (let y = 0; y < height; y++) {
    if (!clueOf((i) => grid[y * width + i]!, width, rows[y]!)) return false;
  }
  for (let x = 0; x < width; x++) {
    if (!clueOf((i) => grid[i * width + x]!, height, cols[x]!)) return false;
  }
  return true;
}

// Best placement of `clue` in a line of length n minimizing the sum of
// per-cell costs: fCost[x] when cell x is filled, eCost[x] when empty.
// Weighted line DP; writes block starts into `out`, returns the minimum sum.
function bestWeightedPlacement(clue: number[], fCost: Int32Array, eCost: Int32Array, n: number, out: number[]): number {
  const k = clue.length;
  const s = scratch!;
  const w0 = s.dc0;
  const w1 = s.dc1;
  const ch = s.dch;
  const prefF = s.colPref;
  prefF[0] = 0;
  for (let i = 0; i < n; i++) prefF[i + 1] = prefF[i] + fCost[i]!;
  const INF = 1e9;
  const w = k + 1;
  for (let j = 0; j <= k; j++) { w0[j] = INF; w1[j] = INF; ch[j] = 0; }
  w0[0] = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      const a = w0[i * w + j];
      const b = w1[i * w + j];
      const prev = a < b ? a : b;
      w0[(i + 1) * w + j] = prev >= INF ? INF : prev + eCost[i]!;
      ch[(i + 1) * w + j] = a <= b ? 0 : 1;
      if (j > 0) {
        const len = clue[j - 1]!;
        const st = i + 1 - len;
        if (st >= 0) {
          const base = w0[st * w + (j - 1)];
          w1[(i + 1) * w + j] = base >= INF ? INF : base + (prefF[st + len] - prefF[st]);
        } else {
          w1[(i + 1) * w + j] = INF;
        }
      } else {
        w1[(i + 1) * w + j] = INF;
      }
    }
  }
  const cost = w0[n * w + k] < w1[n * w + k] ? w0[n * w + k] : w1[n * w + k];
  out.length = 0;
  const rev: number[] = [];
  let i = n;
  let j = k;
  let kind = w1[n * w + k] < w0[n * w + k] ? 1 : 0;
  while (i > 0) {
    if (kind === 1) {
      const len = clue[j - 1]!;
      const st = i - len;
      rev.push(st);
      i = st;
      j--;
      kind = 0;
    } else {
      kind = ch[i * w + j]!;
      i--;
    }
    if (j === 0 && kind === 0) break;
  }
  for (let t = rev.length - 1; t >= 0; t--) out.push(rev[t]!);
  return cost;
}

interface LocalSearchResult {
  solved: Int8Array | null;
  bestGrid: Int8Array | null;
  bestRows: number[][] | null;
  bestCost: number;
}

function localSearch(p: { width: number; height: number; rows: number[][]; cols: number[][] }): LocalSearchResult {
  const { width, height, rows, cols } = p;
  const cells = width * height;
  const seed = fnvSeed(rows, cols, width, height);
  const maxAttempts = 2;
  const maxPerturbs = 5;
  // Row state: block starts per row. Grid derived from it (rows always valid).
  const rowStarts: number[][] = new Array(height);
  const grid = new Int8Array(cells);
  const colCost = new Int32Array(width);
  let totalCost = 0;

  const paintRow = (y: number, starts: number[]): void => {
    const base = y * width;
    for (let x = 0; x < width; x++) grid[base + x] = EMPTY;
    const clue = rows[y]!;
    for (let j = 0; j < clue.length; j++) {
      const st = starts[j]!;
      for (let x = st; x < st + clue[j]!; x++) grid[base + x] = FILLED;
    }
  };

  const recomputeCosts = (): number => {
    let total = 0;
    for (let x = 0; x < width; x++) { colCost[x] = columnCost(grid, width, x, height, cols[x]!); total += colCost[x]; }
    return total;
  };

  // Best state seen (for reheat restarts).
  let bestCost = Infinity;
  let bestGrid: Int8Array | null = null;
  let bestRows: number[][] | null = null;
  const saveBest = (): void => {
    if (totalCost >= bestCost) return;
    bestCost = totalCost;
    bestGrid = grid.slice();
    bestRows = rowStarts.map((r) => r.slice());
  };
  const restoreBest = (): void => {
    if (!bestGrid || !bestRows) return;
    grid.set(bestGrid);
    for (let y = 0; y < height; y++) rowStarts[y] = bestRows[y]!.slice();
    totalCost = recomputeCosts();
  };

  // Exact coordinate-descent step for one row: for each column, the cost of
  // the column if this row's cell were filled vs empty (one flipped DP per
  // cell), then the weighted line DP picks the placement minimizing the
  // resulting TOTAL cost. Applies the move only when it strictly improves.
  // Returns true when the row changed.
  const fCost = new Int32Array(width);
  const eCost = new Int32Array(width);
  const gwStarts: number[] = [];
  const gwRow = new Int8Array(width);
  const gwChanged: number[] = [];
  const guidedMove = (y: number): boolean => {
    const base = y * width;
    for (let x = 0; x < width; x++) {
      if (grid[base + x] === FILLED) {
        fCost[x] = colCost[x];
        grid[base + x] = EMPTY;
        eCost[x] = columnCost(grid, width, x, height, cols[x]!);
        grid[base + x] = FILLED;
      } else {
        eCost[x] = colCost[x];
        grid[base + x] = FILLED;
        fCost[x] = columnCost(grid, width, x, height, cols[x]!);
        grid[base + x] = EMPTY;
      }
    }
    const newTotal = bestWeightedPlacement(rows[y]!, fCost, eCost, width, gwStarts);
    if (newTotal >= totalCost) return false;
    const clue = rows[y]!;
    const k = clue.length;
    gwRow.fill(EMPTY, 0, width);
    for (let j = 0; j < k; j++) {
      const st = gwStarts[j]!;
      for (let x = st; x < st + clue[j]!; x++) gwRow[x] = FILLED;
    }
    gwChanged.length = 0;
    for (let x = 0; x < width; x++) if (gwRow[x] !== grid[base + x]) gwChanged.push(x);
    for (const x of gwChanged) grid[base + x] = gwRow[x];
    for (const x of gwChanged) {
      const c = columnCost(grid, width, x, height, cols[x]!);
      totalCost += c - colCost[x];
      colCost[x] = c;
    }
    rowStarts[y] = gwStarts.slice();
    return true;
  };

  // One descent sweep over rows in random order; returns true on improvement.
  const rowOrder: number[] = Array.from({ length: height }, (_, i) => i);
  const descentSweep = (rand: () => number): boolean => {
    for (let i = height - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const t = rowOrder[i]!;
      rowOrder[i] = rowOrder[j]!;
      rowOrder[j] = t;
    }
    let improved = false;
    for (const y of rowOrder) if (guidedMove(y)) improved = true;
    return improved;
  };

  // Strong-kick perturbation: re-sample several whole rows, then shift a few blocks.
  const perturb = (rand: () => number, count: number): void => {
    const rowsToKick = 3 + Math.floor(rand() * 6);
    for (let n = 0; n < rowsToKick; n++) {
      const y = Math.floor(rand() * height);
      rowStarts[y] = samplePlacement(rows[y]!, width, rand);
      paintRow(y, rowStarts[y]!);
    }
    for (let n = 0; n < count; n++) {
      const y = Math.floor(rand() * height);
      const clue = rows[y]!;
      const k = clue.length;
      if (k === 0) continue;
      const cur = rowStarts[y]!;
      const j = Math.floor(rand() * k);
      const dir = rand() < 0.5 ? -1 : 1;
      const st = cur[j]!;
      const len = clue[j]!;
      if (dir === 1) {
        const gap = (j + 1 < k ? cur[j + 1]! : width) - (st + len);
        if (gap >= 2) {
          const d = 1 + Math.floor(rand() * Math.min(4, gap - 1));
          const next = cur.slice();
          next[j] = st + d;
          rowStarts[y] = next;
          paintRow(y, next);
        }
      } else {
        const gap = st - (j > 0 ? cur[j - 1]! + clue[j - 1]! : -1);
        if (gap >= 2) {
          const d = 1 + Math.floor(rand() * Math.min(4, gap - 1));
          const next = cur.slice();
          next[j] = st - d;
          rowStarts[y] = next;
          paintRow(y, next);
        }
      }
    }
    totalCost = recomputeCosts();
  };

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const rand = mulberry32((seed ^ Math.imul(attempt + 1, 0x9e3779b9)) >>> 0);
    const fromBest = attempt > 0 && attempt % 2 === 1;
    if (fromBest && bestGrid && bestRows) {
      restoreBest();
    } else {
      for (let y = 0; y < height; y++) {
        rowStarts[y] = samplePlacement(rows[y]!, width, rand);
        paintRow(y, rowStarts[y]!);
      }
      totalCost = recomputeCosts();
    }
    if (totalCost === 0 && verifyGrid(grid, width, height, rows, cols)) {
      saveBest();
      return { solved: grid.slice(), bestGrid, bestRows, bestCost };
    }
    saveBest();
    if (DEBUG) console.error(`[dbg] ls attempt ${attempt} ${fromBest ? 'reheat' : 'fresh'} start cost=${totalCost}`);

    let perturbs = 0;
    for (;;) {
      // Descent: sweeps until a full sweep improves nothing.
      let sweeps = 0;
      while (descentSweep(rand)) {
        sweeps++;
        if (totalCost === 0) break;
        if (sweeps > 12) break;
      }
      if (DEBUG) console.error(`[dbg] ls attempt ${attempt} descended cost=${totalCost} sweeps=${sweeps} best=${bestCost}`);
      if (totalCost === 0) break;
      saveBest();
      if (perturbs >= maxPerturbs) break;
      perturbs++;
      restoreBest();
      perturb(rand, 5 + Math.floor(rand() * 20));
      saveBest();
      if (DEBUG && perturbs % 5 === 0) console.error(`[dbg] ls attempt ${attempt} perturb ${perturbs} cost=${totalCost} best=${bestCost}`);
    }
    if (DEBUG) console.error(`[dbg] ls attempt ${attempt} end cost=${totalCost} best=${bestCost} perturbs=${perturbs}`);
    if (totalCost === 0 && verifyGrid(grid, width, height, rows, cols)) {
      return { solved: grid.slice(), bestGrid, bestRows, bestCost };
    }
    if (bestCost === 0 && bestGrid && verifyGrid(bestGrid, width, height, rows, cols)) {
      return { solved: bestGrid.slice(), bestGrid, bestRows, bestCost };
    }
  }
  return { solved: null, bestGrid, bestRows, bestCost };
}

// ---------------------------------------------------------------------------
// Large-Neighbourhood Search (REVISER): start from the local search's best
// (near-solution) state and repeatedly "destroy" a few suspect rows — the
// rows that disagree with the violated columns' closest valid placements —
// then re-solve ONLY those rows exactly with the DFS. With most rows fixed,
// every column has few unknowns, so placement counts collapse, propagation
// is strong, and the exact solver is fast and decisive. A destroy set that
// covers the wrong rows yields a full solution; the others fail fast.
// ---------------------------------------------------------------------------

function lns(p: { width: number; height: number; rows: number[][]; cols: number[][] }, bestGrid: Int8Array, bestRows: number[][], bestCost: number): Int8Array | null {
  const { width, height, rows, cols } = p;
  const seed = fnvSeed(rows, cols, width, height);
  const rand = mulberry32((seed ^ 0x51ab3f) >>> 0);
  const maxRounds = 40;
  const lnsNodes = 3000;
  const curGrid = bestGrid.slice();
  const curColCost = new Int32Array(width);
  const recompute = (): number => {
    let t = 0;
    for (let x = 0; x < width; x++) { curColCost[x] = columnCost(curGrid, width, x, height, cols[x]!); t += curColCost[x]; }
    return t;
  };
  let curCost = recompute();
  const desired = new Int8Array(height);
  const scores = new Float64Array(height);
  const savedBudget = nodeBudget;
  for (let round = 0; round < maxRounds; round++) {
    if (curCost === 0 && verifyGrid(curGrid, width, height, rows, cols)) {
      nodeBudget = savedBudget;
      return curGrid.slice();
    }
    // Suspect rows: those disagreeing with violated columns' desired pattern.
    scores.fill(0);
    let violated = 0;
    for (let x = 0; x < width; x++) {
      if (curColCost[x] <= 0) continue;
      violated++;
      columnDesired(curGrid, width, x, height, cols[x]!, desired);
      for (let y = 0; y < height; y++) if (curGrid[y * width + x] !== desired[y]) scores[y] += 1;
    }
    if (violated === 0) break;
    // Destroy set: K rows sampled without replacement, weighted by suspicion.
    // K is large on purpose: with a small destroy set the remaining fixed
    // rows are already mutually contradictory (the near-solution's rows are
    // individually valid but jointly inconsistent), so the subproblem refutes
    // in 1 node. Unfixing ~half the rows leaves a consistent core.
    const K = 15 + Math.floor(rand() * 11);
    const used = new Uint8Array(height);
    const S: number[] = [];
    for (let n = 0; n < K; n++) {
      let totalW = 0;
      for (let y = 0; y < height; y++) if (!used[y]) totalW += scores[y] + 0.5;
      let r = rand() * totalW;
      let pick = -1;
      for (let y = 0; y < height; y++) {
        if (used[y]) continue;
        r -= scores[y] + 0.5;
        if (r <= 0) { pick = y; break; }
      }
      if (pick < 0) {
        for (let y = 0; y < height; y++) if (!used[y]) { pick = y; break; }
      }
      if (pick < 0) break;
      used[pick] = 1;
      S.push(pick);
    }
    const partial = curGrid.slice();
    for (const y of S) for (let x = 0; x < width; x++) partial[y * width + x] = UNKNOWN;
    nodeBudget = lnsNodes;
    nodesUsed = 0;
    const solved = search(partial, width, height, rows, cols, null);
    if (DEBUG && round % 10 === 0) console.error(`[dbg] lns round ${round} cost=${curCost} K=${K} nodes=${nodesUsed} solved=${!!solved}`);
    if (solved) {
      nodeBudget = savedBudget;
      return solved;
    }
  }
  nodeBudget = savedBudget;
  return null;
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
  // Stuck: branch on ONE FULL LINE — the row/column with the fewest
  // consistent placements. Each branch applies a whole placement, forcing
  // dozens of cells at once, so the cascade dwarfs a single-cell guess.
  const branch = pickLineBranch(grid, width, height, rows, cols);
  if (branch) {
    const { isRow, idx, placements } = branch;
    const len = isRow ? width : height;
    const clue = isRow ? rows[idx]! : cols[idx]!;
    // Every perpendicular line touches the branched line and may gain info.
    const perp: number[] = [];
    if (isRow) { for (let x = 0; x < width; x++) perp.push(height + x); }
    else { for (let y = 0; y < height; y++) perp.push(y); }
    for (const starts of placements) {
      const next = grid.slice();
      let p = 0;
      for (let j = 0; j < clue.length; j++) {
        const st = starts[j]!;
        const ln = clue[j]!;
        for (let i = p; i < st; i++) setLineCell(next, width, isRow, idx, i, EMPTY);
        for (let i = st; i < st + ln; i++) setLineCell(next, width, isRow, idx, i, FILLED);
        p = st + ln;
      }
      for (let i = p; i < len; i++) setLineCell(next, width, isRow, idx, i, EMPTY);
      const solved = search(next, width, height, rows, cols, perp);
      if (solved) return solved;
      if (nodesUsed > nodeBudget) return null;
    }
    return null;
  }
  // Fallback: no line has a small placement count — single-cell branch
  // (the old behaviour) on the most constrained line's first unknown cell.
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
  // whole 60 s wall. Kept small on purpose: puzzles this DFS can solve need
  // under ~200 nodes; on the big puzzles the DFS only thrashes (thousands of
  // placements per line, contradictions detected late), so a larger budget
  // just burns time the local-search/LNS fallback needs.
  // Deterministic (no clock involved).
  nodeBudget = Math.max(200, Math.min(1000, Math.floor(1500000 / cells)));
  nodesUsed = 0;
  debugBranchLogs = 0;
  const grid = new Int8Array(cells); // all UNKNOWN
  const solved = search(grid, width, height, rows, cols);
  if (DEBUG) console.error(`[dbg] ${width}x${height} cells=${cells} nodes=${nodesUsed} budget=${nodeBudget} solved=${!!solved}`);
  if (solved) return solved;
  // Exact DFS failed: try deterministic local search over row placements.
  const ls = localSearch(p);
  if (DEBUG) console.error(`[dbg] ${width}x${height} localSearch solved=${!!ls.solved} bestCost=${ls.bestCost}`);
  if (ls.solved) return ls.solved;
  // Local search stalled near a solution: Large-Neighbourhood Search —
  // re-solve a few suspect rows exactly, with the rest fixed.
  if (ls.bestGrid && ls.bestRows) {
    const lnsSolved = lns(p, ls.bestGrid, ls.bestRows, ls.bestCost);
    if (DEBUG) console.error(`[dbg] ${width}x${height} lns=${!!lnsSolved}`);
    if (lnsSolved) return lnsSolved;
  }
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
