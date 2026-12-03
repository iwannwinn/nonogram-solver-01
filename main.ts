// Nonogram solver: exact line solving (DP) + propagation + DFS search.
// Work-budgeted by a counter (never the clock), deterministic: two runs are byte-identical.
// States: 0 unknown, 1 filled, 2 empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget: counts line-solve calls. Set per puzzle by the driver.
let work = 0;
let dfsNodes = 0;
// puzzleCap: absolute work cap for the puzzle being solved. stopSearch: set
// when the main budget is exhausted; probing never sets it (a probe that
// exceeds its own small cap is just inconclusive).
let puzzleCap = 0;
let stopSearch = false;
// Max line solves a single probe propagation may use.
const PROBE_CAP = 400;

// Exact line solver. n = line length, clue = block lengths, known = current states.
// Returns forced cells (0 unknown, 1 must fill, 2 must empty), or null on contradiction.
function solveLine(n: number, clue: number[], known: Int8Array): Int8Array | null {
  work++;
  const k = clue.length;
  const W = k + 1;
  const fillPref = new Int32Array(n + 1);
  const emptyPref = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + (known[i] === 1 ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (known[i] === 2 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyPref[b] - emptyPref[a] === 0;
  const canStart = (j: number, s: number): boolean => {
    const c = clue[j];
    if (s + c > n) return false;
    if (!noEmpty(s, s + c)) return false;
    if (s > 0 && known[s - 1] === 1) return false;
    if (s + c < n && known[s + c] === 1) return false;
    return true;
  };
  // pref[i][j]: first j blocks fit in [0,i), covering every filled cell there,
  // blocks properly separated (a separator cell after each block).
  const pref = new Uint8Array((n + 1) * W);
  pref[0] = 1;
  for (let i = 1; i <= n; i++) {
    pref[i * W] = pref[(i - 1) * W] && known[i - 1] !== 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = pref[(i - 1) * W + j] && known[i - 1] !== 1 ? 1 : 0;
      if (!v && i >= clue[j - 1]) {
        const s = i - clue[j - 1];
        // Block j-1 starts at s; the previous blocks must fit before s-1
        // (cell s-1 is the separator), not merely before s.
        const pre = s === 0 ? (j - 1 === 0 ? 1 : 0) : pref[(s - 1) * W + (j - 1)];
        if (pre && canStart(j - 1, s)) v = 1;
      }
      pref[i * W + j] = v;
    }
  }
  if (!pref[n * W + k]) return null;
  // suff[i][j]: blocks j..k-1 fit in [i,n), covering every filled cell there,
  // blocks properly separated.
  const suff = new Uint8Array((n + 1) * W);
  suff[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    suff[i * W + k] = suff[(i + 1) * W + k] && known[i] !== 1 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = suff[(i + 1) * W + j] && known[i] !== 1 ? 1 : 0;
      if (!v && canStart(j, i)) {
        const e = i + clue[j];
        // After block j ends at e, the next block starts at >= e+1.
        const nxt = e >= n ? (j + 1 === k ? 1 : 0) : suff[(e + 1) * W + (j + 1)];
        if (nxt) v = 1;
      }
      suff[i * W + j] = v;
    }
  }
  const res = new Int8Array(n);
  const diff = new Int32Array(n + 1);
  for (let j = 0; j < k; j++) {
    for (let s = 0; s + clue[j] <= n; s++) {
      const pre = s === 0 ? (j === 0 ? 1 : 0) : pref[(s - 1) * W + j];
      const e = s + clue[j];
      const nxt = e >= n ? (j + 1 === k ? 1 : 0) : suff[(e + 1) * W + (j + 1)];
      if (pre && canStart(j, s) && nxt) {
        diff[s]++;
        diff[s + clue[j]]--;
      }
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    const pf = run > 0;
    let pe = false;
    if (known[p] !== 1) {
      for (let j = 0; j <= k; j++) {
        if (pref[p * W + j] && suff[(p + 1) * W + j]) { pe = true; break; }
      }
    }
    if (pf && !pe) res[p] = 1;
    else if (pe && !pf) res[p] = 2;
    else if (!pf && !pe) return null;
    else res[p] = 0;
  }
  return res;
}

// Propagate line solving to a fixed point. seedRows/seedCols start dirty.
// cap is the absolute work cap for this call. Returns 'ok', 'contra'
// (inconsistent) or 'budget' (work cap hit).
function propagate(grid: Int8Array, W: number, H: number, rowClues: number[][], colClues: number[][], seedRows: number[], seedCols: number[], cap: number): string {
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const rq: number[] = [];
  const cq: number[] = [];
  const markR = (r: number) => { if (!rowDirty[r]) { rowDirty[r] = 1; rq.push(r); } };
  const markC = (c: number) => { if (!colDirty[c]) { colDirty[c] = 1; cq.push(c); } };
  for (const r of seedRows) markR(r);
  for (const c of seedCols) markC(c);
  const rowKnown = new Int8Array(W);
  const colKnown = new Int8Array(H);
  while (rq.length || cq.length) {
    while (rq.length) {
      if (work >= cap) return 'budget';
      const r = rq.pop()!;
      rowDirty[r] = 0;
      for (let c = 0; c < W; c++) rowKnown[c] = grid[r * W + c];
      const forced = solveLine(W, rowClues[r], rowKnown);
      if (!forced) return 'contra';
      for (let c = 0; c < W; c++) {
        if (forced[c] !== 0 && grid[r * W + c] === 0) {
          grid[r * W + c] = forced[c];
          markC(c);
        }
      }
    }
    while (cq.length) {
      if (work >= cap) return 'budget';
      const c = cq.pop()!;
      colDirty[c] = 0;
      for (let r = 0; r < H; r++) colKnown[r] = grid[r * W + c];
      const forced = solveLine(H, colClues[c], colKnown);
      if (!forced) return 'contra';
      for (let r = 0; r < H; r++) {
        if (forced[r] !== 0 && grid[r * W + c] === 0) {
          grid[r * W + c] = forced[r];
          markR(r);
        }
      }
    }
  }
  return 'ok';
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
  return true;
}

// Depth-first search with propagation. Picks the unknown cell in the most
// constrained row/column (most known cells). Copies the grid per branch.
function dfs(grid: Int8Array, W: number, H: number, rowClues: number[][], colClues: number[][]): boolean {
  if (stopSearch) return false;
  dfsNodes++;
  const rowK = new Int32Array(H);
  const colK = new Int32Array(W);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    if (grid[r * W + c] !== 0) { rowK[r]++; colK[c]++; }
  }
  let best = -1;
  let bestScore = -1;
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    if (grid[r * W + c] === 0) {
      const s = rowK[r] + colK[c];
      if (s > bestScore) { bestScore = s; best = r * W + c; }
    }
  }
  if (best < 0) return true;
  const r = Math.floor(best / W);
  const c = best % W;
  for (const val of [1, 2]) {
    if (stopSearch) return false;
    const g2 = grid.slice();
    g2[best] = val;
    const st = propagate(g2, W, H, rowClues, colClues, [r], [c], puzzleCap);
    if (st === 'budget') { stopSearch = true; return false; }
    if (st === 'contra') continue;
    if (dfs(g2, W, H, rowClues, colClues)) { grid.set(g2); return true; }
  }
  return false;
}

// Probe unknown cells: try both values on a copy; if one contradicts and the
// other is consistent, the cell is forced in the main grid. Returns the
// number of cells forced. Probes at most MAX_PROBE cells per round, most
// constrained first. A probe that exceeds its small work cap is inconclusive.
const MAX_PROBE = 150;
function probeRound(grid: Int8Array, W: number, H: number, rowClues: number[][], colClues: number[][]): number {
  let forced = 0;
  const rowK = new Int32Array(H);
  const colK = new Int32Array(W);
  const cells: number[] = [];
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) {
    const v = grid[r * W + c];
    if (v !== 0) { rowK[r]++; colK[c]++; }
    else cells.push(r * W + c);
  }
  cells.sort((a, b) => {
    const sa = rowK[Math.floor(a / W)] + colK[a % W];
    const sb = rowK[Math.floor(b / W)] + colK[b % W];
    return sb - sa || a - b;
  });
  const todo = cells.slice(0, MAX_PROBE);
  for (const idx of todo) {
    if (stopSearch) break;
    if (grid[idx] !== 0) continue;
    const r = Math.floor(idx / W);
    const c = idx % W;
    let resF = '';
    let resE = '';
    for (const val of [1, 2]) {
      const g2 = grid.slice();
      g2[idx] = val;
      const cap = Math.min(puzzleCap, work + PROBE_CAP);
      const st = propagate(g2, W, H, rowClues, colClues, [r], [c], cap);
      if (val === 1) resF = st; else resE = st;
      if (work >= puzzleCap) { stopSearch = true; break; }
    }
    if (stopSearch) break;
    if (resF === 'contra' && resE === 'ok') { grid[idx] = 2; forced++; }
    else if (resE === 'contra' && resF === 'ok') { grid[idx] = 1; forced++; }
  }
  return forced;
}

function solvePuzzle(W: number, H: number, rowClues: number[][], colClues: number[][], limit: number): { grid: Int8Array, solved: boolean, hit: boolean, nodes: number } {
  const grid = new Int8Array(W * H);
  puzzleCap = work + limit;
  stopSearch = false;
  dfsNodes = 0;
  const allRows = Array.from({ length: H }, (_, i) => i);
  const allCols = Array.from({ length: W }, (_, i) => i);
  let st = propagate(grid, W, H, rowClues, colClues, allRows, allCols, puzzleCap);
  if (st !== 'ok') return { grid, solved: false, hit: stopSearch, nodes: dfsNodes };
  while (!stopSearch && !isSolved(grid)) {
    const forced = probeRound(grid, W, H, rowClues, colClues);
    if (forced === 0) break;
    console.error(`  probe forced ${forced}`);
    st = propagate(grid, W, H, rowClues, colClues, allRows, allCols, puzzleCap);
    if (st !== 'ok') return { grid, solved: false, hit: stopSearch, nodes: dfsNodes };
  }
  let unk = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unk++;
  console.error(`  unknowns after propagation: ${unk}/${W * H}`);
  if (isSolved(grid)) return { grid, solved: true, hit: stopSearch, nodes: dfsNodes };
  const ok = dfs(grid, W, H, rowClues, colClues);
  return { grid, solved: ok && isSolved(grid), hit: stopSearch, nodes: dfsNodes };
}

// Total work budget for the whole set (line-solve calls), split by puzzle area.
const TOTAL_WORK = 500000;

function parsePuzzle(text: string): { W: number, H: number, rowClues: number[][], colClues: number[][] } {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [W, H] = lines[0]!.split(' ').map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(' ').map(Number));
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  for (let r = 0; r < H!; r++) rowClues.push(clue(lines[1 + r]!));
  for (let c = 0; c < W!; c++) colClues.push(clue(lines[1 + H! + c]!));
  return { W: W!, H: H!, rowClues, colClues };
}

const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
// Dynamic budget: each puzzle gets a share of the REMAINING work proportional
// to its area among the puzzles still to solve, so budget small puzzles do
// not use flows to the large ones.
let remainingArea = puzzles.reduce((a, p) => a + p.W * p.H, 0);
for (const p of puzzles) {
  const limit = Math.max(1000, Math.floor(((TOTAL_WORK - work) * p.W * p.H) / remainingArea));
  remainingArea -= p.W * p.H;
  const before = work;
  const { grid, solved, hit, nodes } = solvePuzzle(p.W, p.H, p.rowClues, p.colClues, limit);
  const rows: string[] = [];
  for (let r = 0; r < p.H; r++) {
    let line = '';
    for (let c = 0; c < p.W; c++) line += grid[r * p.W + c] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUT, p.id), { recursive: true });
  writeFileSync(join(OUT, p.id, 'solution.txt'), rows.join('\n') + '\n');
  console.error(`${p.id} ${p.W}x${p.H} solved=${solved} work=${work - before} limit=${limit} hit=${hit} nodes=${nodes}`);
}
console.error(`total work=${work}`);
