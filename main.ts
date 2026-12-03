// Deterministic nonogram solver: exact line DP propagation + probing + DFS.
// Work is budgeted by line-solve count, never by the clock, so two runs of
// the same set write identical bytes. The budget keeps the whole set far
// below the 60 second wall even on a slower grading server.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
import { join } from "node:path";

type Line = { clue: number[] };

// Scratch buffers shared by every line solve of one puzzle.
class Scratch {
  F: Uint8Array;
  G: Uint8Array;
  prefFilled = new Int16Array(129);
  prefEmpty = new Int16Array(129);
  diff = new Int16Array(129);
  cells = new Int8Array(128);
  possE = new Uint8Array(128);
  possF = new Uint8Array(128);
  constructor(maxN: number, maxK: number) {
    this.F = new Uint8Array((maxK + 1) * (maxN + 1));
    this.G = new Uint8Array((maxK + 1) * (maxN + 1));
  }
}

// Exact line solver in O(n*k): F[b][i] = first b blocks fit in cells
// [0,i); G[b][i] = blocks b.. fit in cells [i,n). Fills possE/possF with
// which values each cell can still take. Returns false on contradiction.
function solveLine(sc: Scratch, n: number, info: Line): boolean {
  const clue = info.clue;
  const k = clue.length;
  const stride = n + 1;
  const { F, G, cells, prefFilled, prefEmpty } = sc;
  prefFilled[0] = 0;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) {
    prefFilled[i + 1] = prefFilled[i] + (cells[i] === 1 ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === 0 ? 1 : 0);
  }
  F[0] = 1;
  for (let i = 1; i <= n; i++)
    F[i] = cells[i - 1] !== 1 && F[i - 1] ? 1 : 0;
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1];
    const base = b * stride;
    const prev = (b - 1) * stride;
    F[base] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = cells[i - 1] !== 1 && F[base + i - 1] === 1;
      const s = i - len;
      if (!ok && s >= 0 && prefEmpty[i] - prefEmpty[s] === 0) {
        ok =
          s === 0
            ? b === 1
            : cells[s - 1] !== 1 && F[prev + s - 1] === 1;
      }
      F[base + i] = ok ? 1 : 0;
    }
  }
  if (!F[k * stride + n]) return false;
  const kbase = k * stride;
  G[kbase + n] = 1;
  for (let i = n - 1; i >= 0; i--)
    G[kbase + i] = cells[i] !== 1 && G[kbase + i + 1] ? 1 : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clue[b];
    const base = b * stride;
    const next = (b + 1) * stride;
    G[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = cells[i] !== 1 && G[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= n && prefEmpty[e] - prefEmpty[i] === 0) {
        ok =
          e === n
            ? b === k - 1
            : cells[e] !== 1 && G[next + e + 1] === 1;
      }
      G[base + i] = ok ? 1 : 0;
    }
  }
  for (let j = 0; j < n; j++) {
    let pe = 0;
    if (cells[j] !== 1) {
      for (let b = 0; b <= k; b++) {
        if (F[b * stride + j] && G[b * stride + j + 1]) {
          pe = 1;
          break;
        }
      }
    }
    sc.possE[j] = pe;
    sc.diff[j] = 0;
  }
  sc.diff[n] = 0;
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (prefEmpty[e] - prefEmpty[s] !== 0) continue;
      const left =
        s === 0 ? b === 0 : cells[s - 1] !== 1 && F[b * stride + s - 1] === 1;
      if (!left) continue;
      const right =
        e === n
          ? b === k - 1
          : cells[e] !== 1 && G[(b + 1) * stride + e + 1] === 1;
      if (!right) continue;
      sc.diff[s]++;
      sc.diff[e]--;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += sc.diff[j];
    sc.possF[j] = run > 0 ? 1 : 0;
  }
  return true;
}

type Ctx = {
  W: number;
  H: number;
  rows: Line[];
  cols: Line[];
  sc: Scratch;
  work: number;
  budget: number;
  exhausted: boolean;
};

// Propagate forced cells from the seeded lines. 0 ok, 1 contradiction,
// 2 work budget exhausted.
function propagate(
  ctx: Ctx,
  grid: Int8Array,
  seedRows: number[] | null,
  seedCols: number[] | null,
): number {
  const { W, H, sc } = ctx;
  const qT = new Int8Array(W + H + 2);
  const qI = new Int16Array(W + H + 2);
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  let head = 0;
  let tail = 0;
  const push = (t: number, i: number) => {
    if (t === 0 ? inR[i] : inC[i]) return;
    if (t === 0) inR[i] = 1;
    else inC[i] = 1;
    qT[tail] = t;
    qI[tail] = i;
    tail = (tail + 1) % qT.length;
  };
  if (seedRows === null) for (let r = 0; r < H; r++) push(0, r);
  else for (const r of seedRows) push(0, r);
  if (seedCols === null) for (let c = 0; c < W; c++) push(1, c);
  else for (const c of seedCols) push(1, c);
  while (head !== tail) {
    const t = qT[head];
    const i = qI[head];
    head = (head + 1) % qT.length;
    if (t === 0) inR[i] = 0;
    else inC[i] = 0;
    if (++ctx.work > ctx.budget) {
      ctx.exhausted = true;
      return 2;
    }
    const n = t === 0 ? W : H;
    for (let j = 0; j < n; j++)
      sc.cells[j] = t === 0 ? grid[i * W + j] : grid[j * W + i];
    if (!solveLine(sc, n, t === 0 ? ctx.rows[i] : ctx.cols[i])) return 1;
    for (let j = 0; j < n; j++) {
      const idx = t === 0 ? i * W + j : j * W + i;
      if (grid[idx] !== -1) continue;
      const pe = sc.possE[j];
      const pf = sc.possF[j];
      if (!pe && !pf) return 1;
      if (pe !== pf) {
        grid[idx] = pf ? 1 : 0;
        push(t ^ 1, j);
      }
    }
  }
  return 0;
}

function unknowns(grid: Int8Array): number {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u++;
  return u;
}

// Failed-literal probing: if assuming a value contradicts, the opposite
// value is forced. Returns 0 ok, 1 contradiction, 2 budget exhausted.
function probe(ctx: Ctx, grid: Int8Array): number {
  const { W } = ctx;
  let changed = true;
  while (changed) {
    changed = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== -1) continue;
      if (ctx.work > ctx.budget) {
        ctx.exhausted = true;
        return 2;
      }
      const r = Math.floor(idx / W);
      const c = idx % W;
      let forced = -1;
      for (const v of [0, 1]) {
        const copy = grid.slice();
        copy[idx] = v;
        const res = propagate(ctx, copy, [r], [c]);
        if (res === 2) return 2;
        if (res === 1) {
          if (forced !== -1) return 1;
          forced = v ^ 1;
        }
      }
      if (forced !== -1) {
        grid[idx] = forced;
        changed = true;
        const res = propagate(ctx, grid, [r], [c]);
        if (res !== 0) return res;
      }
    }
  }
  return 0;
}

function search(
  ctx: Ctx,
  grid: Int8Array,
  seedRows: number[] | null,
  seedCols: number[] | null,
  depth: number,
): Int8Array | null {
  const res = propagate(ctx, grid, seedRows, seedCols);
  if (res !== 0) return null;
  let u = unknowns(grid);
  if (u === 0) return grid;
  // Probe near the root and whenever the frontier is small; deep in the
  // tree plain branching is cheaper per node.
  if (depth <= 2 || u <= 500) {
    const pr = probe(ctx, grid);
    if (pr !== 0) return null;
    u = unknowns(grid);
    if (u === 0) return grid;
  }
  const { W, H } = ctx;
  const rowU = new Int16Array(H);
  const colU = new Int16Array(W);
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++)
      if (grid[r * W + c] === -1) {
        rowU[r]++;
        colU[c]++;
      }
  let best = -1;
  let bestScore = Infinity;
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] !== -1) continue;
      const score = rowU[r] + colU[c];
      if (score < bestScore) {
        bestScore = score;
        best = r * W + c;
      }
    }
  const r = Math.floor(best / W);
  const c = best % W;
  for (const v of [0, 1]) {
    const copy = grid.slice();
    copy[best] = v;
    const out = search(ctx, copy, [r], [c], depth + 1);
    if (out) return out;
    if (ctx.exhausted) return null;
  }
  return null;
}

function solvePuzzle(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  budget: number,
): Int8Array {
  const rows = rowClues.map((clue) => ({ clue }));
  const cols = colClues.map((clue) => ({ clue }));
  const maxK = Math.max(
    ...rowClues.map((c) => c.length),
    ...colClues.map((c) => c.length),
  );
  const ctx: Ctx = {
    W,
    H,
    rows,
    cols,
    sc: new Scratch(Math.max(W, H), maxK),
    work: 0,
    budget,
    exhausted: false,
  };
  const grid = new Int8Array(W * H).fill(-1);
  const solved = search(ctx, grid, null, null, 0);
  if (solved) return solved;
  // Budget exhausted or (impossibly) no solution: answer with the best
  // propagated grid we have, unknowns as empty, still in format.
  const fallback = new Int8Array(W * H).fill(-1);
  ctx.work = 0;
  ctx.budget = 100000;
  ctx.exhausted = false;
  propagate(ctx, fallback, null, null);
  return fallback;
}

function main(): void {
  const inputDir = process.argv[2] ?? "/input";
  const outputDir = process.argv[3] ?? "/output";
  const ids = readdirSync(inputDir)
    .filter((d) => /^i\d+$/.test(d))
    .sort();
  type Puzzle = {
    id: string;
    W: number;
    H: number;
    rowClues: number[][];
    colClues: number[][];
  };
  const puzzles: Puzzle[] = ids.map((id) => {
    const lines = readFileSync(join(inputDir, id, "puzzle.txt"), "utf8")
      .trim()
      .split("\n")
      .map((l) => l.trim());
    const [W, H] = lines[0].split(/\s+/).map(Number);
    const parse = (l: string) =>
      l === "" || l === "0" ? [] : l.split(/\s+/).map(Number);
    return {
      id,
      W,
      H,
      rowClues: lines.slice(1, 1 + H).map(parse),
      colClues: lines.slice(1 + H, 1 + H + W).map(parse),
    };
  });
  // Smallest first so easy instances bank their points; the global work
  // budget is shared, with a per-puzzle cap scaled by area.
  const order = [...puzzles].sort((a, b) => a.W * a.H - b.W * b.H);
  let remaining = 800_000;
  for (const p of order) {
    const area = p.W * p.H;
    const cap = Math.min(
      remaining,
      Math.max(30_000, area * (area <= 2500 ? 40 : 25)),
    );
    const grid = solvePuzzle(p.W, p.H, p.rowClues, p.colClues, cap);
    remaining -= cap;
    let out = "";
    for (let r = 0; r < p.H; r++) {
      for (let c = 0; c < p.W; c++)
        out += grid[r * p.W + c] === 1 ? "#" : ".";
      out += "\n";
    }
    mkdirSync(join(outputDir, p.id), { recursive: true });
    writeFileSync(join(outputDir, p.id, "solution.txt"), out);
  }
}

main();
