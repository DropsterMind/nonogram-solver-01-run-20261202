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

// ---- Large puzzles: cavity belief propagation + exact search + repair ----
// Each cell sits in exactly two line factors (its row and column), so the
// cavity message into a line is simply the message from the perpendicular
// line. Weighted line DP gives exact factor marginals; beliefs then fix
// confident cells and an exact DFS finishes the rest. If that fails, a
// deterministic min-conflicts repair returns the best grid found.

type BPBuf = {
  F: Float64Array;
  G: Float64Array;
  diff: Float64Array;
  r: Float64Array;
  p: Float64Array;
  fx: Int8Array;
};

function makeBPBuf(maxN: number, maxK: number): BPBuf {
  return {
    F: new Float64Array((maxK + 2) * (maxN + 1)),
    G: new Float64Array((maxK + 2) * (maxN + 1)),
    diff: new Float64Array(maxN + 1),
    r: new Float64Array(maxN),
    p: new Float64Array(maxN),
    fx: new Int8Array(maxN),
  };
}

// Weighted line marginals -> cavity messages (own cavity divided out).
// Returns null on contradiction. With neutral cavity p=0.5 the messages
// are exactly 0/1 on forced cells, which the exact propagator relies on.
function lineMessages(
  clue: number[],
  p: Float64Array,
  fixed: Int8Array,
  n: number,
  buf: BPBuf,
): Float64Array | null {
  const { F, G, diff, r } = buf;
  const k = clue.length;
  const stride = n + 1;
  const prefFixed0 = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    let v = p[i] / (1 - p[i]);
    if (v > 64) v = 64;
    else if (v < 1 / 64) v = 1 / 64;
    r[i] = v;
    prefFixed0[i + 1] = prefFixed0[i] + (fixed[i] === 0 ? 1 : 0);
  }
  const emptyOk = (i: number) => fixed[i] !== 1;
  const fillOk = (s: number, e: number) => prefFixed0[e] - prefFixed0[s] === 0;
  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i] = emptyOk(i - 1) ? F[i - 1] : 0;
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1];
    const base = b * stride;
    const prev = (b - 1) * stride;
    F[base] = 0;
    let prod = 1;
    for (let i = 0; i < len && i < n; i++) prod *= r[i];
    for (let i = 1; i <= n; i++) {
      let val = emptyOk(i - 1) ? F[base + i - 1] : 0;
      const s = i - len;
      if (s >= 0) {
        if (s > 0) prod = (prod / r[s - 1]) * r[i - 1];
        if (fillOk(s, i)) {
          const left =
            s === 0 ? (b === 1 ? 1 : 0) : emptyOk(s - 1) ? F[prev + s - 1] : 0;
          if (left) val += left * prod;
        }
      }
      F[base + i] = val;
    }
  }
  if (!F[k * stride + n]) return null;
  const kbase = k * stride;
  G[kbase + n] = 1;
  for (let i = n - 1; i >= 0; i--)
    G[kbase + i] = emptyOk(i) ? G[kbase + i + 1] : 0;
  for (let b = k - 1; b >= 0; b--) {
    const len = clue[b];
    const base = b * stride;
    const next = (b + 1) * stride;
    G[base + n] = 0;
    let prod = 1;
    for (let i = n - len; i < n; i++) if (i >= 0) prod *= r[i];
    for (let i = n - 1; i >= 0; i--) {
      let val = emptyOk(i) ? G[base + i + 1] : 0;
      const e = i + len;
      if (e <= n) {
        if (e < n) prod = (prod / r[e]) * r[i];
        if (fillOk(i, e)) {
          const right =
            e === n ? (b === k - 1 ? 1 : 0) : emptyOk(e) ? G[next + e + 1] : 0;
          if (right) val += prod * right;
        }
      }
      G[base + i] = val;
    }
  }
  for (let j = 0; j <= n; j++) diff[j] = 0;
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    let prod = 1;
    for (let i = 0; i < len && i < n; i++) prod *= r[i];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (s > 0) prod = (prod / r[s - 1]) * r[e - 1];
      if (!fillOk(s, e)) continue;
      const left =
        s === 0 ? (b === 0 ? 1 : 0) : emptyOk(s - 1) ? F[b * stride + s - 1] : 0;
      if (!left) continue;
      const right =
        e === n
          ? b === k - 1
            ? 1
            : 0
          : emptyOk(e)
            ? G[(b + 1) * stride + e + 1]
            : 0;
      if (!right) continue;
      const w = left * prod * right;
      diff[s] += w;
      diff[e] -= w;
    }
  }
  const out = new Float64Array(n);
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    if (fixed[j] !== -1) {
      out[j] = fixed[j];
      continue;
    }
    let me = 0;
    if (emptyOk(j))
      for (let b = 0; b <= k; b++)
        me += F[b * stride + j] * G[b * stride + j + 1];
    const mf = run;
    if (mf <= 0 && me <= 0) return null;
    if (mf <= 0) {
      out[j] = 0;
      continue;
    }
    if (me <= 0) {
      out[j] = 1;
      continue;
    }
    const odds = mf / (me * r[j]);
    out[j] = odds / (1 + odds);
  }
  return out;
}

function bpBelief(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  buf: BPBuf,
): Float64Array | null {
  const fixed = new Int8Array(W * H).fill(-1);
  const R = new Float64Array(W * H).fill(0.5);
  const C = new Float64Array(W * H).fill(0.5);
  const damping = 0.3;
  let maxChange = 1;
  for (let it = 0; it < 120 && maxChange > 1e-7; it++) {
    maxChange = 0;
    for (let row = 0; row < H; row++) {
      for (let c = 0; c < W; c++) {
        buf.p[c] = C[row * W + c];
        buf.fx[c] = fixed[row * W + c];
      }
      const m = lineMessages(rowClues[row], buf.p, buf.fx, W, buf);
      if (!m) return null;
      for (let c = 0; c < W; c++) {
        const idx = row * W + c;
        const nv = damping * R[idx] + (1 - damping) * m[c];
        maxChange = Math.max(maxChange, Math.abs(nv - R[idx]));
        R[idx] = nv;
      }
    }
    for (let col = 0; col < W; col++) {
      for (let row = 0; row < H; row++) {
        buf.p[row] = R[row * W + col];
        buf.fx[row] = fixed[row * W + col];
      }
      const m = lineMessages(colClues[col], buf.p, buf.fx, H, buf);
      if (!m) return null;
      for (let row = 0; row < H; row++) {
        const idx = row * W + col;
        const nv = damping * C[idx] + (1 - damping) * m[row];
        maxChange = Math.max(maxChange, Math.abs(nv - C[idx]));
        C[idx] = nv;
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const a = R[i] * C[i];
    const b = (1 - R[i]) * (1 - C[i]);
    belief[i] = a / (a + b);
  }
  return belief;
}

// Exact forced-cell propagation with a seeded line queue.
function exactPropagateQ(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  grid: Int8Array,
  seedRows: number[] | null,
  seedCols: number[] | null,
  buf: BPBuf,
): boolean {
  buf.p.fill(0.5);
  const qT: number[] = [];
  const qI: number[] = [];
  const inR = new Uint8Array(H);
  const inC = new Uint8Array(W);
  const push = (t: number, i: number) => {
    if (t === 0 ? inR[i] : inC[i]) return;
    if (t === 0) inR[i] = 1;
    else inC[i] = 1;
    qT.push(t);
    qI.push(i);
  };
  if (!seedRows) for (let i = 0; i < H; i++) push(0, i);
  else for (const i of seedRows) push(0, i);
  if (!seedCols) for (let i = 0; i < W; i++) push(1, i);
  else for (const i of seedCols) push(1, i);
  for (let head = 0; head < qT.length; head++) {
    const t = qT[head];
    const i = qI[head];
    if (t === 0) inR[i] = 0;
    else inC[i] = 0;
    const n = t === 0 ? W : H;
    for (let j = 0; j < n; j++)
      buf.fx[j] = t === 0 ? grid[i * W + j] : grid[j * W + i];
    const m = lineMessages(t === 0 ? rowClues[i] : colClues[i], buf.p, buf.fx, n, buf);
    if (!m) return false;
    for (let j = 0; j < n; j++) {
      const idx = t === 0 ? i * W + j : j * W + i;
      if (grid[idx] === -1 && (m[j] === 0 || m[j] === 1)) {
        grid[idx] = m[j];
        push(t ^ 1, j);
      }
    }
  }
  return true;
}

function exactSearchQ(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  grid: Int8Array,
  belief: Float64Array,
  budget: number,
  buf: BPBuf,
): Int8Array | null {
  let nodes = 0;
  const dfs = (
    g: Int8Array,
    sr: number[] | null,
    sc: number[] | null,
  ): Int8Array | null => {
    if (++nodes > budget) return null;
    if (!exactPropagateQ(W, H, rowClues, colClues, g, sr, sc, buf)) return null;
    let best = -1;
    let bestScore = -1;
    for (let i = 0; i < g.length; i++) {
      if (g[i] !== -1) continue;
      const s = Math.abs(belief[i] - 0.5);
      if (s > bestScore) {
        bestScore = s;
        best = i;
      }
    }
    if (best === -1) return g;
    const order = belief[best] >= 0.5 ? [1, 0] : [0, 1];
    for (const v of order) {
      const copy = g.slice();
      copy[best] = v;
      const out = dfs(copy, [Math.floor(best / W)], [best % W]);
      if (out) return out;
      if (nodes > budget) return null;
    }
    return null;
  };
  return dfs(grid, null, null);
}

// Min-edit line costs: [cost with cell forced 0, forced 1, line minimum].
function lineCosts(
  clue: number[],
  cells: Int8Array,
  n: number,
  buf: BPBuf,
): [Float64Array, Float64Array, number] {
  const { F, G } = buf;
  const k = clue.length;
  const stride = n + 1;
  const INF = 1e9;
  const prefE = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (1 - cells[i]);
  F[0] = 0;
  for (let i = 1; i <= n; i++) F[i] = F[i - 1] + cells[i - 1];
  for (let b = 1; b <= k; b++) {
    const len = clue[b - 1];
    const base = b * stride;
    const prev = (b - 1) * stride;
    F[base] = INF;
    for (let i = 1; i <= n; i++) {
      let val = F[base + i - 1] + cells[i - 1];
      const s = i - len;
      if (s >= 0) {
        const left =
          s === 0 ? (b === 1 ? 0 : INF) : F[prev + s - 1] + cells[s - 1];
        val = Math.min(val, left + (prefE[i] - prefE[s]));
      }
      F[base + i] = val;
    }
  }
  const kbase = k * stride;
  G[kbase + n] = 0;
  for (let i = n - 1; i >= 0; i--) G[kbase + i] = G[kbase + i + 1] + cells[i];
  for (let b = k - 1; b >= 0; b--) {
    const len = clue[b];
    const base = b * stride;
    const next = (b + 1) * stride;
    G[base + n] = INF;
    for (let i = n - 1; i >= 0; i--) {
      let val = G[base + i + 1] + cells[i];
      const e = i + len;
      if (e <= n) {
        const right =
          e === n ? (b === k - 1 ? 0 : INF) : G[next + e + 1] + cells[e];
        val = Math.min(val, prefE[e] - prefE[i] + right);
      }
      G[base + i] = val;
    }
  }
  const cost0 = new Float64Array(n);
  const cost1 = new Float64Array(n).fill(INF);
  for (let j = 0; j < n; j++) {
    let c0 = INF;
    for (let b = 0; b <= k; b++)
      c0 = Math.min(c0, F[b * stride + j] + cells[j] + G[b * stride + j + 1]);
    cost0[j] = c0;
  }
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      const left =
        s === 0 ? (b === 0 ? 0 : INF) : F[b * stride + s - 1] + cells[s - 1];
      const right =
        e === n ? (b === k - 1 ? 0 : INF) : G[(b + 1) * stride + e + 1] + cells[e];
      const base = left + right + (prefE[e] - prefE[s]);
      for (let j = s; j < e; j++) if (base < cost1[j]) cost1[j] = base;
    }
  }
  return [cost0, cost1, F[k * stride + n]];
}

// Deterministic min-conflicts repair on the sum of line min-edit costs,
// recomputing only the flipped cell's row and column each step.
function repairGrid(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
  grid: Int8Array,
  maxSteps: number,
  buf: BPBuf,
): Int8Array {
  let seed = 999;
  const rand = () => {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    seed >>>= 0;
    return seed / 4294967296;
  };
  const cells = new Int8Array(Math.max(W, H));
  const rowC0: Float64Array[] = [];
  const rowC1: Float64Array[] = [];
  const colC0: Float64Array[] = [];
  const colC1: Float64Array[] = [];
  const rowMin = new Float64Array(H);
  const colMin = new Float64Array(W);
  const doRow = (rI: number) => {
    for (let c = 0; c < W; c++) cells[c] = grid[rI * W + c];
    const [c0, c1, mn] = lineCosts(rowClues[rI], cells, W, buf);
    rowC0[rI] = c0;
    rowC1[rI] = c1;
    rowMin[rI] = mn;
  };
  const doCol = (cI: number) => {
    for (let rI = 0; rI < H; rI++) cells[rI] = grid[rI * W + cI];
    const [c0, c1, mn] = lineCosts(colClues[cI], cells, H, buf);
    colC0[cI] = c0;
    colC1[cI] = c1;
    colMin[cI] = mn;
  };
  for (let rI = 0; rI < H; rI++) doRow(rI);
  for (let cI = 0; cI < W; cI++) doCol(cI);
  let cost = 0;
  for (const v of rowMin) cost += v;
  for (const v of colMin) cost += v;
  const tabu = new Int32Array(W * H).fill(-1000000000);
  let best = grid.slice();
  let bestCost = cost;
  let sinceImprove = 0;
  for (let step = 0; step < maxSteps && cost > 0; step++) {
    let bestDelta = Infinity;
    const cand: number[] = [];
    for (let rI = 0; rI < H; rI++)
      for (let cI = 0; cI < W; cI++) {
        if (rowMin[rI] === 0 && colMin[cI] === 0) continue;
        const idx = rI * W + cI;
        const v = grid[idx];
        const rcV = v ? rowC1[rI][cI] : rowC0[rI][cI];
        const rcO = v ? rowC0[rI][cI] : rowC1[rI][cI];
        const ccV = v ? colC1[cI][rI] : colC0[cI][rI];
        const ccO = v ? colC0[cI][rI] : colC1[cI][rI];
        const delta =
          Math.min(rcV + 1, rcO - 1) - rowMin[rI] +
          (Math.min(ccV + 1, ccO - 1) - colMin[cI]);
        if (step - tabu[idx] < 30 && cost + delta >= bestCost) continue;
        if (delta < bestDelta) {
          bestDelta = delta;
          cand.length = 0;
          cand.push(idx);
        } else if (delta === bestDelta) cand.push(idx);
      }
    if (!cand.length) break;
    const pick = cand[Math.floor(rand() * cand.length)];
    const rI = Math.floor(pick / W);
    const cI = pick % W;
    const oldRow = rowMin[rI];
    const oldCol = colMin[cI];
    grid[pick] ^= 1;
    tabu[pick] = step;
    doRow(rI);
    doCol(cI);
    cost += rowMin[rI] - oldRow + (colMin[cI] - oldCol);
    if (cost < bestCost) {
      bestCost = cost;
      best = grid.slice();
      sinceImprove = 0;
    } else if (++sinceImprove > 3000) break;
  }
  return best;
}

function solveLarge(
  W: number,
  H: number,
  rowClues: number[][],
  colClues: number[][],
): Int8Array {
  const maxK = Math.max(
    ...rowClues.map((c) => c.length),
    ...colClues.map((c) => c.length),
  );
  const buf = makeBPBuf(Math.max(W, H), maxK);
  const belief = bpBelief(W, H, rowClues, colClues, buf);
  const rounded = new Int8Array(W * H);
  if (!belief) return rounded;
  for (let i = 0; i < rounded.length; i++)
    rounded[i] = belief[i] >= 0.5 ? 1 : 0;
  const fixed = new Int8Array(W * H).fill(-1);
  for (let i = 0; i < fixed.length; i++)
    if (Math.abs(belief[i] - 0.5) > 0.49) fixed[i] = rounded[i];
  const solved = exactSearchQ(W, H, rowClues, colClues, fixed, belief, 4000, buf);
  if (solved) return solved;
  return repairGrid(W, H, rowClues, colClues, rounded, 8000, buf);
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
    const grid =
      area > 2500
        ? solveLarge(p.W, p.H, p.rowClues, p.colClues)
        : solvePuzzle(p.W, p.H, p.rowClues, p.colClues, cap);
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
