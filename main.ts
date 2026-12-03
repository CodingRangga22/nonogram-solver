// Nonogram solver: exact line solving by dynamic programming over block placements,
// constraint propagation across rows and columns to a fixed point, then depth-first
// search with propagation at every node and full backtracking. The search branches
// on the most constrained line it can find: when that line has few completions
// left, each of its completions is tried in turn; otherwise it branches on the
// line's most one-sided cell, the cell the line's own completions agree on most,
// trying the majority value first.
//
// Each line is modelled as a small automaton: gap states between blocks and
// in-block states for every block offset. A forward pass marks the states reachable
// from the line's start under the cells fixed so far; a backward pass marks the
// states that can still reach an accepting end. A cell that no surviving path fills
// is empty in every completion, a cell no surviving path leaves empty is filled in
// every completion, and a cell with no surviving path at all proves the line
// contradictory. That is exact line solving: it finds every cell the line alone
// decides. Counting the automaton's paths instead of just marking them gives the
// number of completions a line has left and how they vote on each of its cells,
// which drives the branching choice.
//
// The search never reads the clock: it is bounded by a fixed node budget, so two
// executions of the program always write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------- puzzles

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].split(' ');
  const width = Number(head[0]);
  const height = Number(head[1]);
  const clue = (s) => {
    const t = s.trim();
    return t === '0' ? [] : t.split(' ').map(Number);
  };
  const rows = [];
  for (let i = 0; i < height; i++) rows.push(clue(lines[1 + i]));
  const cols = [];
  for (let i = 0; i < width; i++) cols.push(clue(lines[1 + height + i]));
  return { width, height, rows, cols };
}

// ------------------------------------------------------- line automaton

// States: gap[j] for j = 0..k (j blocks fully placed, separator satisfied) and
// blk[j][t] for t = 1..blocks[j] (t cells of block j placed). From a gap state an
// empty cell loops and a filled cell starts the next block; inside a block a
// filled cell must continue it until its length is met, then an empty cell moves
// to the next gap. Accepting ends: the final gap, or the last block ending flush
// with the line's end.
function buildLine(blocks) {
  const k = blocks.length;
  const gap = new Int32Array(k + 1);
  const blk = [];
  let S = 0;
  for (let j = 0; j <= k; j++) gap[j] = S++;
  for (let j = 0; j < k; j++) {
    const a = new Int32Array(blocks[j] + 1);
    for (let t = 1; t <= blocks[j]; t++) a[t] = S++;
    blk.push(a);
  }
  const fillNext = new Int32Array(S).fill(-1);
  const emptyNext = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) {
    emptyNext[gap[j]] = gap[j];
    if (j < k) fillNext[gap[j]] = blk[j][1];
  }
  for (let j = 0; j < k; j++) {
    for (let t = 1; t <= blocks[j]; t++) {
      if (t < blocks[j]) fillNext[blk[j][t]] = blk[j][t + 1];
      else emptyNext[blk[j][t]] = gap[j + 1];
    }
  }
  accept[gap[k]] = 1;
  if (k > 0) accept[blk[k - 1][blocks[k - 1]]] = 1;
  return { S, start: gap[0], fillNext, emptyNext, accept };
}

// Scratch tables, sized for the largest line this program can meet (70 cells and
// at most 72 automaton states; generous margins cost nothing).
const MAXN = 72;
const MAXS = 160;
const FWD = new Uint8Array((MAXN + 1) * MAXS);
const BWD = new Uint8Array((MAXN + 1) * MAXS);
const FCNT = new Float64Array((MAXN + 1) * MAXS);
const BCNT = new Float64Array((MAXN + 1) * MAXS);

// Fill the forward and backward reachability tables for a line's current cells.
// Returns false when the line has no completion at all.
function fillTables(line, cells, n) {
  const S = line.S;
  const fillNext = line.fillNext;
  const emptyNext = line.emptyNext;
  FWD.fill(0, 0, (n + 1) * S);
  FWD[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    const base = i * S;
    const nb = (i + 1) * S;
    if (v !== EMPTY) {
      for (let s = 0; s < S; s++) {
        if (FWD[base + s]) {
          const t = fillNext[s];
          if (t >= 0) FWD[nb + t] = 1;
        }
      }
    }
    if (v !== FILLED) {
      for (let s = 0; s < S; s++) {
        if (FWD[base + s]) {
          const t = emptyNext[s];
          if (t >= 0) FWD[nb + t] = 1;
        }
      }
    }
  }
  BWD.fill(0, 0, (n + 1) * S);
  const last = n * S;
  for (let s = 0; s < S; s++) if (line.accept[s]) BWD[last + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i];
    const base = i * S;
    const nb = (i + 1) * S;
    const canF = v !== EMPTY;
    const canE = v !== FILLED;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (canF) {
        const t = fillNext[s];
        if (t >= 0 && BWD[nb + t]) ok = 1;
      }
      if (!ok && canE) {
        const t = emptyNext[s];
        if (t >= 0 && BWD[nb + t]) ok = 1;
      }
      BWD[base + s] = ok;
    }
  }
  return BWD[line.start] === 1;
}

// Solve one line exactly against its current cells (-1 unknown, 0 empty, 1
// filled). Newly decided cells are written back into `cells`. Returns the number
// of cells changed, or -1 when the line has no completion.
function solveLine(line, cells, n) {
  if (!fillTables(line, cells, n)) return -1;
  const S = line.S;
  const fillNext = line.fillNext;
  const emptyNext = line.emptyNext;
  let changes = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const base = i * S;
    const nb = (i + 1) * S;
    let canF = 0;
    let canE = 0;
    for (let s = 0; s < S; s++) {
      if (!FWD[base + s]) continue;
      const tf = fillNext[s];
      if (tf >= 0 && BWD[nb + tf]) canF = 1;
      const te = emptyNext[s];
      if (te >= 0 && BWD[nb + te]) canE = 1;
      if (canF && canE) break;
    }
    if (!canF && !canE) return -1;
    if (canF && !canE) {
      cells[i] = FILLED;
      changes++;
    } else if (canE && !canF) {
      cells[i] = EMPTY;
      changes++;
    }
  }
  return changes;
}

// Count a line's completions under its current cells by counting automaton
// paths forward and backward, every count capped at `cap` (the answers are
// exact below the cap and "cap or more" at it). Writes the total into
// countOut.total and, for each cell, the number of completions that fill it
// into countOut.fill. The branching heuristics only ever compare these
// numbers, so the cap never changes what propagation decides.
function countLine(line, cells, n, cap, countOut) {
  const S = line.S;
  const fillNext = line.fillNext;
  const emptyNext = line.emptyNext;
  FCNT.fill(0, 0, (n + 1) * S);
  FCNT[line.start] = 1;
  for (let i = 0; i < n; i++) {
    const v = cells[i];
    const base = i * S;
    const nb = (i + 1) * S;
    if (v !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const c = FCNT[base + s];
        if (c > 0) {
          const t = fillNext[s];
          if (t >= 0) {
            const nv = FCNT[nb + t] + c;
            FCNT[nb + t] = nv > cap ? cap : nv;
          }
        }
      }
    }
    if (v !== FILLED) {
      for (let s = 0; s < S; s++) {
        const c = FCNT[base + s];
        if (c > 0) {
          const t = emptyNext[s];
          if (t >= 0) {
            const nv = FCNT[nb + t] + c;
            FCNT[nb + t] = nv > cap ? cap : nv;
          }
        }
      }
    }
  }
  BCNT.fill(0, 0, (n + 1) * S);
  const last = n * S;
  for (let s = 0; s < S; s++) if (line.accept[s]) BCNT[last + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i];
    const base = i * S;
    const nb = (i + 1) * S;
    if (v !== EMPTY) {
      for (let s = 0; s < S; s++) {
        const t = fillNext[s];
        if (t >= 0) {
          const c = BCNT[nb + t];
          if (c > 0) {
            const nv = BCNT[base + s] + c;
            BCNT[base + s] = nv > cap ? cap : nv;
          }
        }
      }
    }
    if (v !== FILLED) {
      for (let s = 0; s < S; s++) {
        const t = emptyNext[s];
        if (t >= 0) {
          const c = BCNT[nb + t];
          if (c > 0) {
            const nv = BCNT[base + s] + c;
            BCNT[base + s] = nv > cap ? cap : nv;
          }
        }
      }
    }
  }
  let total = 0;
  for (let s = 0; s < S; s++) {
    if (line.accept[s]) {
      total += FCNT[last + s];
      if (total > cap) total = cap;
    }
  }
  countOut.total = total;
  const fill = countOut.fill;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) {
      fill[i] = cells[i] === FILLED ? total : 0;
      continue;
    }
    const base = i * S;
    const nb = (i + 1) * S;
    let f = 0;
    for (let s = 0; s < S; s++) {
      const c = FCNT[base + s];
      if (c > 0) {
        const t = fillNext[s];
        if (t >= 0) {
          f += c * BCNT[nb + t];
          if (f > cap) {
            f = cap;
            break;
          }
        }
      }
    }
    fill[i] = f;
  }
}

// ---------------------------------------------------------------- solver

// Work budgets, in search nodes: deterministic caps, never a clock. Each
// puzzle gets its own cap so one hard puzzle cannot starve the rest, and a
// shared cap bounds the whole set. A node's cost grows with the board, so
// the per-puzzle cap shrinks as the area grows; the tiers below are sized
// from practice runs so the whole set finishes far inside its wall.
const NODE_BUDGET_TOTAL = 6000;
// Branch on a line's whole completions when it has at most this many left.
const LINE_BRANCH_LIMIT = 48;

function solvePuzzle(p, budget) {
  budget.aborted = false;
  const W = p.width;
  const H = p.height;
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const rowLines = p.rows.map(buildLine);
  const colLines = p.cols.map(buildLine);
  const nLines = H + W;
  const maxLine = Math.max(W, H);
  const lineCells = new Int8Array(maxLine);
  const prevCells = new Int8Array(maxLine);
  const trail = new Int32Array(W * H);
  let trailLen = 0;
  const inQueue = new Uint8Array(nLines);
  // A line re-enters the queue each time a crossing cell changes, so one
  // propagation can enqueue up to one line per changed cell plus the seeds.
  const queue = new Int32Array(2 * nLines + W * H + 8);
  let qHead = 0;
  let qTail = 0;
  const patterns = [];
  for (let i = 0; i < LINE_BRANCH_LIMIT; i++) patterns.push(new Int8Array(maxLine));

  function enqueue(li) {
    if (!inQueue[li]) {
      inQueue[li] = 1;
      queue[qTail++] = li;
    }
  }

  function gatherLine(li) {
    if (li < H) {
      const base = li * W;
      for (let i = 0; i < W; i++) lineCells[i] = grid[base + i];
      return W;
    }
    const c = li - H;
    for (let i = 0; i < H; i++) lineCells[i] = grid[i * W + c];
    return H;
  }

  // Run one line against the grid. On a decided cell, record it on the trail and
  // queue the crossing line. Returns false on contradiction.
  function applyLine(li) {
    const isRow = li < H;
    const line = isRow ? rowLines[li] : colLines[li - H];
    const n = gatherLine(li);
    for (let i = 0; i < n; i++) prevCells[i] = lineCells[i];
    if (solveLine(line, lineCells, n) < 0) return false;
    for (let i = 0; i < n; i++) {
      if (lineCells[i] === prevCells[i]) continue;
      let idx;
      if (isRow) idx = li * W + i;
      else idx = i * W + (li - H);
      grid[idx] = lineCells[i];
      trail[trailLen++] = idx;
      enqueue(isRow ? H + i : i);
    }
    return true;
  }

  function propagate() {
    // Compact the pending seeds to the front on entry, so the indices stay
    // bounded however many propagations the search runs: within one run the
    // writes stay below the seeded lines plus one per cell this run decides.
    if (qHead > 0) {
      queue.copyWithin(0, qHead, qTail);
      qTail -= qHead;
      qHead = 0;
    }
    while (qHead < qTail) {
      const li = queue[qHead++];
      inQueue[li] = 0;
      if (!applyLine(li)) return false;
    }
    return true;
  }

  function undoTo(snap) {
    while (trailLen > snap) grid[trail[--trailLen]] = UNKNOWN;
    qHead = 0;
    qTail = 0;
    inQueue.fill(0);
  }

  function setCell(idx, v, r, c) {
    grid[idx] = v;
    trail[trailLen++] = idx;
    enqueue(r);
    enqueue(H + c);
  }

  // Enumerate a line's completions into `patterns` by walking the surviving
  // automaton paths, filled transitions first. The line's reachability tables
  // must be filled for its current cells. Returns the number of completions
  // found, at most LINE_BRANCH_LIMIT.
  function enumerateLine(line, cells, n) {
    const S = line.S;
    const fillNext = line.fillNext;
    const emptyNext = line.emptyNext;
    let found = 0;
    const cur = new Int8Array(n);
    function walk(i, s) {
      if (found >= LINE_BRANCH_LIMIT) return;
      if (i === n) {
        if (line.accept[s]) {
          patterns[found].set(cur.subarray(0, n));
          found++;
        }
        return;
      }
      const v = cells[i];
      const base = i * S;
      const nb = (i + 1) * S;
      if (!FWD[base + s]) return;
      if (v !== EMPTY) {
        const t = fillNext[s];
        if (t >= 0 && BWD[nb + t]) {
          cur[i] = FILLED;
          walk(i + 1, t);
        }
      }
      if (v !== FILLED) {
        const t = emptyNext[s];
        if (t >= 0 && BWD[nb + t]) {
          cur[i] = EMPTY;
          walk(i + 1, t);
        }
      }
    }
    walk(0, line.start);
    return found;
  }

  const rowBlockSum = p.rows.map((cl) => cl.reduce((a, b) => a + b, 0));
  const colBlockSum = p.cols.map((cl) => cl.reduce((a, b) => a + b, 0));

  const lineUnknown = new Int32Array(nLines);
  const candCount = { total: 0, fill: new Float64Array(maxLine) };
  const winCount = { total: 0, fill: new Float64Array(maxLine) };
  // How many of the tightest lines get an exact completion count per node.
  const CANDIDATES = 6;
  // Counting cap: far above any count the branching compares exactly.
  const COUNT_CAP = 1000000;

  function search() {
    if (budget.used > budget.limit) {
      budget.aborted = true;
      return false;
    }
    budget.used++;
    while (true) {
      // Per-line unknown counts from one grid scan.
      lineUnknown.fill(0);
      let anyUnknown = false;
      for (let r = 0; r < H; r++) {
        const base = r * W;
        for (let c = 0; c < W; c++) {
          if (grid[base + c] === UNKNOWN) {
            lineUnknown[r]++;
            lineUnknown[H + c]++;
            anyUnknown = true;
          }
        }
      }
      if (!anyUnknown) return true;
      // Candidate lines: the fewest unknowns first, ties to the line whose
      // blocks fill more of it. Count completions exactly for the first few
      // candidates and keep the line with the fewest completions.
      const order = [];
      for (let li = 0; li < nLines; li++) if (lineUnknown[li] > 0) order.push(li);
      order.sort((a, b) => {
        const d = lineUnknown[a] - lineUnknown[b];
        if (d !== 0) return d;
        const sa = a < H ? rowBlockSum[a] : colBlockSum[a - H];
        const sb = b < H ? rowBlockSum[b] : colBlockSum[b - H];
        return sb - sa;
      });
      let bestLine = -1;
      let bestCount = Infinity;
      const tried = Math.min(CANDIDATES, order.length);
      for (let t = 0; t < tried; t++) {
        const li = order[t];
        const n = gatherLine(li);
        const line = li < H ? rowLines[li] : colLines[li - H];
        countLine(line, lineCells, n, COUNT_CAP, candCount);
        if (candCount.total < bestCount) {
          bestCount = candCount.total;
          bestLine = li;
          if (bestCount <= 2) break;
        }
      }
      const isRow = bestLine < H;
      const line = isRow ? rowLines[bestLine] : colLines[bestLine - H];
      const n = gatherLine(bestLine);
      if (bestCount <= LINE_BRANCH_LIMIT) {
      // Branch on the line's whole completions. The enumerated patterns are
      // copied out first: the shared pattern buffers are reused by the
      // recursive calls below, which would overwrite them mid-loop.
      if (!fillTables(line, lineCells, n)) return false;
      const found = enumerateLine(line, lineCells, n);
      const pats = [];
      for (let pi = 0; pi < found; pi++) pats.push(patterns[pi].slice(0, n));
      for (let pi = 0; pi < found; pi++) {
        const snap = trailLen;
        const pat = pats[pi];
        for (let i = 0; i < n; i++) {
          let idx;
          let r;
          let c;
          if (isRow) {
            idx = bestLine * W + i;
            r = bestLine;
            c = i;
          } else {
            idx = i * W + (bestLine - H);
            r = i;
            c = bestLine - H;
          }
          if (grid[idx] === UNKNOWN) setCell(idx, pat[i], r, c);
        }
        if (propagate() && search()) return true;
        undoTo(snap);
        if (budget.aborted) return false;
      }
      return false;
    }
      // The best line still has many completions: branch on its most
      // one-sided unknown cell, the one its completions agree on most, and
      // try the majority value first. On a board with many solutions the
      // majority value is usually right, and when it is wrong the minority
      // branch is refuted quickly by propagation.
      countLine(line, lineCells, n, COUNT_CAP, winCount);
      const total = winCount.total;
      let bestI = -1;
      let bestBias = -1;
      let bestFirst = FILLED;
      for (let i = 0; i < n; i++) {
        if (lineCells[i] !== UNKNOWN) continue;
        const f = winCount.fill[i];
        const bias = Math.abs(2 * f - total);
        if (bias > bestBias) {
          bestBias = bias;
          bestI = i;
          bestFirst = 2 * f >= total ? FILLED : EMPTY;
        }
      }
      let bestR;
      let bestC;
      if (isRow) {
        bestR = bestLine;
        bestC = bestI;
      } else {
        bestR = bestI;
        bestC = bestLine - H;
      }
      const bestIdx = bestR * W + bestC;
      for (let t = 0; t < 2; t++) {
        const v = t === 0 ? bestFirst : 1 - bestFirst;
        const snap = trailLen;
        setCell(bestIdx, v, bestR, bestC);
        if (propagate() && search()) return true;
        undoTo(snap);
        if (budget.aborted) return false;
      }
      return false;
    }
  }

  for (let li = 0; li < nLines; li++) enqueue(li);
  let solved = false;
  if (propagate()) solved = search();
  if (!solved) {
    // The budget ran out (the puzzles are guaranteed solvable, so this is not
    // expected): answer with the most determined grid reached, unknowns empty,
    // in the stated format all the same.
    for (let li = 0; li < nLines; li++) enqueue(li);
    propagate();
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  }
  return grid;
}

// ------------------------------------------------------------------ main

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const budget = { used: 0, limit: 0, aborted: false };
const ids = readdirSync(INPUT_DIR).sort();
const puzzles = ids.map((id) => ({
  id,
  p: parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8')),
}));
// Smallest first: the cheap puzzles are banked before the expensive ones get
// their share of the shared budget.
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);
for (const { id, p } of puzzles) {
  const area = p.width * p.height;
  const cap = area <= 1200 ? 2500 : area <= 2600 ? 1200 : 200;
  budget.limit = Math.min(budget.used + cap, NODE_BUDGET_TOTAL);
  const grid = solvePuzzle(p, budget);
  const out = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    const base = r * p.width;
    for (let c = 0; c < p.width; c++) line += grid[base + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
}
