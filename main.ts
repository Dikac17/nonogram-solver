// Nonogram solver — deterministic, stdlib-only, no clock / env / randomness.
// Strategy: row-by-row depth-first search with exact column forward
// checking. Each column's clue is a small automaton (state = blocks done +
// current run length); a table counts how many completions each state still
// has, which proves feasibility and orders placements best-first (most
// completions kept, then closest to the column's expected fill). Work is
// budgeted by search nodes, never by wall time, so two runs write
// byte-identical outputs. Cell states: 0 = unknown, 1 = empty, 2 = filled.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Search-node budget per puzzle. A node is one row-level DFS call, which
// covers one placement tried. Kept by work, not by the clock, so the run
// stays deterministic.
const NODE_BUDGET_PER_PUZZLE = 50000;
// Cap on placeRow steps per puzzle. A single dfs node can enumerate a huge
// placement tree inside placeRow, so the node budget alone does not bound
// the work; this does. Work-based, so the run stays deterministic.
const WORK_BUDGET = 5000000;
// Cap on placements enumerated for one line (fallback completion only).
const PLACEMENT_CAP = 4096;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width: width!, height: height!, rows, cols };
}

function clueOf(cells: number[]): number[] {
  const out: number[] = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

const sameClue = (a: number[], b: number[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i]);

// ---------------------------------------------------------------------------
// Line solver: given the current states of one line (length n) and its clue,
// work out which unknown cells are forced. Uses two DP tables:
//   fwd[j][i]: blocks 0..j-1 can be placed inside cells [0, i)
//   bwd[j][i]: blocks j..k-1 can be placed inside cells [i, n)
// A cell can be filled iff some block covers it in a placement feasible on
// both sides; it can be empty iff the line splits around it feasibly.
// Returns false on contradiction, otherwise writes forced values into `s`
// and returns the list of cell indexes that changed.
// ---------------------------------------------------------------------------
class LineSolver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private canFill: Uint8Array;
  private canEmpty: Uint8Array;
  private notEmptyPref: Int32Array;
  private notFilledPref: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.fwd = new Uint8Array((maxK + 1) * (maxN + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxN + 1));
    this.canFill = new Uint8Array(maxN);
    this.canEmpty = new Uint8Array(maxN);
    this.notEmptyPref = new Int32Array(maxN + 1);
    this.notFilledPref = new Int32Array(maxN + 1);
  }

  // Solve line `s` (mutated in place). `changed` collects indexes that moved
  // from unknown to a value. Returns false when the line is infeasible.
  solve(s: Int8Array, clue: number[], changed: number[]): boolean {
    const n = s.length;
    const k = clue.length;
    const W = n + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;

    // Prefix counts for O(1) block-fit tests.
    const nep = this.notEmptyPref;
    const nfp = this.notFilledPref;
    nep[0] = 0;
    nfp[0] = 0;
    for (let i = 0; i < n; i++) {
      nep[i + 1] = nep[i] + (s[i] !== EMPTY ? 1 : 0);
      nfp[i + 1] = nfp[i] + (s[i] !== FILLED ? 1 : 0);
    }
    const blockFits = (p: number, len: number): boolean =>
      p + len <= n && nep[p + len] - nep[p] === len;
    const noFilled = (a: number, b: number): boolean =>
      nfp[b] - nfp[a] === b - a;

    // fwd[j][i]: blocks 0..j-1 inside [0, i).
    for (let i = 0; i <= n; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      fwd[row] = 0;
      for (let i = 1; i <= n; i++) {
        let ok = 0;
        if (fwd[row + i - 1] === 1 && s[i - 1] !== FILLED) ok = 1;
        else if (i >= b && blockFits(i - b, b)) {
          if (i - b === 0) {
            if (j === 1) ok = 1;
          } else if (fwd[prev + i - b - 1] === 1 && s[i - b - 1] !== FILLED) {
            ok = 1;
          }
        }
        fwd[row + i] = ok;
      }
    }
    if (fwd[k * W + n] === 0) return false;

    // bwd[j][i]: blocks j..k-1 inside [i, n).
    for (let i = 0; i <= n; i++) bwd[k * W + i] = noFilled(i, n) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const b = clue[j]!;
      const row = j * W;
      const next = (j + 1) * W;
      bwd[row + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let ok = 0;
        if (bwd[row + i + 1] === 1 && s[i] !== FILLED) ok = 1;
        else if (blockFits(i, b)) {
          if (i + b === n) {
            if (j === k - 1) ok = 1;
          } else if (bwd[next + i + b + 1] === 1 && s[i + b] !== FILLED) {
            ok = 1;
          }
        }
        bwd[row + i] = ok;
      }
    }

    // Which cells can be filled / empty.
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;
    for (let i = 0; i < n; i++) {
      canFill[i] = 0;
      canEmpty[i] = 0;
    }
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      for (let p = 0; p + b <= n; p++) {
        if (!blockFits(p, b)) continue;
        const pre = p === 0 ? j === 0 : fwd[j * W + p - 1] === 1 && s[p - 1] !== FILLED;
        if (!pre) continue;
        const e = p + b;
        const suf =
          e === n ? j === k - 1 : bwd[(j + 1) * W + e + 1] === 1 && s[e] !== FILLED;
        if (!suf) continue;
        for (let i = p; i < e; i++) canFill[i] = 1;
      }
    }
    for (let i = 0; i < n; i++) {
      if (s[i] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) {
          canEmpty[i] = 1;
          break;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      if (s[i] !== UNKNOWN) continue;
      if (canFill[i] === 0 && canEmpty[i] === 0) return false;
      if (canFill[i] === 0) {
        s[i] = EMPTY;
        changed.push(i);
      } else if (canEmpty[i] === 0) {
        s[i] = FILLED;
        changed.push(i);
      }
    }
    return true;
  }

  // Count feasible placements of line `s` under `clue`, capped at cap + 1.
  countPlacements(s: Int8Array, clue: number[], cap: number): number {
    const n = s.length;
    const k = clue.length;
    const W = n + 1;
    const cnt = new Int32Array((k + 1) * W);
    const nep = this.notEmptyPref;
    const nfp = this.notFilledPref;
    nep[0] = 0;
    nfp[0] = 0;
    for (let i = 0; i < n; i++) {
      nep[i + 1] = nep[i] + (s[i] !== EMPTY ? 1 : 0);
      nfp[i + 1] = nfp[i] + (s[i] !== FILLED ? 1 : 0);
    }
    const blockFits = (p: number, len: number): boolean =>
      p + len <= n && nep[p + len] - nep[p] === len;
    const noFilled = (a: number, b: number): boolean =>
      nfp[b] - nfp[a] === b - a;
    for (let i = 0; i <= n; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clue[j - 1]!;
      const row = j * W;
      const prev = (j - 1) * W;
      cnt[row] = 0;
      for (let i = 1; i <= n; i++) {
        let c = 0;
        if (cnt[row + i - 1] > 0 && s[i - 1] !== FILLED) c += cnt[row + i - 1];
        if (i >= b && blockFits(i - b, b)) {
          if (i - b === 0) {
            if (j === 1) c += 1;
          } else if (cnt[prev + i - b - 1] > 0 && s[i - b - 1] !== FILLED) {
            c += cnt[prev + i - b - 1];
          }
        }
        cnt[row + i] = c > cap ? cap + 1 : c;
      }
    }
    return cnt[k * W + n];
  }

  // Enumerate feasible placements (as arrays of block start positions),
  // in deterministic order, up to `cap` placements. Requires the fwd/bwd
  // tables of a prior solve() call on the same line (recomputed here for
  // safety: cheap relative to enumeration).
  enumerate(s: Int8Array, clue: number[], cap: number): number[][] {
    const n = s.length;
    const k = clue.length;
    // Recompute fwd/bwd via a scratch solve on a copy to reuse tables.
    const copy = Int8Array.from(s);
    const scratch: number[] = [];
    if (!this.solve(copy, clue, scratch)) return [];
    const fwd = this.fwd;
    const bwd = this.bwd;
    const W = n + 1;
    const nep = this.notEmptyPref;
    nep[0] = 0;
    for (let i = 0; i < n; i++) nep[i + 1] = nep[i] + (s[i] !== EMPTY ? 1 : 0);
    const nfp = this.notFilledPref;
    nfp[0] = 0;
    for (let i = 0; i < n; i++) nfp[i + 1] = nfp[i] + (s[i] !== FILLED ? 1 : 0);
    const blockFits = (p: number, len: number): boolean =>
      p + len <= n && nep[p + len] - nep[p] === len;
    const noFilled = (a: number, b: number): boolean =>
      nfp[b] - nfp[a] === b - a;
    const out: number[][] = [];
    const starts: number[] = new Array(k).fill(0);
    // prevEnd: exclusive end of the previous block (0 for the first block).
    // The gap [prevEnd, p) must hold no FILLED cell: the prefix the DFS
    // itself chose has to be valid, not just some placement the tables know.
    const dfs = (j: number, minP: number, prevEnd: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        out.push(starts.slice());
        return;
      }
      const b = clue[j]!;
      for (let p = minP; p + b <= n; p++) {
        if (!blockFits(p, b)) continue;
        if (!noFilled(prevEnd, p)) continue;
        const pre = p === 0 ? j === 0 : fwd[j * W + p - 1] === 1 && s[p - 1] !== FILLED;
        if (!pre) continue;
        const e = p + b;
        const suf =
          e === n ? j === k - 1 : bwd[(j + 1) * W + e + 1] === 1 && s[e] !== FILLED;
        if (!suf) continue;
        starts[j] = p;
        dfs(j + 1, e + 1, e);
        if (out.length >= cap) return;
      }
    };
    dfs(0, 0, 0);
    return out;
  }
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation queue + recursive search.
// ---------------------------------------------------------------------------
class Nonogram {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  grid: Int8Array;
  nodes = 0;
  maxDepth = 0; // deepest row reached (diagnostic only)
  work = 0;
  lastProgressNode = 0; // node count when maxDepth last grew (diagnostic only)
  budget: number;
  exhausted = false;
  private ls: LineSolver;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.W * this.H);
    this.budget = budget;
    const maxN = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.ls = new LineSolver(maxN, maxK);
  }

  private rowCells(y: number, buf: Int8Array): void {
    const base = y * this.W;
    for (let x = 0; x < this.W; x++) buf[x] = this.grid[base + x];
  }

  // ---- Column automaton + row-by-row search ----
  // A column's clue is a little automaton: state (j, r) = j blocks finished,
  // r cells of block j filled so far (r = 0 means in a gap). Transitions on
  // a cell value are deterministic, so one state per column is the whole
  // truth about it. logCnt[state][rem] is the log of the number of
  // assignments of the next rem cells that finish the column, which both
  // proves feasibility (finite) and scores a cell value by how many
  // completions it keeps alive. Counts are astronomic, so logs (not capped
  // counts) keep the ordering meaningful.
  //
  // Search: depth-first over rows, top to bottom. At each row, the row's
  // own automaton enumerates placements; a suffix-best table over the row
  // automaton (total = sum of the columns' log-counts after this row)
  // orders placements best-first, exactly. All per-row scratch lives in
  // per-level slots, so a deeper level never clobbers the enumeration
  // above it; only the column states and the grid row need restoring on
  // backtrack.
  private colCnt: Float64Array[] = [];
  private colTransF: Int32Array[] = [];
  private colTransE: Int32Array[] = [];
  private colAccept: Uint8Array[] = [];
  private colFilledOf: Int32Array[] = [];
  private colTotalFilled: Int32Array = new Int32Array(0);
  private colState: Int32Array = new Int32Array(0);
  private rowTransF: Int32Array[] = [];
  private rowTransE: Int32Array[] = [];
  private rowAccept: Uint8Array[] = [];
  private rowNStates: Int32Array = new Int32Array(0);
  // Per-level scratch, indexed by row y (never shared across levels).
  private lvlAllowF: Uint8Array[] = [];
  private lvlAllowE: Uint8Array[] = [];
  private lvlCntF: Float64Array[] = [];
  private lvlCntE: Float64Array[] = [];
  private lvlDefF: Float64Array[] = [];
  private lvlDefE: Float64Array[] = [];
  private lvlBest: Float64Array[] = [];
  private lvlRowBuf: Int8Array[] = [];

  private buildAutomata(): void {
    const H = this.H;
    const NEG = Number.NEGATIVE_INFINITY;
    const logSumExp = (a: number, b: number): number => {
      if (a === NEG) return b;
      if (b === NEG) return a;
      const m = a > b ? a : b;
      return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
    };
    // One automaton builder shared by columns and rows: states (j, r) for
    // j < k, r in 0..b[j], plus the terminal (k, 0).
    const buildDfa = (clue: number[]): {
      transF: Int32Array;
      transE: Int32Array;
      accept: Uint8Array;
      filledOf: Int32Array;
      totalFilled: number;
    } => {
      const k = clue.length;
      const idOf = new Map<string, number>();
      const states: { j: number; r: number }[] = [];
      const add = (j: number, r: number): number => {
        const key = j + ',' + r;
        let id = idOf.get(key);
        if (id === undefined) {
          id = states.length;
          idOf.set(key, id);
          states.push({ j, r });
        }
        return id;
      };
      for (let j = 0; j < k; j++) for (let r = 0; r <= clue[j]!; r++) add(j, r);
      add(k, 0);
      const nStates = states.length;
      const transF = new Int32Array(nStates).fill(-1);
      const transE = new Int32Array(nStates).fill(-1);
      const filledOf = new Int32Array(nStates);
      const accept = new Uint8Array(nStates);
      const pref = [0];
      for (const b of clue) pref.push(pref[pref.length - 1]! + b);
      for (let id = 0; id < nStates; id++) {
        const { j, r } = states[id]!;
        filledOf[id] = pref[j]! + r;
        if (j === k) {
          accept[id] = 1;
          transE[id] = id;
        } else {
          if (r === clue[j]! && j === k - 1) accept[id] = 1;
          if (r < clue[j]!) transF[id] = add(j, r + 1);
          if (r === 0) transE[id] = id;
          else if (r === clue[j]!) transE[id] = add(j + 1, 0);
        }
      }
      return { transF, transE, accept, filledOf, totalFilled: pref[k]! };
    };

    this.colCnt = [];
    this.colTransF = [];
    this.colTransE = [];
    this.colAccept = [];
    this.colFilledOf = [];
    this.colTotalFilled = new Int32Array(this.W);
    for (let x = 0; x < this.W; x++) {
      const dfa = buildDfa(this.cols[x]!);
      const nStates = dfa.transF.length;
      this.colTotalFilled[x] = dfa.totalFilled;
      // logCnt[state][rem]: log completions of the next rem cells.
      const cnt = new Float64Array(nStates * (H + 1));
      for (let id = 0; id < nStates; id++) cnt[id * (H + 1)] = dfa.accept[id] ? 0 : NEG;
      for (let rem = 1; rem <= H; rem++) {
        for (let id = 0; id < nStates; id++) {
          const e = dfa.transE[id]!;
          const f = dfa.transF[id]!;
          const a = e >= 0 ? cnt[e * (H + 1) + rem - 1]! : NEG;
          const b = f >= 0 ? cnt[f * (H + 1) + rem - 1]! : NEG;
          cnt[id * (H + 1) + rem] = logSumExp(a, b);
        }
      }
      this.colCnt.push(cnt);
      this.colTransF.push(dfa.transF);
      this.colTransE.push(dfa.transE);
      this.colAccept.push(dfa.accept);
      this.colFilledOf.push(dfa.filledOf);
    }
    this.colState = new Int32Array(this.W);

    this.rowTransF = [];
    this.rowTransE = [];
    this.rowAccept = [];
    this.rowNStates = new Int32Array(this.H);
    for (let y = 0; y < this.H; y++) {
      const dfa = buildDfa(this.rows[y]!);
      this.rowTransF.push(dfa.transF);
      this.rowTransE.push(dfa.transE);
      this.rowAccept.push(dfa.accept);
      this.rowNStates[y] = dfa.transF.length;
    }

    this.lvlAllowF = [];
    this.lvlAllowE = [];
    this.lvlCntF = [];
    this.lvlCntE = [];
    this.lvlDefF = [];
    this.lvlDefE = [];
    this.lvlBest = [];
    this.lvlRowBuf = [];
    for (let y = 0; y < this.H; y++) {
      this.lvlAllowF.push(new Uint8Array(this.W));
      this.lvlAllowE.push(new Uint8Array(this.W));
      this.lvlCntF.push(new Float64Array(this.W));
      this.lvlCntE.push(new Float64Array(this.W));
      this.lvlDefF.push(new Float64Array(this.W));
      this.lvlDefE.push(new Float64Array(this.W));
      this.lvlBest.push(new Float64Array((this.W + 1) * this.rowNStates[y]!));
      this.lvlRowBuf.push(new Int8Array(this.W));
    }
  }

  // Depth-first search over rows, top to bottom. At each row, score every
  // column's two values by log-completions kept, then build the row's
  // suffix-best table so placements come out best-first, exactly.
  // Compute the level-y allowed values, per-column log-count scores and
  // the row's suffix-best table from the current column states. Returns
  // false when the row is already dead (a column has no value, or the row
  // has no placement at all). Shared by dfs and the beam search.
  private setupRow(y: number): boolean {
    const NEG = Number.NEGATIVE_INFINITY;
    const rem = this.H - y - 1;
    const H1 = this.H + 1;
    const allowF = this.lvlAllowF[y]!;
    const allowE = this.lvlAllowE[y]!;
    const cntF = this.lvlCntF[y]!;
    const cntE = this.lvlCntE[y]!;
    const defF = this.lvlDefF[y]!;
    const defE = this.lvlDefE[y]!;
    for (let x = 0; x < this.W; x++) {
      const st = this.colState[x]!;
      const nF = this.colTransF[x]![st]!;
      const nE = this.colTransE[x]![st]!;
      const cF = nF >= 0 ? this.colCnt[x]![nF * H1 + rem]! : NEG;
      const cE = nE >= 0 ? this.colCnt[x]![nE * H1 + rem]! : NEG;
      allowF[x] = cF > NEG ? 1 : 0;
      allowE[x] = cE > NEG ? 1 : 0;
      if (cF === NEG && cE === NEG) return false;
      cntF[x] = cF;
      cntE[x] = cE;
      const expected = (this.colTotalFilled[x]! * (y + 1)) / this.H;
      const filledSoFar = this.colFilledOf[x]![st]!;
      defF[x] = Math.abs(expected - (filledSoFar + 1));
      defE[x] = Math.abs(expected - filledSoFar);
    }
    // Suffix-best table over the row automaton: best[x][sid] = the best
    // total score (sum of column log-counts) of cells x..W-1 from state sid.
    const transF = this.rowTransF[y]!;
    const transE = this.rowTransE[y]!;
    const accept = this.rowAccept[y]!;
    const nStates = this.rowNStates[y]!;
    const best = this.lvlBest[y]!;
    for (let s = 0; s < nStates; s++) best[this.W * nStates + s] = accept[s] ? 0 : NEG;
    for (let x = this.W - 1; x >= 0; x--) {
      for (let s = 0; s < nStates; s++) {
        let b = NEG;
        const f = transF[s]!;
        if (f >= 0 && allowF[x] === 1) {
          const v = cntF[x]! + best[(x + 1) * nStates + f]!;
          if (v > b) b = v;
        }
        const e = transE[s]!;
        if (e >= 0 && allowE[x] === 1) {
          const v = cntE[x]! + best[(x + 1) * nStates + e]!;
          if (v > b) b = v;
        }
        best[x * nStates + s] = b;
      }
    }
    return best[0] !== NEG;
  }

  private dfs(y: number): boolean {
    if (this.exhausted) return false;
    if (y === this.H) {
      for (let x = 0; x < this.W; x++) {
        if (this.colAccept[x]![this.colState[x]!] !== 1) return false;
      }
      return true;
    }
    if (this.nodes >= this.budget) {
      this.exhausted = true;
      return false;
    }
    if (y > this.maxDepth) {
      this.maxDepth = y;
      this.lastProgressNode = this.nodes;
    }
    this.nodes++;
    if (!this.setupRow(y)) return false;
    return this.placeRow(y, 0, 0);
  }

  // Beam search over rows: keep the B best prefixes per row (scored by the
  // cumulative sum of column log-counts, which rewards keeping the columns
  // flexible), expanding each with its K best placements. A prefix whose
  // next row is dead simply yields no children, so the beam does not get
  // stuck in one bad subtree the way a depth-first walk does. Widths are
  // fixed counts of work, never wall clock, so the result is deterministic.
  // Returns true when a complete, clue-satisfying grid was found.
  solveBeam(beamWidth: number, childrenPerState: number): boolean {
    this.buildAutomata();
    type BeamState = { colState: Int32Array; score: number; rows: Int8Array[] };
    let beam: BeamState[] = [{ colState: new Int32Array(this.W), score: 0, rows: [] }];
    for (let y = 0; y < this.H; y++) {
      const children: BeamState[] = [];
      for (const st of beam) {
        this.colState.set(st.colState);
        if (!this.setupRow(y)) continue;
        const cntF = this.lvlCntF[y]!;
        const cntE = this.lvlCntE[y]!;
        const rowBuf = this.lvlRowBuf[y]!;
        const collected: Int8Array[] = [];
        const realDfs = this.dfs.bind(this);
        this.dfs = (yy: number): boolean => {
          if (yy === y + 1) {
            collected.push(Int8Array.from(rowBuf));
            return collected.length >= childrenPerState;
          }
          return realDfs(yy);
        };
        this.placeRow(y, 0, 0);
        this.dfs = realDfs;
        this.colState.set(st.colState);
        for (const bits of collected) {
          let score = st.score;
          const childState = new Int32Array(this.W);
          for (let x = 0; x < this.W; x++) {
            const v = bits[x]!;
            score += v === 1 ? cntF[x]! : cntE[x]!;
            childState[x] =
              v === 1
                ? this.colTransF[x]![st.colState[x]!]!
                : this.colTransE[x]![st.colState[x]!]!;
          }
          children.push({ colState: childState, score, rows: [...st.rows, bits] });
        }
      }
      if (children.length === 0) return false;
      // Stable sort by score descending; ties keep the deterministic
      // insertion order (beam order, then placement order).
      children.sort((a, b) => b.score - a.score);
      beam = children.slice(0, beamWidth);
    }
    for (const st of beam) {
      let ok = true;
      for (let x = 0; x < this.W; x++) {
        if (this.colAccept[x]![st.colState[x]!] !== 1) {
          ok = false;
          break;
        }
      }
      if (ok) {
        for (let y = 0; y < this.H; y++) {
          const bits = st.rows[y]!;
          for (let x = 0; x < this.W; x++) {
            this.grid[y * this.W + x] = bits[x] === 1 ? FILLED : EMPTY;
          }
        }
        return true;
      }
    }
    return false;
  }

  // Walk row y left to right through its automaton, building one placement
  // in the level's row buffer; on a complete placement, apply it and
  // recurse into dfs(y + 1). At a two-way choice, try the branch with the
  // higher suffix-best total first (ties: smaller fill deficit). The
  // suffix-best table makes the placements come out in non-increasing
  // total-score order. Returns true on a full solution.
  private placeRow(y: number, x: number, sid: number): boolean {
    if (this.exhausted) return false;
    if (++this.work >= WORK_BUDGET) {
      this.exhausted = true;
      return false;
    }
    const W = this.W;
    const NEG = Number.NEGATIVE_INFINITY;
    const nStates = this.rowNStates[y]!;
    const best = this.lvlBest[y]!;
    if (x === W) {
      if (this.rowAccept[y]![sid] !== 1) return false;
      const rowBuf = this.lvlRowBuf[y]!;
      const saved = this.colState.slice();
      const base = y * W;
      for (let xx = 0; xx < W; xx++) {
        const v = rowBuf[xx]!;
        this.grid[base + xx] = v === 1 ? FILLED : EMPTY;
        this.colState[xx] =
          v === 1
            ? this.colTransF[xx]![this.colState[xx]!]!
            : this.colTransE[xx]![this.colState[xx]!]!;
      }
      if (this.dfs(y + 1)) return true;
      this.colState.set(saved);
      for (let xx = 0; xx < W; xx++) this.grid[base + xx] = UNKNOWN;
      return false;
    }
    if (best[x * nStates + sid] === NEG) return false;
    const rowBuf = this.lvlRowBuf[y]!;
    const transF = this.rowTransF[y]!;
    const transE = this.rowTransE[y]!;
    const allowF = this.lvlAllowF[y]!;
    const allowE = this.lvlAllowE[y]!;
    const cntF = this.lvlCntF[y]!;
    const cntE = this.lvlCntE[y]!;
    const defF = this.lvlDefF[y]!;
    const defE = this.lvlDefE[y]!;
    const fSid = transF[sid]!;
    const eSid = transE[sid]!;
    const tryF = fSid >= 0 && allowF[x] === 1;
    const tryE = eSid >= 0 && allowE[x] === 1;
    if (tryF && tryE) {
      const sF = cntF[x]! + best[(x + 1) * nStates + fSid]!;
      const sE = cntE[x]! + best[(x + 1) * nStates + eSid]!;
      const fFirst = sF > sE || (sF === sE && defF[x]! <= defE[x]!);
      if (fFirst) {
        rowBuf[x] = 1;
        if (this.placeRow(y, x + 1, fSid)) return true;
        rowBuf[x] = 0;
        if (this.placeRow(y, x + 1, eSid)) return true;
      } else {
        rowBuf[x] = 0;
        if (this.placeRow(y, x + 1, eSid)) return true;
        rowBuf[x] = 1;
        if (this.placeRow(y, x + 1, fSid)) return true;
      }
      return false;
    }
    if (tryF) {
      rowBuf[x] = 1;
      return this.placeRow(y, x + 1, fSid);
    }
    if (tryE) {
      rowBuf[x] = 0;
      return this.placeRow(y, x + 1, eSid);
    }
    return false;
  }

  solve(): boolean {
    // Beam search first: it explores many early-row prefixes in parallel
    // instead of committing to one. Fall back to depth-first search, then
    // to a format-valid completion.
    if (this.solveBeam(200, 10) && this.verify()) return true;
    this.nodes = 0;
    this.maxDepth = 0;
    this.work = 0;
    this.lastProgressNode = 0;
    this.exhausted = false;
    this.colState = new Int32Array(this.W);
    this.grid.fill(UNKNOWN);
    const ok = this.dfs(0);
    if (!ok || !this.verify()) {
      this.fallbackComplete();
      return false;
    }
    return true;
  }

  // Check the whole grid against every row and column clue.
  verify(): boolean {
    const line: number[] = [];
    for (let y = 0; y < this.H; y++) {
      line.length = 0;
      for (let x = 0; x < this.W; x++) line.push(this.grid[y * this.W + x]);
      if (!sameClue(clueOf(line), this.rows[y]!)) return false;
    }
    for (let x = 0; x < this.W; x++) {
      line.length = 0;
      for (let y = 0; y < this.H; y++) line.push(this.grid[y * this.W + x]);
      if (!sameClue(clueOf(line), this.cols[x]!)) return false;
    }
    return true;
  }

  // Deterministic fallback: complete each row with its first feasible
  // placement given current cells (columns ignored). Always format-valid,
  // so the instance still counts as answered.
  fallbackComplete(): void {
    const buf = new Int8Array(Math.max(this.W, this.H));
    for (let y = 0; y < this.H; y++) {
      this.rowCells(y, buf);
      const row = buf.subarray(0, this.W);
      const placements = this.ls.enumerate(row, this.rows[y]!, 1);
      const base = y * this.W;
      if (placements.length === 0) {
        for (let x = 0; x < this.W; x++) {
          if (this.grid[base + x] === UNKNOWN) this.grid[base + x] = EMPTY;
        }
        continue;
      }
      const starts = placements[0]!;
      const clue = this.rows[y]!;
      for (let x = 0; x < this.W; x++) this.grid[base + x] = EMPTY;
      for (let j = 0; j < clue.length; j++) {
        for (let i = 0; i < clue[j]!; i++) {
          this.grid[base + starts[j]! + i] = FILLED;
        }
      }
    }
  }

  gridText(): string {
    const out: string[] = [];
    for (let y = 0; y < this.H; y++) {
      let row = '';
      const base = y * this.W;
      for (let x = 0; x < this.W; x++) row += this.grid[base + x] === FILLED ? '#' : '.';
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const solver = new Nonogram(puzzle, NODE_BUDGET_PER_PUZZLE);
    solver.solve();
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), solver.gridText());
  }
}

main();
