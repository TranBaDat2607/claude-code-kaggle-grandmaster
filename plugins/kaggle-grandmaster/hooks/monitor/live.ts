import type { CurveLive, LiveStats, Progress, Sample } from '../../types'
import type { Reading } from './kaggle'

/** Samples a sparkline draws from: when more arrive, neighbours are merged, so they stay evenly spaced over the run. */
export const HISTORY_MAX = 96
const TAIL_MAX = 3

const num = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined)
const STEP_KEYS = ['step', 'global_step', 'iter', 'iteration', 'batch']
const TOTAL_KEYS = ['of', 'total', 'steps', 'total_steps', 'max_steps', 'num_steps', 'num_training_steps']
const EPOCH_TOTAL_KEYS = ['epochs', 'num_epochs', 'max_epochs', 'n_epochs']
const TQDM_RE = /(?:^|\s)([^|:]{0,40}?)[:\s]*\d{1,3}%\|[^|]*\|\s*(\d+)\/(\d+)\b/
const COUNT_RE = (word: string) => new RegExp(`\\b(${word})\\s*[:=#]?\\s*\\[?\\s*(\\d+)\\s*/\\s*(\\d+)\\b`, 'i')
const WORDS = ['step|iter(?:ation)?|batch', 'epoch', 'fold']

/** Kaggle's step after a script or notebook has run: the notebook converted to HTML for its viewer, then the outputs
 * saved. (The run itself starts with a conversion `to notebook`.) */
export const SCRIPT_END_RE = /\[NbConvertApp\]\s+(?:Converting notebook\s+\S+\s+to\s+html\b|Writing\s+\d+\s+bytes\s+to\s+__results__\.html)/i
/** nbconvert or papermill stopping the run on a cell's error. */
/** The line the kgkit runner and the monitor cell print when they stop a session on a machine with too few GPUs. */
export const BAD_MACHINE_RE = /KG_BAD_MACHINE: (\S+) promises (\d+) GPUs?, nvidia-smi lists (\d+)/
export const NO_CUDA_RE = /No CUDA GPUs are available/

const gpusText = (n: number) => `${n} GPU${n === 1 ? '' : 's'}`

/** What a reading or a log line shows is wrong with the session's machine (the rule of kgkit.gpu.machine_problem). */
export function machineOf(r: Reading | undefined, line?: string): string | undefined {
  if (r?.gpus && r.want && r.gpus.length < r.want) return `the session got ${gpusText(r.gpus.length)} where its shape promises ${r.want}`
  if (line === undefined) return undefined
  const m = BAD_MACHINE_RE.exec(line)
  if (m) return `the session got ${gpusText(Number(m[3]))} where ${m[1]} promises ${m[2]}`
  return NO_CUDA_RE.test(line) ? 'a process of the kernel found no GPU (No CUDA GPUs are available)' : undefined
}

export const SCRIPT_ERROR_RE = /\b(?:CellExecutionError|PapermillExecutionError)\b|\[NbConvertApp\]\s+ERROR\b/

/** Where one log line says the training is: a JSON record with step/of or epoch/epochs, a tqdm bar, or
 * `step 820/858`, `epoch 3/10`, `fold 2/5`. undefined when it says nothing countable. */
export function parseProgress(line: string): Progress | undefined {
  const open = line.indexOf('{')
  const close = line.lastIndexOf('}')
  if (open >= 0 && close > open) {
    try {
      const j = JSON.parse(line.slice(open, close + 1)) as Record<string, unknown>
      const epoch = num(j.epoch)
      const step = STEP_KEYS.map(k => num(j[k])).find(v => v !== undefined)
      const total = TOTAL_KEYS.map(k => num(j[k])).find(v => v !== undefined)
      if (step !== undefined && total) return { label: 'step', done: step, total, ...(epoch !== undefined ? { epoch } : {}) }
      const epochs = EPOCH_TOTAL_KEYS.map(k => num(j[k])).find(v => v !== undefined)
      if (epoch !== undefined && epochs) return { label: 'epoch', done: epoch, total: epochs }
    } catch {
      // not JSON: read it as text
    }
  }
  const bar = TQDM_RE.exec(line)
  if (bar) {
    const total = Number(bar[3])
    if (total > 0) return { label: (bar[1] ?? '').trim().replace(/\s+/g, ' ') || 'step', done: Number(bar[2]), total }
  }
  for (const word of WORDS) {
    const m = COUNT_RE(word).exec(line)
    if (m && Number(m[3]) > 0) return { label: (m[1] ?? word).toLowerCase(), done: Number(m[2]), total: Number(m[3]) }
  }
  return undefined
}

// ----------------------------------------------------------------------------- training curves ([kgcurve] lines)
const CURVE_TAG = '[kgcurve] '
/** Training-loss values a curve keeps: when more arrive, neighbours are averaged. */
export const LOSS_MAX = 96
const EVALS_MAX = 400

const group = (j: Record<string, unknown>, g: string): Record<string, unknown> | undefined => {
  const v = j[g]
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined
}

/** The JSON a `[kgcurve]` line carries (kgkit.curves.Trace._echo), or undefined for any other line. */
export function parseKgcurve(line: string): Record<string, unknown> | undefined {
  const at = line.indexOf(CURVE_TAG)
  if (at < 0) return undefined
  try {
    const j = JSON.parse(line.slice(at + CURVE_TAG.length).trim()) as unknown
    return j && typeof j === 'object' && !Array.isArray(j) && num((j as Record<string, unknown>).x) !== undefined
      ? (j as Record<string, unknown>)
      : undefined
  } catch {
    return undefined
  }
}

/** Adds one `[kgcurve]` record to the curves of a log, by fold. */
export function addCurvePoint(curves: CurveLive[], j: Record<string, unknown>): void {
  const fold = num(j.f) ?? null
  let c = curves.find(x => x.fold === fold)
  const m = typeof j.m === 'string' && j.m ? j.m : undefined
  if (!c) {
    c = { fold, unit: typeof j.u === 'string' ? j.u : 'epoch', metric: m ?? 'loss', hi: m ? j.hi !== 0 : false, pts: [], loss: [], nanSteps: 0 }
    const of = num(j.of)
    if (of) c.of = of
    curves.push(c)
    curves.sort((a, b) => (a.fold ?? -1) - (b.fold ?? -1))
  }
  const train = group(j, 'train')
  const val = group(j, 'val')
  const health = group(j, 'health')
  const loss = num(train?.loss)
  if (loss !== undefined) {
    c.loss.push(loss)
    if (c.loss.length > LOSS_MAX) {
      const thinned: number[] = []
      for (let i = 0; i + 1 < c.loss.length; i += 2) thinned.push((c.loss[i]! + c.loss[i + 1]!) / 2)
      if (c.loss.length % 2) thinned.push(c.loss[c.loss.length - 1]!)
      c.loss = thinned
    }
  }
  c.nanSteps += num(health?.nan_steps) ?? 0
  if (j.live) return
  const x = num(j.x)!
  const v = m ? (num(val?.[m]) ?? num(group(j, 'select')?.[m])) : num(val?.loss)
  // a resumed fold re-evaluates from its checkpoint: what came after it is replaced
  c.pts = c.pts.filter(p => p[0] < x)
  if (v !== undefined) c.pts.push([x, v])
  if (c.pts.length > EVALS_MAX) c.pts = c.pts.filter((_, i) => i % 2 === 0 || i === c!.pts.length - 1)
  const vl = num(val?.loss)
  if (vl !== undefined) c.valLoss = vl
  const ref = num(j.ref)
  if (ref !== undefined) c.ref = ref
  else delete c.ref
}

export type CurveState = {
  /** rising, flat, past its peak (beyond the curve's own noise), or too few evaluations to tell. */
  shape: 'rising' | 'flat' | 'past_peak' | 'early'
  /** The newest value, the best one and where it was. */
  last?: [number, number]
  best?: [number, number]
  /** How far a change must go to count: three times the curve's jitter (the spread around its neighbours' line). */
  tol: number
  /** Health flags: non-finite losses, a training loss that diverges. */
  health: ('nan' | 'diverged')[]
}

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b)
  const m = s.length >> 1
  return s.length ? (s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2) : 0
}

/** What a running curve shows so far (the rules of kgkit.curves, simplified for a live view). */
export function curveState(c: CurveLive): CurveState {
  const health: CurveState['health'] = []
  if (c.nanSteps > 0) health.push('nan')
  const L = c.loss
  if (L.length >= 3) {
    const lo = Math.min(...L)
    if (L[L.length - 1]! > 1.5 * lo + 1e-12 && L[L.length - 1]! > L[0]! && L[L.length - 1]! >= L[L.length - 2]!) health.push('diverged')
  }
  const P = c.pts
  if (!P.length) return { shape: 'early', tol: 0, health }
  const sign = c.hi ? 1 : -1
  const s = P.map(p => sign * p[1])
  let ib = 0
  s.forEach((v, i) => (v > s[ib]! ? (ib = i) : undefined))
  const last = P[P.length - 1]!
  const best = P[ib]!
  const res: number[] = []
  for (let i = 1; i + 1 < P.length; i++) {
    const [x0, x1, x2] = [P[i - 1]![0], P[i]![0], P[i + 1]![0]]
    const line = x2 > x0 ? s[i - 1]! + ((s[i + 1]! - s[i - 1]!) * (x1 - x0)) / (x2 - x0) : (s[i - 1]! + s[i + 1]!) / 2
    res.push(Math.abs(s[i]! - line))
  }
  const tol = Math.max(3 * median(res), 1e-4 * Math.abs(best[1]), 1e-12)
  if (P.length < 3) return { shape: 'early', last, best, tol, health }
  const n = s.length
  if (s[ib]! - s[n - 1]! > tol && ib < n - 1) return { shape: 'past_peak', last, best, tol, health }
  if (s[n - 1]! - s[Math.max(0, n - 3)]! > tol) return { shape: 'rising', last, best, tol, health }
  return { shape: 'flat', last, best, tol, health }
}

/** A sparkline of a curve's evaluations placed by their fraction of the schedule (``of``), so the blank on the right
 * is the schedule still to run; better is up. Columns between two evaluations are interpolated. Without ``of``: the
 * points left to right. ``minSpan``: the least value range drawn, so noise is not stretched into cliffs. */
export function curveSpark(pts: [number, number][], of: number | undefined, hi: boolean, width: number, minSpan = 0): string {
  if (width <= 0) return ''
  if (!pts.length) return ' '.repeat(width)
  const s = pts.map(p => (hi ? p[1] : -p[1]))
  let lo = Math.min(...s)
  let top = Math.max(...s)
  if (top - lo < minSpan) {
    const mid = (top + lo) / 2
    lo = mid - minSpan / 2
    top = mid + minSpan / 2
  }
  const norm = (v: number) => (top > lo ? (v - lo) / (top - lo) : 0.5)
  if (!of) return spark(s.map(norm), width)
  const cols: (number | undefined)[] = Array.from({ length: width }, () => undefined)
  // the column whose share of the schedule ends at x: the first evaluation of 12 epochs in 12 columns is column 0
  const at = (x: number) => Math.max(0, Math.min(width - 1, Math.ceil((x / of) * width - 1e-9) - 1))
  const xs = pts.map(p => at(p[0]))
  for (let i = 0; i < pts.length; i++) {
    cols[xs[i]!] = norm(s[i]!)
    if (i > 0 && xs[i]! - xs[i - 1]! > 1) {
      for (let c = xs[i - 1]! + 1; c < xs[i]!; c++) {
        const f = (c - xs[i - 1]!) / (xs[i]! - xs[i - 1]!)
        cols[c] = norm(s[i - 1]! + f * (s[i]! - s[i - 1]!))
      }
    }
  }
  return spark(cols, width)
}

/** The value as a short number: 0.9012, 0.0003, 1.2e-5, 1234. */
export function short(v: number): string {
  if (v !== 0 && (Math.abs(v) < 1e-4 || Math.abs(v) >= 1e5)) return v.toExponential(1)
  return String(Number(v.toPrecision(4)))
}

/** The card's notes from a kernel's curves: NaN losses and a diverging loss (errors), a metric past its peak
 * beyond its noise (a warning). Shown folded too: a run going wrong is worth knowing before the card is opened. */
export function curveNotes(curves: CurveLive[] | undefined): { text: string; tone: 'error' | 'warning' }[] {
  const out: { text: string; tone: 'error' | 'warning' }[] = []
  for (const c of curves ?? []) {
    const st = curveState(c)
    const f = c.fold !== null ? ` (fold ${c.fold})` : ''
    if (st.health.includes('nan')) out.push({ text: `NaN loss in ${c.nanSteps} training step${c.nanSteps === 1 ? '' : 's'}${f}: fix the instability before comparing this run.`, tone: 'error' })
    if (st.health.includes('diverged')) out.push({ text: `Training loss is diverging${f}: ${short(Math.min(...c.loss))} at best, ${short(c.loss[c.loss.length - 1]!)} now.`, tone: 'error' })
    if (st.shape === 'past_peak' && st.best && st.last)
      out.push({ text: `${c.metric} is past its peak${f}: ${short(st.last[1])} now, ${short(st.best[1])} at ${c.unit} ${short(st.best[0])}, beyond its noise.`, tone: 'warning' })
  }
  return out
}

function merge(a: Sample, b: Sample): Sample {
  const avg = (x?: number, y?: number) => (x === undefined ? y : y === undefined ? x : (x + y) / 2)
  const avgs = (x?: number[], y?: number[]) =>
    x && y ? x.map((v, i) => avg(v, y[i]) ?? v) : (x ?? y)
  return { t: b.t, cpu: avg(a.cpu, b.cpu), ram: avg(a.ram, b.ram), gpu: avgs(a.gpu, b.gpu), gmem: avgs(a.gmem, b.gmem) }
}

/** What one kernel's log has said so far: history, averages and peaks, progress, the last lines.
 * The log is replayed whole when the pane connects, so a kernel that started hours ago has its whole run. */
export class LiveTracker {
  hist: Sample[] = []
  /** Samples merged into one sparkline point at present (doubles when hist fills). */
  private stride = 1
  private pending: Sample | undefined
  private pendingN = 0
  private sums = { n: 0, cpu: 0, cpuN: 0, gpu: [] as number[], gpuN: 0, ramPeak: undefined as number | undefined, gmemPeak: [] as number[] }
  tail: string[] = []
  progress: Progress | undefined
  /** Its training curves, one per fold (`[kgcurve]` lines). */
  curves: CurveLive[] = []
  /** When the kernel's clock started (Unix seconds): the earliest `t0` of its readings. */
  t0: number | undefined
  /** Its script has ended (SCRIPT_END_RE, SCRIPT_ERROR_RE); `t`: the kernel's time at the last reading before. */
  scriptEnd: { t?: number; isError: boolean } | undefined
  /** What is wrong with its machine (`machineOf`): the first diagnosis its log gave. */
  machine: string | undefined
  /** A reading came after an end this log showed: that was not the end (a script that converts a notebook itself). */
  isResumed = false
  private lastT = 0
  private readT: number | undefined

  reading(r: Reading) {
    const t = r.t ?? this.lastT
    this.lastT = t
    if (r.t !== undefined) this.readT = r.t
    if (r.t0 !== undefined) this.t0 = Math.min(this.t0 ?? r.t0, r.t0)
    this.machine ??= machineOf(r)
    // The readings come from the script's own process: one after the "end" means it still runs.
    if (this.scriptEnd) {
      this.scriptEnd = undefined
      this.isResumed = true
    }
    const s: Sample = {
      t,
      cpu: r.cpu,
      ram: r.ram?.[0],
      gpu: r.gpus?.map(g => g[1]),
      gmem: r.gpus?.map(g => g[2]),
    }
    const S = this.sums
    S.n++
    if (r.cpu !== undefined) {
      S.cpu += r.cpu
      S.cpuN++
    }
    if (s.ram !== undefined) S.ramPeak = Math.max(S.ramPeak ?? 0, s.ram)
    if (s.gpu?.length) {
      s.gpu.forEach((u, i) => (S.gpu[i] = (S.gpu[i] ?? 0) + u))
      S.gpuN++
      s.gmem?.forEach((m, i) => (S.gmemPeak[i] = Math.max(S.gmemPeak[i] ?? 0, m)))
    }
    this.pending = this.pending ? merge(this.pending, s) : s
    if (++this.pendingN < this.stride) return
    this.hist.push(this.pending)
    this.pending = undefined
    this.pendingN = 0
    if (this.hist.length >= HISTORY_MAX) {
      const thinned: Sample[] = []
      for (let i = 0; i + 1 < this.hist.length; i += 2) thinned.push(merge(this.hist[i]!, this.hist[i + 1]!))
      if (this.hist.length % 2) thinned.push(this.hist[this.hist.length - 1]!)
      this.hist = thinned
      this.stride *= 2
    }
  }

  /** A `[kgcurve]` record (parseKgcurve): a point of a fold's training curve, never a line of the tail. */
  curve(j: Record<string, unknown>) {
    addCurvePoint(this.curves, j)
  }

  /** A log line other than a reading. */
  line(text: string) {
    this.tail = [...this.tail, text].slice(-TAIL_MAX)
    this.progress = parseProgress(text) ?? this.progress
    this.machine ??= machineOf(undefined, text)
    const isError = SCRIPT_ERROR_RE.test(text)
    if (isError || SCRIPT_END_RE.test(text)) {
      this.scriptEnd = { t: this.scriptEnd?.t ?? this.readT, isError: isError || !!this.scriptEnd?.isError }
    }
  }

  stats(): LiveStats {
    const S = this.sums
    return {
      n: S.n,
      ...(S.cpuN ? { cpuAvg: S.cpu / S.cpuN } : {}),
      ...(S.ramPeak !== undefined ? { ramPeak: S.ramPeak } : {}),
      ...(S.gpuN ? { gpuAvg: S.gpu.map(x => x / S.gpuN), gmemPeak: [...S.gmemPeak] } : {}),
    }
  }

  /** The history, with the samples still being merged as its last point. */
  history(): Sample[] {
    return this.pending ? [...this.hist, this.pending] : [...this.hist]
  }
}

const BLOCKS = '▁▂▃▄▅▆▇█'

/** A sparkline of `values` (0..1, undefined for a gap) in `width` columns: the run squeezed into them, or drawn
 * left to right and padded when it is shorter. */
export function spark(values: (number | undefined)[], width: number): string {
  if (width <= 0) return ''
  const cols: (number | undefined)[] = []
  if (values.length <= width) cols.push(...values)
  else {
    for (let c = 0; c < width; c++) {
      const from = Math.floor((c * values.length) / width)
      const to = Math.max(from + 1, Math.floor(((c + 1) * values.length) / width))
      const part = values.slice(from, to).filter((v): v is number => v !== undefined)
      cols.push(part.length ? part.reduce((a, b) => a + b, 0) / part.length : undefined)
    }
  }
  const out = cols.map(v => (v === undefined ? ' ' : BLOCKS[Math.max(0, Math.min(7, Math.round(Math.max(0, Math.min(1, v)) * 7)))]))
  return out.join('').padEnd(width, ' ')
}
