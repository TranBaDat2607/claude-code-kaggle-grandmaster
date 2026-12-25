import { atom, read, update } from 'claude-code'
import type { CommandSpec, EngineInterface, Register, Timer } from 'claude-code'

import type {
  AccountView,
  Cards,
  CliInfo,
  CurveLive,
  Fetched,
  Kernel,
  KernelLive,
  Machine,
  Note,
  Outputs,
  Proc,
  QuotaRow,
  Scope,
  Submissions,
  Tab,
} from '../../types'
import {
  type Account,
  type Cli,
  type Paths,
  type Reading,
  accountEnv,
  accountsBrief,
  accountsOf,
  copyToken,
  editRegistry,
  entryFor,
  failure,
  findCli,
  kernels as fetchKernels,
  loadRegistry,
  parseKgmon,
  paths,
  quota as fetchQuota,
  readTokenInput,
  removeFile,
  sessionOutputs,
  submissions as fetchSubmissions,
  tilde,
  utc,
  whoami,
  writeToken,
} from './kaggle'
import { lastLine } from './describe'
import { LiveTracker, curveNotes, curveSpark, curveState, parseKgcurve, short, spark } from './live'
import { type Platform, type Prev, machine as machineOf, nextPrev, platformOf, readGpus, readRaw, readTails, rows } from './probe'
import { LOOK, type Note as EndNote, RUNNING_BLUE, age, clockOf, endNotes, limitText, phaseToast, runOf, toastKey } from './session'
import { UPDATE_COMMAND, kgUpdate } from './update'

const PANE = 'kaggle-monitor'
const COMMAND: CommandSpec = {
  name: 'kaggle-monitor',
  description: 'Kaggle pane: local processes, kernels, submissions, GPU/TPU quotas and accounts',
  argumentHint: '[activity|quota|accounts|use <alias>|refresh]',
}
const TITLE = 'Kaggle'
const TICK_MS = 3000
const QUOTA_MS = 10 * 60_000
/** Every account's quota is read at this pace with the pane hidden, so the model's account line stays current. */
const QUOTA_HIDDEN_MS = 30 * 60_000
const KERNELS_BUSY_MS = 60_000
const KERNELS_IDLE_MS = 5 * 60_000
/**
 * A log reader that has heard nothing for this long is replaced. After a network drop the CLI can wait on a dead
 * socket for good (no read timeout, no keepalive); a new reader gets the whole log replayed, so nothing is lost.
 */
const SILENT_MS = 15 * 60_000
const SUBS_PENDING_MS = 20_000
const SUBS_IDLE_MS = 5 * 60_000
const ALIAS_RE = /^[A-Za-z0-9_-]{1,32}$/
const LIVE = new Set(['RUNNING', 'QUEUED', 'NEW', 'PENDING', 'CANCEL_REQUESTED'])
const WAITING = new Set(['QUEUED', 'NEW', 'PENDING'])
/** How often a session's outputs are looked up once its script has ended or it looks over: until some are found,
 * then less often. */
const OUTPUTS_MS = 3 * 60_000
const OUTPUTS_FOUND_MS = 10 * 60_000
/** A log reader still open this long is on a live stream: a closed log's reader ends once it has replayed it. */
const LIVE_OPEN_MS = 120_000
/** The log a reader is handed when it connects comes within this; a line after it was written as it was heard. */
const REPLAY_MS = 10_000

// What the pane draws: host-held, so it outlives a reload. Each tag changes with its value's fields.
const tabA = atom({ plugin: 'kaggle-grandmaster', key: 'tab' } as const, 'activity' as Tab)
const scopeA = atom({ plugin: 'kaggle-grandmaster', key: 'scope' } as const, 'ml' as Scope)
const procsA = atom({ plugin: 'kaggle-grandmaster', key: 'procs' } as const, [] as Proc[], { shape: 'procs-1' })
const machineA = atom({ plugin: 'kaggle-grandmaster', key: 'machine' } as const, null as Machine | null, { shape: 'machine-1' })
const accountsA = atom({ plugin: 'kaggle-grandmaster', key: 'accounts' } as const, [] as AccountView[], { shape: 'accounts-1' })
const quotasA = atom({ plugin: 'kaggle-grandmaster', key: 'quotas' } as const, {} as Record<string, Fetched<QuotaRow[]>>, {
  shape: 'quotas-1',
})
const kernelsA = atom({ plugin: 'kaggle-grandmaster', key: 'kernels' } as const, {} as Record<string, Fetched<Kernel[]>>, {
  shape: 'kernels-2',
})
const subsA = atom({ plugin: 'kaggle-grandmaster', key: 'submissions' } as const, null as Fetched<Submissions> | null, {
  shape: 'subs-1',
})
const cliA = atom({ plugin: 'kaggle-grandmaster', key: 'cli' } as const, {} as CliInfo, { shape: 'cli-1' })
const noteA = atom({ plugin: 'kaggle-grandmaster', key: 'note' } as const, null as Note | null, { shape: 'note-1' })
const confirmA = atom({ plugin: 'kaggle-grandmaster', key: 'confirmRemove' } as const, '')
/** A curve row's label (5 columns): the metric, with the fold when a kernel trains several at once. */
function curveLabel(c: CurveLive, n: number): string {
  const m = c.metric.toUpperCase().slice(0, n > 1 ? 4 : 5)
  return n > 1 && c.fold !== null ? `${m.slice(0, 5 - String(c.fold).length)}${c.fold}` : m
}
const ARROW = { rising: '↑', flat: '→', past_peak: '↓', early: '' } as const
const SHAPE_TONE = { rising: 'success', flat: undefined, past_peak: 'warning', early: undefined } as const

const liveA = atom({ plugin: 'kaggle-grandmaster', key: 'live' } as const, {} as Record<string, KernelLive>, { shape: 'live-3' })
const cardsA = atom({ plugin: 'kaggle-grandmaster', key: 'cards' } as const, { open: {} } as Cards)
const showLocalA = atom({ plugin: 'kaggle-grandmaster', key: 'showLocal' } as const, false)

// ---------------------------------------------------------------- formatting

const h1 = (n: number) => (n >= 100 ? n.toFixed(0) : n.toFixed(1))

function mb(n: number | undefined): string {
  if (n === undefined) return '-'
  return n >= 1024 ? `${(n / 1024).toFixed(1)}G` : `${Math.round(n)}M`
}

function rate(b: number | undefined): string {
  if (b === undefined) return '-'
  if (b < 1024) return b < 1 ? '0' : `${Math.round(b)}B`
  if (b < 1048576) return `${Math.round(b / 1024)}K`
  return `${(b / 1048576).toFixed(1)}M`
}

function bar(frac: number, width: number): string {
  const f = Math.max(0, Math.min(1, frac))
  const full = Math.round(f * width)
  return '█'.repeat(full) + '░'.repeat(width - full)
}

/** '23:10 UTC' */
const hhmm = (ms: number) => `${new Date(ms).toISOString().slice(11, 16)} UTC`

function until(iso: string | undefined, now: number): string | undefined {
  const t = utc(iso)
  return t === undefined ? undefined : t > now ? `resets in ${age((t - now) / 1000)}` : 'reset due'
}

/** Running blue, failed red, complete green, waiting yellow; anything else (cancelled, unknown) stays dim. */
const statusColor = (s: string) =>
  s === 'RUNNING'
    ? RUNNING_BLUE
    : s === 'COMPLETE'
      ? 'success'
      : s === 'ERROR' || s === 'FAILED'
        ? 'error'
        : s === 'QUEUED' || s === 'PENDING' || s === 'NEW'
          ? 'warning'
          : undefined

// ---------------------------------------------------------------- the mod

// Module state: the module is evaluated afresh at a reload, which runs session.start again.
let platform: Platform = 'other'
let P: Paths | undefined
let cli: Cli | undefined
let accounts: Account[] = []
let active: string | undefined
let isSwitched = false
let competition: string | undefined
let prev: Prev | undefined
let tickN = 0
let isTicking = false
let hasGpu = true
let gpuRetryAt = 0
let formAlias = ''
let formToken = ''
let formGen = 0
let cliPathInput = ''
/** The workspace the mod was set up for. */
let cwd = ''
/** The 3 s poll, kept so a session change can stop it. */
let ticker: Timer | undefined
/**
 * A session ended and this process goes on under another (/clear, /resume, a logout): the host
 * emptied the pane's state with the old one and fires no session.start for the new one.
 */
let isStale = false
let restarting: Promise<void> | undefined
/** Moves on when the log readers are stopped: a stopped reader writes nothing more. */
let followGen = 0
const busy = new Set<string>()
const last = new Map<string, number>()
const seenKernel = new Map<string, string>()
const seenSub = new Map<string, string>()
const failedSubs = new Set<string>()
/** The session-clock phase each running kernel was in at the last poll: a change is toasted. */
const phaseSeen = new Map<string, string>()
/** What was toasted of each running kernel's end, so a flicker does not toast it twice. */
const told = new Map<string, Set<string>>()
/** A `kaggle kernels logs -f` child; `heardAt` is when it started or last wrote, `isLetGo` set once it is ended. */
type Follower = { stream: ReturnType<EngineInterface['process']['spawn']>; startedAt: number; heardAt: number; isLetGo: boolean }
/** One log reader per running kernel, by ref. */
const followers = new Map<string, Follower>()
/** The most log any reader of a kernel has had, in characters: a reconnect's replay up to here is nothing new. */
const logSeen = new Map<string, number>()
const FLUSH_MS = 1000
const STALE_MS = 120_000
/** The accounts line the model was last given (aliases, whole hours, reset): a prompt carries it again on a change. */
let toldAccounts = ''
/** Account changes the model has not been told of yet: the next prompt carries them, once. */
const accountNews: string[] = []

const activeAccount = () => accounts.find(a => a.alias === active)

async function publishAccounts($: EngineInterface) {
  const views: AccountView[] = []
  for (const a of accounts) {
    views.push({
      alias: a.alias,
      user: a.user,
      tokenPath: P ? tilde(a.tokenPath, P) : a.tokenPath,
      hasToken: await $.fs.exists(a.tokenPath).catch(() => false),
      isActive: a.alias === active,
    })
  }
  await update($, accountsA, () => views)
}

async function say($: EngineInterface, text: string, isError = false) {
  await update($, noteA, () => ({ text, isError }))
}

/** Whether the CLI's own token file exists: the `main` account when no registry lists accounts. */
async function hasDefaultToken($: EngineInterface, paths_: Paths): Promise<boolean> {
  return $.fs.exists(paths_.defaultToken).catch(() => false)
}

async function reloadAccounts($: EngineInterface) {
  if (!P) return
  accounts = accountsOf(await loadRegistry($, P), P, await hasDefaultToken($, P))
  if (active && !activeAccount()) active = undefined
  await publishAccounts($)
}

/** Points this session's Kaggle CLI (and every Bash call after) at the account's token file. */
async function useAccount($: EngineInterface, alias: string, quiet = false): Promise<boolean> {
  const a = accounts.find(x => x.alias === alias)
  if (!a) {
    await say($, `No account named ${alias}.`, true)
    return false
  }
  const set = await $.env.set('KAGGLE_API_TOKEN', a.tokenPath)
  if (set.deny) {
    await say($, `Could not switch: ${set.deny}`, true)
    return false
  }
  await $.env.set('KAGGLE_USERNAME', a.user)
  active = alias
  isSwitched = true
  await $.store.set('active', alias)
  await publishAccounts($)
  last.delete(`subs`)
  last.delete(`quota:${alias}`)
  if (!quiet) {
    $.ui.toast(`Kaggle account: ${alias}${a.user ? ` (${a.user})` : ''}`)
    await say($, `Now using ${alias}${a.user ? ` (${a.user})` : ''}: Kaggle CLI and kgkit calls in this session run as it.`)
  }
  return true
}

// ---------------------------------------------------------- Kaggle polling

async function job($: EngineInterface, key: string, fn: () => Promise<void>) {
  if (busy.has(key)) return
  busy.add(key)
  try {
    await fn()
  } catch (err) {
    $.ui.log(`kaggle-monitor: ${key} failed: ${String(err)}`, { to: 'debug' })
  } finally {
    last.set(key, await $.clock.now())
    busy.delete(key)
  }
}

const due = (key: string, every: number, now: number) => now - (last.get(key) ?? 0) >= every

async function pollQuota($: EngineInterface, a: Account) {
  if (!cli) return
  const c = cli
  await update($, quotasA, all => ({ ...all, [a.alias]: { ...all[a.alias], isLoading: true } }))
  const r = await fetchQuota($, c, a)
  const now = await $.clock.now()
  await update($, quotasA, all => ({
    ...all,
    [a.alias]: typeof r === 'string' ? { ...all[a.alias], error: r, isLoading: false } : { value: r, fetchedAt: now },
  }))
}

/** Follows a running kernel's live log: its `[kgmon]` lines are the session's resources. */
async function follow($: EngineInterface, a: Account, ref: string) {
  if (!cli || followers.has(ref)) return
  const gen = followGen
  const startedAt = await $.clock.now()
  if (followers.has(ref) || gen !== followGen) return // another poll started one while the clock answered
  const stream = $.process.spawn({ argv: [...cli.argv, 'kernels', 'logs', '-f', ref], env: accountEnv(a) })
  const me: Follower = { stream, startedAt, heardAt: startedAt, isLetGo: false }
  followers.set(ref, me)
  await update($, liveA, all => ({ ...all, [ref]: { ...all[ref], ref, alias: a.alias, isFollowing: true, error: undefined } }))

  let buf = ''
  let errText = ''
  let reading: Reading | undefined
  let line: string | undefined
  const tracker = new LiveTracker()
  let isDirty = false
  let isScheduled = false
  let wroteAt = 0
  let got = 0
  let isNews = false
  /** This reader got log no earlier reader had. */
  let isHeardNew = false
  /** When the script's end was heard as it happened (not in the replay a reader starts with). */
  let endHeardAt: number | undefined
  const flush = async () => {
    isScheduled = false
    // A reader that was ended (its kernel stopped, or it was replaced) writes nothing more: the card is its successor's.
    if (!isDirty || gen !== followGen || me.isLetGo) return
    isDirty = false
    const now = await $.clock.now()
    wroteAt = now
    const r = reading
    const l = line
    const isFresh = isNews
    reading = undefined
    isNews = false
    await update($, liveA, all => {
      const old = all[ref]
      const t0 = tracker.t0 !== undefined && old?.t0 !== undefined ? Math.min(tracker.t0, old.t0) : (tracker.t0 ?? old?.t0)
      // A reconnect replays the log from its start: what an earlier reader learnt of the end stands until this one
      // has seen the script carry on after it.
      const end = tracker.scriptEnd ?? (tracker.isResumed ? undefined : old?.scriptEnd)
      const t = tracker.scriptEnd?.t
      const heard = t !== undefined && t0 !== undefined ? (t0 + t) * 1000 : endHeardAt
      const at = [old?.scriptEnd?.at, tracker.scriptEnd ? heard : undefined].filter((x): x is number => x !== undefined)
      return {
        ...all,
        [ref]: {
          ...old,
          ref,
          alias: a.alias,
          isFollowing: followers.has(ref),
          // when the log last grew, not when a reconnect replayed it
          heardAt: isFresh || old?.heardAt === undefined ? now : old.heardAt,
          ...(r ? { ...r, readAt: now } : {}),
          ...(l ? { lastLine: l } : {}),
          tail: tracker.tail,
          hist: tracker.history(),
          stats: tracker.stats(),
          progress: tracker.progress,
          ...(tracker.curves.length ? { curves: tracker.curves.map(c => ({ ...c, pts: [...c.pts], loss: [...c.loss] })) } : {}),
          machine: tracker.machine ?? old?.machine,
          t0,
          scriptEnd: end ? { isError: end.isError, ...(at.length ? { at: Math.min(...at) } : {}) } : undefined,
          // a log that grows is open
          logClosedAt: isFresh ? undefined : old?.logClosedAt,
        },
      }
    })
  }

  try {
    for await (const chunk of stream) {
      const now = await $.clock.now()
      me.heardAt = now
      if (chunk.stream === 'stderr') {
        errText = (errText + chunk.text).slice(-2000)
        continue
      }
      got += chunk.text.length
      const isChunkNew = got > (logSeen.get(ref) ?? 0)
      if (isChunkNew) {
        logSeen.set(ref, got)
        isNews = true
        isHeardNew = true
      }
      buf += chunk.text
      const lines = buf.split(/\r?\n/)
      buf = lines.pop() ?? ''
      for (const one of lines) {
        const r = parseKgmon(one)
        const cv = r ? undefined : parseKgcurve(one)
        if (r) {
          reading = r
          tracker.reading(r)
        } else if (cv) {
          tracker.curve(cv)
        } else {
          const text = lastLine(one, 200)
          if (text) {
            line = text
            const hadEnd = tracker.scriptEnd !== undefined
            tracker.line(text)
            if (!hadEnd && tracker.scriptEnd && isChunkNew && now - startedAt > REPLAY_MS) endHeardAt = now
          }
        }
        isDirty = true
      }
      // The server replays the whole log on connect: write at most once a second, the latest only.
      if (isDirty && now - wroteAt >= FLUSH_MS) await flush()
      else if (isDirty && !isScheduled) {
        isScheduled = true
        $.clock.after(FLUSH_MS, () => void flush())
      }
    }
  } catch (err) {
    errText = errText || String(err)
  } finally {
    if (followers.get(ref) === me) followers.delete(ref)
  }
  // Stopped with its session (what it would write now lands in the next session's pane), or ended on purpose.
  if (gen !== followGen || me.isLetGo) return
  await flush()
  const ended = await stream.result.catch(() => undefined)
  const code = ended?.code ?? 0
  // It replayed the log as earlier readers had it, and the stream ended by itself: Kaggle has closed the log, so the
  // session is over, whatever the status still says. (A live stream stays open after the replay.)
  const isClosed = ended?.code === 0 && got > 0 && !isHeardNew
  const endedAt = await $.clock.now()
  await update($, liveA, all => ({
    ...all,
    [ref]: {
      ...all[ref],
      ref,
      alias: a.alias,
      isFollowing: false,
      error: code !== 0 || (!all[ref]?.heardAt && errText) ? failure('', errText, code) : undefined,
      ...(isClosed ? { logClosedAt: all[ref]?.logClosedAt ?? endedAt } : {}),
    },
  }))
}

/** Opens or closes running-kernel cards, and keeps the choice for the next session. */
async function setCards($: EngineInterface, fn: (c: Cards) => Cards) {
  await update($, cardsA, fn)
  await $.store.set('cards', await read($, cardsA)).catch(() => undefined)
}

/** Ends a kernel's log reader. Ending the stream kills the child, also one blocked on a dead connection. */
function unfollow(ref: string) {
  const f = followers.get(ref)
  if (!f) return
  f.isLetGo = true
  followers.delete(ref)
  void f.stream.return(undefined as never).catch(() => undefined)
}

/** Stops what a session started: the poll and every kernel log reader (their `kaggle` children too). */
function stopAll() {
  try {
    ticker?.cancel()
  } catch {
    // a timer of an ended session may already be gone
  }
  ticker = undefined
  followGen++
  for (const ref of [...followers.keys()]) unfollow(ref)
}

/** Toasts `kind` of a kernel once. */
/**
 * A running kernel's news (a phase of its session clock, its outputs readable): one line per kernel on the
 * notification bar, each replacing the last. Its end (the status Kaggle reports) stays a toast of its own.
 */
const RUN_NEWS = { timeoutMs: 10000, place: 'bar' } as const

function once(ref: string, kind: string): boolean {
  const s = told.get(ref) ?? new Set<string>()
  told.set(ref, s)
  if (s.has(kind)) return false
  s.add(kind)
  return true
}

/** Looks up the files Kaggle serves for a kernel's session: once its script has ended, or it looks over, they say
 * whether anything was saved, while Kaggle's status still says RUNNING. */
async function checkOutputs($: EngineInterface, a: Account, ref: string) {
  if (!cli) return
  const r = await sessionOutputs($, cli, a, ref, platform, $.plugin.root)
  const now = await $.clock.now()
  const outputs: Outputs = typeof r === 'string' ? { checkedAt: now, error: r } : { checkedAt: now, files: r.files, isMore: r.isMore }
  const before = (await read($, liveA))[ref]
  if (!before) return // its kernel ended meanwhile
  await update($, liveA, all => (all[ref] ? { ...all, [ref]: { ...all[ref], outputs } } : all))
  const n = outputs.files?.length ?? 0
  if (n && !before.outputs?.files?.length && once(ref, 'outputs')) {
    $.ui.toast(`Kaggle kernel ${ref} (${a.alias}): ${n}${outputs.isMore ? '+' : ''} output file${n === 1 ? '' : 's'} readable (kaggle kernels output)`, {
      ...RUN_NEWS,
      key: toastKey(ref),
    })
  }
}

/** What the session clock says of a running kernel: a phase it reaches is toasted (not one it was in when the pane
 * first saw it), and once the script has ended or the session looks over, its outputs are looked up now and then. */
function watchSession($: EngineInterface, a: Account, k: Kernel, L: KernelLive | undefined, now: number) {
  const c = clockOf(k, L, now)
  const was = phaseSeen.get(k.ref)
  phaseSeen.set(k.ref, c.phase)
  if (was !== undefined && was !== c.phase) {
    const text = phaseToast(c, L, k.ref, a.alias)
    // past the limit, then the log closed: one end, one toast
    if (text && once(k.ref, c.phase === 'over' || c.phase === 'closed' ? 'end' : c.phase)) $.ui.toast(text, { ...RUN_NEWS, key: toastKey(k.ref) })
  }
  const key = `outputs:${k.ref}`
  if ((c.isScriptDone || c.isOver || c.isClosed) && due(key, L?.outputs?.files?.length ? OUTPUTS_FOUND_MS : OUTPUTS_MS, now)) {
    void job($, key, () => checkOutputs($, a, k.ref))
  }
}

/** Forgets what was kept of a kernel's run once it no longer runs. */
function forgetRun(ref: string) {
  unfollow(ref)
  logSeen.delete(ref)
  phaseSeen.delete(ref)
  told.delete(ref)
  last.delete(`outputs:${ref}`)
}

async function pollKernels($: EngineInterface, a: Account) {
  if (!cli) return
  const c = cli
  const now = await $.clock.now()
  const fetched = await fetchKernels($, c, a, now)
  if (typeof fetched === 'string') {
    await update($, kernelsA, all => ({ ...all, [a.alias]: { ...all[a.alias], error: fetched } }))
    return
  }
  // The run log has the limit each push asked for (-t / --hours); the last poll, when each kernel was seen to start.
  const runLog = await $.fs.read(`${cwd}/.kaggle-gm/gpu_runs.jsonl`).catch(() => '')
  const before = new Map(((await read($, kernelsA))[a.alias]?.value ?? []).map(k => [k.ref, k]))
  const r: Kernel[] = fetched.map(k => {
    const was = before.get(k.ref)
    const run = runOf(runLog, k.ref, k.lastRunTime)
    const seenRunningAt =
      k.status !== 'RUNNING'
        ? undefined
        : was?.status === 'RUNNING' && was.lastRunTime === k.lastRunTime
          ? was.seenRunningAt
          : was && WAITING.has(was.status)
            ? now
            : undefined
    return { ...k, ...(run ? { run } : {}), ...(seenRunningAt !== undefined ? { seenRunningAt } : {}) }
  })
  await update($, kernelsA, all => ({ ...all, [a.alias]: { value: r, fetchedAt: now } }))
  const lives = await read($, liveA)
  for (const k of r) {
    const was = seenKernel.get(k.ref)
    if (was && LIVE.has(was) && !LIVE.has(k.status)) {
      // whether anything was saved, as the last lookup found it
      const out = lives[k.ref]?.outputs
      const n = out?.files?.length ?? 0
      const saved = n ? `; ${n}${out?.isMore ? '+' : ''} output file${n === 1 ? ' was' : 's were'} readable` : ''
      $.ui.toast(`Kaggle kernel ${k.ref} (${a.alias}): ${k.status}${saved}`)
      last.delete(`quota:${a.alias}`)
    }
    seenKernel.set(k.ref, k.status)
    if (k.status !== 'RUNNING') {
      forgetRun(k.ref)
      continue
    }
    const L = lives[k.ref]
    const f = followers.get(k.ref)
    // A reader on a closed log ends within seconds of connecting: one still open is on a live stream.
    if (L?.logClosedAt !== undefined && f && now - f.startedAt >= LIVE_OPEN_MS) {
      const ref = k.ref
      await update($, liveA, all => (all[ref] ? { ...all, [ref]: { ...all[ref], logClosedAt: undefined } } : all))
    }
    watchSession($, a, k, L, now)
    if (f && now - f.heardAt >= SILENT_MS) {
      $.ui.log(`kaggle-monitor: ${k.ref}: no log for ${age((now - f.heardAt) / 1000)}, reconnecting`, { to: 'debug' })
      unfollow(k.ref)
    }
    void follow($, a, k.ref)
  }
  // A card opened or closed by hand is forgotten once its kernel ends.
  const ended = r.filter(k => k.status !== 'RUNNING').map(k => k.ref)
  const handOpened = (await read($, cardsA)).open
  if (ended.some(ref => ref in handOpened)) {
    await setCards($, c => ({ ...c, open: Object.fromEntries(Object.entries(c.open).filter(([ref]) => !ended.includes(ref))) }))
  }
  // Readings of this account's kernels that no longer run are dropped.
  const running = new Set(r.filter(k => k.status === 'RUNNING').map(k => k.ref))
  await update($, liveA, all =>
    Object.fromEntries(Object.entries(all).filter(([ref, l]) => l.alias !== a.alias || running.has(ref) || followers.has(ref))),
  )
}

async function pollSubs($: EngineInterface) {
  const a = activeAccount()
  if (!cli || !a || !competition) return
  const c = cli
  const r = await fetchSubmissions($, c, a, competition, platform, $.plugin.root, failedSubs)
  const now = await $.clock.now()
  await update($, subsA, s => (typeof r === 'string' ? { ...s, error: r } : { value: r, fetchedAt: now }))
  if (typeof r === 'string') return
  for (const s of r.items) {
    const was = seenSub.get(s.ref)
    if (was === 'PENDING' && s.status !== 'PENDING') {
      $.ui.toast(s.status === 'COMPLETE' ? `Submission scored ${s.publicScore ?? '?'}: ${s.fileName}` : `Submission ${s.status}: ${s.fileName}`)
    }
    seenSub.set(s.ref, s.status)
  }
}

async function kaggleJobs($: EngineInterface, now: number, isShown: boolean) {
  if (!cli) return
  for (const a of accounts) {
    if (due(`quota:${a.alias}`, isShown ? QUOTA_MS : QUOTA_HIDDEN_MS, now)) void job($, `quota:${a.alias}`, () => pollQuota($, a))
    const ks = (await read($, kernelsA))[a.alias]?.value ?? []
    const isLive = ks.some(k => LIVE.has(k.status))
    if ((isShown || isLive) && due(`kernels:${a.alias}`, isLive ? KERNELS_BUSY_MS : KERNELS_IDLE_MS, now)) {
      void job($, `kernels:${a.alias}`, () => pollKernels($, a))
    }
  }
  if (competition && activeAccount()) {
    const pending = (await read($, subsA))?.value?.items.some(s => s.status === 'PENDING') ?? false
    if ((isShown || pending) && due('subs', pending ? SUBS_PENDING_MS : SUBS_IDLE_MS, now)) void job($, 'subs', () => pollSubs($))
  }
}

// ---------------------------------------------------------- local sampling

async function sampleLocal($: EngineInterface, now: number) {
  const raw = await readRaw($, platform)
  if (!raw) return
  let gpu
  if (hasGpu || now >= gpuRetryAt) {
    gpu = await readGpus($, tickN % 2 === 0)
    hasGpu = !!gpu
    if (!gpu) gpuRetryAt = now + 5 * 60_000
  }
  const scope = await read($, scopeA)
  const list = rows(raw, prev, now, scope, gpu, cmd => /kaggle/.test(cmd) && (busy.size > 0 || followers.size > 0) && /\b(quota|kernels (list|status|logs)|competitions submissions|config view|--version|kgkit\.kaggle_(outputs|submissions))\b/.test(cmd))
  const shown = list.slice(0, 30)
  const files = new Map<number, string>()
  for (const p of shown) {
    const f = raw.procs.find(r => r.pid === p.pid)?.outFile
    if (f) files.set(p.pid, f)
  }
  const tails = platform === 'linux' ? await readTails($, [...new Set(files.values())].slice(0, 12)).catch(() => new Map<string, string>()) : new Map<string, string>()
  const withDetail = shown.map(p => {
    const f = files.get(p.pid)
    const t = f ? tails.get(f) : undefined
    return t ? { ...p, detail: t } : p
  })
  const m = machineOf(raw, prev, platform, gpu)
  prev = nextPrev(raw, now)
  await update($, procsA, () => withDetail)
  await update($, machineA, () => m)
}

async function tick($: EngineInterface) {
  if (isTicking) return
  isTicking = true
  try {
    tickN++
    const panes = await $.ui.panes()
    const isShown = panes.some(p => p.id === PANE && p.isShown)
    const now = await $.clock.now()
    await kaggleJobs($, now, isShown)
    if (isShown && (await read($, showLocalA))) await sampleLocal($, now)
  } catch (err) {
    $.ui.log(`kaggle-monitor: tick failed: ${String(err)}`, { to: 'debug' })
  } finally {
    isTicking = false
  }
}

async function detectCli($: EngineInterface) {
  if (!P) return
  await update($, cliA, c => ({ ...c, isChecking: true }))
  const saved = await $.store.get('cli')
  cli = await findCli($, platform, P, Array.isArray(saved) ? saved.map(String) : undefined)
  await update($, cliA, () =>
    cli
      ? { argv: cli.argv, version: cli.version }
      : { error: 'Kaggle CLI not found: install it (pip install kaggle) or give its path on the Accounts tab.' },
  )
}

// ---------------------------------------------------------- account changes

async function addAccount($: EngineInterface) {
  if (!P) return
  const paths_ = P
  const alias = formAlias.trim()
  if (!ALIAS_RE.test(alias)) {
    await say($, 'Give the account an alias: letters, digits, - and _, up to 32.', true)
    return
  }
  if (!cli) {
    await say($, 'The Kaggle CLI is needed to check the token: set its path below first.', true)
    return
  }
  const input = await readTokenInput($, formToken, paths_)
  if (input.kind === 'bad') {
    await say($, input.why, true)
    return
  }
  await say($, `Checking the token for ${alias}...`)
  const existing = accounts.find(a => a.alias === alias)
  const inKaggleDir = input.kind === 'file' && /[\\/]access_token[^\\/]*$/.test(input.path) && input.path.startsWith(paths_.kaggleDir + paths_.sep)
  const dst = existing && existing.tokenPath !== paths_.defaultToken ? existing.tokenPath : `${paths_.kaggleDir}${paths_.sep}access_token_${alias}`
  const tmp = `${dst}.pending`
  let check = inKaggleDir && input.kind === 'file' ? input.path : tmp
  if (!inKaggleDir) {
    const ok = input.kind === 'token' ? await writeToken($, platform, tmp, input.token) : await copyToken($, platform, tmp, input.path)
    if (!ok) {
      await say($, `Could not write ${tilde(tmp, paths_)}.`, true)
      return
    }
  }
  formToken = ''
  const user = await whoami($, cli, check)
  if (!user) {
    if (!inKaggleDir) await removeFile($, platform, tmp)
    await say($, 'Kaggle did not accept that token (or could not be reached). Nothing was saved.', true)
    return
  }
  const twin = accounts.find(a => a.user === user && a.alias !== alias)
  if (twin) {
    if (!inKaggleDir) await removeFile($, platform, tmp)
    await say($, `That token is ${user}'s, already registered as ${twin.alias}. Nothing was saved.`, true)
    return
  }
  if (!inKaggleDir) {
    const moved =
      platform === 'windows'
        ? await $.process.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', 'Move-Item -Force -LiteralPath $env:KGMON_SRC -Destination $env:KGMON_DST'], {
            env: { KGMON_SRC: tmp, KGMON_DST: dst },
          })
        : await $.process.run(['mv', '-f', '--', tmp, dst])
    if (moved.exitCode !== 0) {
      await say($, `Could not move the token into ${tilde(dst, paths_)}.`, true)
      return
    }
    check = dst
  }
  const account: Account = { alias, user, tokenPath: check }
  const saved = await editRegistry($, paths_, await hasDefaultToken($, paths_), entries => {
    entries[alias] = entryFor(account, paths_, entries[alias])
  })
  if (typeof saved === 'string') {
    await say($, `${alias} was not saved: ${saved} Its token is in ${tilde(check, paths_)}.`, true)
    return
  }
  await reloadAccounts($)
  formAlias = ''
  formGen++
  last.delete(`quota:${alias}`)
  last.delete(`kernels:${alias}`)
  await say($, `${existing ? 'Updated' : 'Added'} ${alias} (${user}); its token is in ${tilde(check, paths_)}, readable by you alone.`)
  accountNews.push(`Kaggle account "${alias}" (${user}) was ${existing ? 'updated' : 'added'} in the Kaggle pane at ${hhmm(await $.clock.now())}; count its quota when planning GPU runs.`)
  if (!active) await useAccount($, alias, true)
}

async function removeAccount($: EngineInterface, alias: string) {
  if (!P) return
  if ((await read($, confirmA)) !== alias) {
    await update($, confirmA, () => alias)
    $.clock.after(6000, () => void update($, confirmA, c => (c === alias ? '' : c)))
    return
  }
  await update($, confirmA, () => '')
  const a = accounts.find(x => x.alias === alias)
  const saved = await editRegistry($, P, await hasDefaultToken($, P), entries => {
    delete entries[alias]
  })
  if (typeof saved === 'string') {
    await say($, `${alias} was not removed: ${saved}`, true)
    return
  }
  await reloadAccounts($)
  await update($, quotasA, q => Object.fromEntries(Object.entries(q).filter(([k]) => k !== alias)))
  await update($, kernelsA, k => Object.fromEntries(Object.entries(k).filter(([x]) => x !== alias)))
  const lives = await read($, liveA)
  for (const l of Object.values(lives)) if (l.alias === alias) unfollow(l.ref)
  await update($, liveA, all => Object.fromEntries(Object.entries(all).filter(([, l]) => l.alias !== alias)))
  if (active === alias || !active) {
    const next = accounts[0]
    if (next) await useAccount($, next.alias, true)
    else {
      active = undefined
      await $.env.set('KAGGLE_API_TOKEN', undefined)
      await $.env.set('KAGGLE_USERNAME', undefined)
      await $.store.delete('active')
    }
  }
  await say($, `Removed ${alias}. Its token file ${a ? tilde(a.tokenPath, P) : ''} was left in place; delete it if you no longer need it.`)
  accountNews.push(`Kaggle account "${alias}" was removed from the Kaggle pane at ${hhmm(await $.clock.now())}; plan no runs on it.`)
}

async function setCliPath($: EngineInterface, text: string) {
  const t = text.trim()
  if (!t) return
  await $.store.set('cli', [P ? t.replace(/^~(?=[\\/])/, P.home) : t])
  await detectCli($)
  await say($, cli ? `Using the Kaggle CLI ${cli.version} at ${cli.argv.join(' ')}.` : `No working Kaggle CLI at ${t}.`, !cli)
}

async function refreshAll($: EngineInterface) {
  last.clear()
  // A reader may wait on a connection that died: new ones replay the log and catch up.
  for (const ref of [...followers.keys()]) unfollow(ref)
  await say($, 'Refreshing from Kaggle...')
  const now = await $.clock.now()
  await kaggleJobs($, now, true)
}

/** Everything session.start sets up, run after it has answered. */
async function init($: EngineInterface, dir: string) {
  cwd = dir
  platform = await platformOf($)
  P = await paths($, platform)
  try {
    const comp = JSON.parse(await $.fs.read(`${cwd}/.kaggle-gm/competition.json`)) as { slug?: unknown }
    competition = typeof comp.slug === 'string' && comp.slug ? comp.slug : undefined
  } catch {
    competition = undefined
  }
  await reloadAccounts($)
  const cards = (await $.store.get('cards')) as Partial<Cards> | undefined
  if (cards && typeof cards === 'object' && cards.open && typeof cards.open === 'object') {
    const all = cards.all === 'open' || cards.all === 'closed' ? cards.all : undefined
    await update($, cardsA, () => ({ ...(all ? { all } : {}), open: cards.open as Record<string, boolean> }))
  }
  const stored = await $.store.get('active')
  if (typeof stored === 'string' && accounts.some(a => a.alias === stored)) {
    await useAccount($, stored, true)
  } else {
    const envToken = await $.env.get('KAGGLE_API_TOKEN')
    active = accounts.find(a => a.tokenPath === envToken)?.alias ?? accounts.find(a => a.tokenPath === P?.defaultToken)?.alias
    await publishAccounts($)
  }
  // The pane opens only on /kaggle-monitor: opened here it came back in every new session.
  ticker?.cancel()
  ticker = $.clock.every(TICK_MS, () => void tick($))
  await detectCli($)
  await tick($)
}

/**
 * Says on the pane why a start or restart failed. It never rejects: the start runs on after session.start has
 * answered, so this copy of the module may have unloaded by now (a reload, the plugin turned off, a test's end),
 * and its every `$` call then rejects with no one left to catch it.
 */
async function startFailed($: EngineInterface, what: 'start' | 'restart', text: string) {
  try {
    $.ui.log(`kaggle-monitor: ${what} failed: ${text}`, { to: 'debug' })
    await say($, text, true)
  } catch {
    // unloaded: nobody to tell, and the next copy starts afresh
  }
}

/**
 * Sets the mod up again for the session that took over this process. Its pane starts empty (the host
 * held the old one's state); the accounts, kernels, readings and the poll come back as at a start.
 */
function restart($: EngineInterface, dir: string): Promise<void> {
  if (restarting) return restarting
  isStale = false
  stopAll()
  last.clear()
  toldAccounts = '' // a new conversation: tell it the accounts again
  prev = undefined
  restarting = (async () => {
    await $.command.register(COMMAND).catch(() => undefined)
    await $.command.register(UPDATE_COMMAND).catch(() => undefined)
    await init($, dir || cwd)
  })()
    .catch(err => startFailed($, 'restart', `The monitor could not start again: ${String(err)}`))
    .finally(() => {
      restarting = undefined
    })
  return restarting
}

export const register: Register = on => {
  // ---------------------------------------------------------- events

  on('session.start', async ($, e, next) => {
    const started = await next(e)
    // The command first: nothing below may keep it from being declared.
    await $.command.register(COMMAND)
    await $.command.register(UPDATE_COMMAND).catch(err => $.ui.log(`kg-update: not declared: ${String(err)}`, { to: 'debug' }))
    void init($, e.cwd).catch(err => startFailed($, 'start', `The monitor could not start: ${String(err)}`))
    return started
  })

  // /clear, /resume and a logout end the session and go on under another, with no session.start:
  // stop this one's poll and log readers, and set up again when the next one shows itself.
  on('session.end', ($, e, next) => {
    isStale = true
    stopAll()
    return next(e)
  })

  on('classic.SessionStart', async ($, e, next) => {
    const started = await next(e)
    if (isStale) void restart($, e.cwd)
    return started
  }).catch(($, e, next) => next(e))

  on('command.run', { command: 'kaggle-monitor' }, async ($, e) => {
    // A session change no SessionStart followed: the command sets the mod up again.
    if (isStale) await restart($, cwd)
    const [sub = '', arg = ''] = e.args.trim().split(/\s+/)
    if (sub === 'use') {
      if (!arg) return { text: `Usage: /kaggle-monitor use <alias> (${accounts.map(a => a.alias).join(', ') || 'no accounts yet'})` }
      const ok = await useAccount($, arg)
      return { text: ok ? `Kaggle account: ${arg}.` : `No account named ${arg}.` }
    }
    if (sub === 'refresh') {
      await refreshAll($)
      return { text: 'Refreshing from Kaggle.' }
    }
    const tab: Tab = sub === 'quota' || sub === 'quotas' ? 'quota' : sub === 'accounts' || sub === 'account' ? 'accounts' : 'activity'
    await update($, tabA, () => tab)
    const { isPlaced } = await $.ui.open({ id: PANE, title: TITLE, focus: true })
    void tick($)
    return { text: isPlaced ? `Kaggle pane open (${tab}).` : 'Kaggle pane opened; it shows once the window is wide enough.' }
  })

  // /kg-update: the update in code, from the prompt, with no turn of the model.
  on('command.run', { command: 'kg-update' }, async ($, e) => ({ text: await kgUpdate($, e.args) }))

  on('prompt.compose', async ($, e, next) => {
    if (isStale) void restart($, cwd)
    const composed = await next(e)
    const a = activeAccount()
    if (!isSwitched || !a) return composed
    return {
      sections: [
        ...composed.sections,
        {
          id: 'kaggle-grandmaster:account',
          scope: 'session',
          text:
            `Kaggle account for this session: "${a.alias}"${a.user ? ` (Kaggle user ${a.user})` : ''}. ` +
            'The kaggle-monitor mod set KAGGLE_API_TOKEN to that account\'s token file, so Kaggle CLI and kgkit calls run as it. ' +
            'The person switches accounts in the Kaggle pane (/kaggle-monitor accounts); do not change KAGGLE_API_TOKEN or KAGGLE_USERNAME yourself. ' +
            '`kgkit gpu push` runs a kernel as another registered account without switching (`--account <alias>`, the best fit for a `gpu build` run).',
        },
      ],
    }
  })

  // The accounts and their quotas reach the model with the prompt (not the system prompt, whose cache a reading
  // would break): the first prompt, then only when an account or a whole hour changed, or an account was added or
  // removed.
  on('classic.UserPromptSubmit', async ($, e, next) => {
    const r = await next(e)
    const lines = accountNews.splice(0)
    const b = accountsBrief(accounts, active, await read($, quotasA))
    if (b && (b.key !== toldAccounts || lines.length)) {
      lines.push(b.text)
      toldAccounts = b.key
    }
    if (!lines.length) return r
    return { ...r, additionalContext: [...(r.additionalContext ?? []), `[kaggle-monitor] ${lines.join(' ')}`] }
  }).catch(($, e, next) => next(e))

  // A submit or a push makes the pane look again soon, rather than at its idle pace.
  on('tool.call', { tool: 'Bash' }, async ($, e, next) => {
    const ran = await next(e)
    if (/competitions\s+submit\b/.test(e.command)) last.delete('subs')
    if (/kernels\s+push\b|kgkit\s+gpu\s+push\b/.test(e.command)) {
      for (const a of accounts) last.delete(`kernels:${a.alias}`)
    }
    return ran
  }).catch(($, e, next) => next(e))

  // ---------------------------------------------------------- the pane

  on('ui.render', { component: 'Pane', requestId: PANE }, async ($, e) => {
    const { Box, Text, Button, Input } = $.ui.resolve(e)
    const width = e.props.bodyColumns
    const isWide = width >= 90
    const tab = await read($, tabA)
    const note = await read($, noteA)
    const views = await read($, accountsA)
    const quotas = await read($, quotasA)
    const now = await $.clock.now()
    const act = views.find(v => v.isActive)
    const gpuQ = act ? quotas[act.alias]?.value?.find(r => r.resource === 'GPU') : undefined

    const tabButton = (id: Tab, key: string, label: string) => (
      <Button
        key={`tab-${id}`}
        hotkey={key}
        label={label}
        variant={tab === id ? 'primary' : undefined}
        dimColor={tab !== id}
        onPress={() => void update($, tabA, () => id)}
      />
    )

    const header = (
      <Box flexDirection="column">
        <Box flexDirection="row" flexWrap="wrap" columnGap={1}>
          {act ? <Text color="claude" bold>{act.alias}</Text> : <Text color="warning">no Kaggle account</Text>}
          {act?.user ? <Text dimColor>{act.user}</Text> : null}
          {gpuQ ? (
            <Text color={gpuQ.remainingH < gpuQ.totalH * 0.1 ? 'error' : undefined}>· GPU {h1(gpuQ.remainingH)}h left</Text>
          ) : null}
          {competition ? <Text dimColor>· {competition}</Text> : null}
        </Box>
        <Box flexDirection="row" columnGap={1}>
          {tabButton('activity', '1', 'Activity')}
          {tabButton('quota', '2', 'Quotas')}
          {tabButton('accounts', '3', 'Accounts')}
          <Button key="refresh" hotkey="r" label="Refresh" dimColor onPress={() => void refreshAll($)} />
        </Box>
        {note ? (
          <Box flexDirection="row" columnGap={1}>
            <Text color={note.isError ? 'error' : 'success'} wrap="wrap">
              {note.text}
            </Text>
            <Button key="note-x" label="x" plain dimColor onPress={() => void update($, noteA, () => null)} />
          </Box>
        ) : null}
      </Box>
    )

    // ---- Activity
    const activity = async () => {
      const m = await read($, machineA)
      const procs = await read($, procsA)
      const scope = await read($, scopeA)
      const kernels = await read($, kernelsA)
      const subs = await read($, subsA)
      const lives = await read($, liveA)
      const showLocal = await read($, showLocalA)

      const machineRows = m ? (
        <Box flexDirection="column">
          <Box flexDirection="row" flexWrap="wrap" columnGap={2}>
            <Text>
              CPU {m.cpuPct !== undefined ? `${Math.round(m.cpuPct)}%` : '-'}
              <Text dimColor>{m.cores ? ` of ${m.cores} cores` : ''}</Text>
            </Text>
            {m.memTotalMb ? (
              <Text>
                RAM {m.memUsedMb !== undefined ? `${(m.memUsedMb / 1024).toFixed(1)}/` : ''}
                {(m.memTotalMb / 1024).toFixed(1)} GB
              </Text>
            ) : null}
            {m.diskTotalGb ? (
              <Text color={m.diskFreeGb !== undefined && m.diskFreeGb < m.diskTotalGb * 0.05 ? 'error' : undefined}>
                Disk {Math.round(m.diskFreeGb ?? 0)} GB free<Text dimColor> of {Math.round(m.diskTotalGb)}</Text>
              </Text>
            ) : null}
          </Box>
          {m.gpus.map(g => (
            <Text key={`gpu-${g.index}`}>
              GPU{g.index} <Text dimColor>{g.name}</Text> {bar(g.util / 100, 10)} {Math.round(g.util)}%{' '}
              {(g.memUsedMb / 1024).toFixed(1)}/{(g.memTotalMb / 1024).toFixed(1)} GB
            </Text>
          ))}
          {m.gpus.length === 0 ? <Text dimColor>No NVIDIA GPU here (nvidia-smi not found).</Text> : null}
        </Box>
      ) : (
        <Text dimColor>Sampling this machine...</Text>
      )

      const cell = (w: number, text: string, color?: string) => (
        <Box width={w} flexShrink={0}>
          <Text color={color} wrap="truncate">
            {text}
          </Text>
        </Box>
      )
      const procRow = (p: Proc) =>
        isWide ? (
          <Box key={`p-${p.pid}`} flexDirection="column">
            <Box flexDirection="row">
              {cell(8, String(p.pid))}
              {cell(7, p.cpu !== undefined ? `${Math.round(p.cpu)}%` : '-', (p.cpu ?? 0) > 90 ? 'success' : undefined)}
              {cell(7, mb(p.memMb))}
              {cell(12, p.gpuMb !== undefined ? `${mb(p.gpuMb)}${p.gpuPct !== undefined ? ` ${Math.round(p.gpuPct)}%` : ''}` : '-')}
              {cell(13, p.readBps !== undefined || p.writeBps !== undefined ? `${rate(p.readBps)}/${rate(p.writeBps)}` : '-')}
              {cell(7, age(p.ageS))}
              <Box flexGrow={1}>
                <Text wrap="truncate">
                  <Text bold>{p.name}</Text> <Text>{p.what}</Text>
                  {p.isSession ? <Text dimColor> · this session</Text> : null}
                </Text>
              </Box>
            </Box>
            {p.detail ? (
              <Box paddingLeft={8}>
                <Text dimColor wrap="truncate">
                  {'└ '}
                  {p.detail}
                </Text>
              </Box>
            ) : null}
          </Box>
        ) : (
          <Box key={`p-${p.pid}`} flexDirection="column">
            <Text wrap="truncate">
              <Text bold>{p.name}</Text> {p.what}
            </Text>
            <Text dimColor wrap="truncate">
              {'  '}pid {p.pid} · cpu {p.cpu !== undefined ? `${Math.round(p.cpu)}%` : '-'} · mem {mb(p.memMb)}
              {p.gpuMb !== undefined ? ` · gpu ${mb(p.gpuMb)}` : ''}
              {p.readBps !== undefined ? ` · io ${rate(p.readBps)}/${rate(p.writeBps)}/s` : ''} · {age(p.ageS)}
            </Text>
            {p.detail ? (
              <Text dimColor wrap="truncate">
                {'  └ '}
                {p.detail}
              </Text>
            ) : null}
          </Box>
        )

      const kernelRows: { alias: string; k: Kernel }[] = []
      const kernelErrors: { alias: string; error: string }[] = []
      for (const v of views) {
        const f = kernels[v.alias]
        for (const k of f?.value ?? []) kernelRows.push({ alias: v.alias, k })
        if (f?.error) kernelErrors.push({ alias: v.alias, error: f.error })
      }
      kernelRows.sort((a, b) => Number(LIVE.has(b.k.status)) - Number(LIVE.has(a.k.status)) || (utc(b.k.lastRunTime) ?? 0) - (utc(a.k.lastRunTime) ?? 0))

      const running = kernelRows.filter(x => x.k.status === 'RUNNING')
      const others = kernelRows.filter(x => x.k.status !== 'RUNNING')
      const meterW = Math.max(8, Math.min(24, width - 46))
      const gb = (mbs: number) => (mbs / 1024).toFixed(1)
      const tone = (frac: number) => (frac >= 0.9 ? 'error' : frac >= 0.75 ? 'warning' : 'success')
      const meter = (key: string, label: string, frac: number, text: string, color?: string) => (
        <Box key={key} flexDirection="row" columnGap={1}>
          <Box width={5} flexShrink={0}>
            <Text>{label}</Text>
          </Box>
          {width >= 60 ? <Text color={color ?? tone(frac)}>{bar(frac, meterW)}</Text> : null}
          <Text wrap="truncate">{text}</Text>
        </Box>
      )

      const sparkRow = (key: string, label: string, values: (number | undefined)[], color: string | undefined, text: string) => (
        <Box key={key} flexDirection="row" columnGap={1}>
          <Box width={5} flexShrink={0}>
            <Text>{label}</Text>
          </Box>
          {width >= 60 ? <Text color={color}>{spark(values, meterW)}</Text> : null}
          <Text wrap="truncate">{text}</Text>
        </Box>
      )
      // a fold's training curve: the metric placed on its schedule (better is up), then the training loss
      const curveRows = (c: CurveLive, n: number) => {
        const st = curveState(c)
        const label = curveLabel(c, n)
        const id = `curve${c.fold ?? 'x'}`
        const rows = []
        if (st.last && st.best) {
          const ref = c.ref !== undefined ? ` · vs baseline ${(c.hi ? st.last[1] - c.ref : c.ref - st.last[1]) >= 0 ? '+' : '-'}${short(Number(Math.abs(st.last[1] - c.ref).toFixed(6)))}` : ''
          const word = { rising: 'rising', flat: 'flat', past_peak: 'past its peak', early: '' }[st.shape]
          rows.push(
            <Box key={id} flexDirection="row" columnGap={1}>
              <Box width={5} flexShrink={0}>
                <Text>{label}</Text>
              </Box>
              {width >= 60 ? <Text color={SHAPE_TONE[st.shape]}>{curveSpark(c.pts, c.of, c.hi, meterW, st.tol)}</Text> : null}
              <Text wrap="truncate">
                {`${short(st.last[1])} · best ${short(st.best[1])} @${c.unit === 'epoch' ? 'ep' : `${c.unit} `}${short(st.best[0])}` +
                  `${word ? ` · ${word}` : ''}${ref}`}
              </Text>
            </Box>,
          )
        }
        if (c.loss.length) {
          const lo = Math.min(...c.loss)
          const top = Math.max(...c.loss)
          rows.push(
            sparkRow(`${id}-loss`, n > 1 ? `Loss${c.fold ?? ''}`.slice(0, 5) : 'Loss', c.loss.map(v => (top > lo ? (v - lo) / (top - lo) : 0.5)),
              st.health.length ? 'error' : undefined,
              `train ${short(c.loss[c.loss.length - 1]!)}${c.valLoss !== undefined ? ` · val ${short(c.valLoss)}` : ''}`),
          )
        }
        return rows
      }
      const count = (x: number) => (Number.isInteger(x) ? String(x) : x.toFixed(1))
      const progressText = (p: NonNullable<KernelLive['progress']>) =>
        `${p.label} ${count(p.done)}/${count(p.total)}` +
        (p.epoch !== undefined ? ` · epoch ${p.epoch.toFixed(1)}` : '')
      const pct = (x: number | undefined) => (x === undefined ? '-' : `${Math.round(x)}%`)
      const gpuName = (g: [number, number, number, number, string]) => (g[4] ? ` · ${g[4].replace(/^Tesla\s+/i, '')}` : '')

      const cards = await read($, cardsA)
      const nRunning = running.length
      const isOpen = (c: Cards, ref: string) => c.open[ref] ?? (c.all ? c.all === 'open' : nRunning <= 1)
      const allOpen = running.every(x => isOpen(cards, x.k.ref))

      const liveCard = ({ alias, k }: { alias: string; k: Kernel }) => {
        const L = lives[k.ref]
        const hasReading = L?.readAt !== undefined
        // The session clock: the limit, the time left, and whether the script or the session has ended. Kaggle's
        // status lags, so a card past its limit or with a closed log stops counting its run time.
        const clk = clockOf(k, L, now)
        const look = LOOK[clk.phase]
        const border = clk.isNear || clk.isOver ? 'warning' : look.color
        const notes: EndNote[] = [...endNotes(clk, L, k.ref, now), ...curveNotes(L?.curves)]
        // A quiet log says nothing: a slow step can print nothing for many minutes, and a reader on a dead connection
        // reconnects by itself after SILENT_MS. Readings come on a timer (KG_MONITOR_S), so a gap in them is one, while
        // the script runs.
        const isStale = hasReading && !clk.isScriptDone && !clk.isOver && !clk.isClosed && now - (L?.readAt ?? 0) > STALE_MS
        const runFor = clk.ranMs !== undefined ? age(clk.ranMs / 1000) : age((now - (utc(k.lastRunTime) ?? now)) / 1000)
        const open = isOpen(cards, k.ref)
        const toggle = () => void setCards($, c => ({ ...c, open: { ...c.open, [k.ref]: !isOpen(c, k.ref) } }))
        const title = (
          <Button key={`card-${k.ref}`} plain onPress={toggle}>
            {open ? '▾ ' : '▸ '}
            <Text color={look.color} dimColor={!look.color} bold>
              {look.label}
            </Text>{' '}
            <Text bold>{k.ref}</Text>
            <Text dimColor>
              {' '}
              · {alias} · {runFor} ·{' '}
            </Text>
            <Text color={clk.isNear || clk.isOver ? 'warning' : undefined} dimColor={!clk.isNear && !clk.isOver}>
              {limitText(clk)}
            </Text>
          </Button>
        )
        // folded, a card says what happened, not what to do about it
        const noteRows = (isShort: boolean) =>
          notes.filter(n => !isShort || !n.isAdvice).map((n, i) => (
            <Text key={`note-${i}`} color={n.tone} dimColor={!n.tone} wrap={isShort ? 'truncate' : 'wrap'}>
              {isShort ? '  └ ' : ''}
              {n.text}
            </Text>
          ))
        const P = L?.progress

        if (!open) {
          const parts: string[] = []
          if (hasReading && L) {
            if (L.cpu !== undefined) parts.push(`CPU ${pct(L.cpu)}`)
            if (L.ram) parts.push(`RAM ${gb(L.ram[0])}/${gb(L.ram[1])} GB`)
            if (L.gpus?.length) parts.push(`GPU ${L.gpus.map(g => `${g[1]}%`).join(' ')}`)
          }
          if (P) parts.push(progressText(P))
          for (const c of L?.curves ?? []) {
            const st = curveState(c)
            if (st.last) parts.push(`${curveLabel(c, L?.curves?.length ?? 1)} ${short(st.last[1])} ${ARROW[st.shape]}`.trimEnd())
          }
          const newest = L?.tail?.[L.tail.length - 1] ?? L?.lastLine
          // Closed or open, a running card keeps its border: the cards stay apart when several are folded.
          return (
            <Box key={`live-${k.ref}`} flexDirection="column" borderStyle="round" borderColor={border} borderDimColor={!border} paddingX={1}>
              <Box flexDirection="row" columnGap={1}>
                <Box flexShrink={0}>{title}</Box>
                <Text dimColor wrap="truncate">
                  {parts.length ? `· ${parts.join(' · ')}` : L?.heardAt ? '· no readings' : '· connecting...'}
                </Text>
              </Box>
              {/* what it says of the end matters more than its last log line */}
              {notes.length ? (
                noteRows(true)
              ) : newest ? (
                <Text dimColor wrap="truncate">
                  {'  └ '}
                  {newest}
                </Text>
              ) : null}
            </Box>
          )
        }

        const H = L?.hist ?? []
        const St = L?.stats
        return (
          <Box key={`live-${k.ref}`} flexDirection="column" borderStyle="round" borderColor={border} borderDimColor={!border} paddingX={1}>
            {title}
            {noteRows(false)}
            {P ? meter('prog', 'Prog', P.done / P.total, progressText(P), RUNNING_BLUE) : null}
            {(L?.curves ?? []).flatMap(c => curveRows(c, L?.curves?.length ?? 1))}
            {hasReading && L ? (
              <Box flexDirection="column">
                {L.cpu !== undefined
                  ? sparkRow('cpu', 'CPU', H.map(x => (x.cpu === undefined ? undefined : x.cpu / 100)), tone(L.cpu / 100),
                      `${pct(L.cpu)} now · avg ${pct(St?.cpuAvg)}${L.cores ? ` · ${L.cores} cores` : ''}`)
                  : null}
                {L.ram
                  ? sparkRow('ram', 'RAM', H.map(x => (x.ram === undefined ? undefined : x.ram / L.ram![1])), tone(L.ram[0] / L.ram[1]),
                      `${gb(L.ram[0])} / ${gb(L.ram[1])} GB${St?.ramPeak !== undefined ? ` · peak ${gb(St.ramPeak)}` : ''}`)
                  : null}
                {(L.gpus ?? []).map((g, i) =>
                  sparkRow(`gpu${g[0]}`, `GPU${g[0]}`, H.map(x => (x.gpu?.[i] === undefined ? undefined : x.gpu[i]! / 100)),
                    g[1] < 30 ? 'warning' : 'success',
                    `${g[1]}% now · avg ${pct(St?.gpuAvg?.[i])} · ${gb(g[2])} / ${gb(g[3])} GB` +
                      `${St?.gmemPeak?.[i] !== undefined ? `, peak ${gb(St.gmemPeak[i]!)}` : ''}${gpuName(g)}`),
                )}
                {L.gpus && L.gpus.length === 0 ? <Text dimColor>No GPU in this session.</Text> : null}
                {L.disk ? meter('disk', 'Disk', L.disk[0] / L.disk[1], `${gb(L.disk[0])} / ${gb(L.disk[1])} GB  /kaggle/working`) : null}
                {L.doing?.length ? (
                  <Text wrap="truncate">
                    <Text dimColor>Doing </Text>
                    {L.doing.join(' · ')}
                  </Text>
                ) : null}
                {isStale ? <Text color="warning">Last reading {age((now - (L.readAt ?? now)) / 1000)} ago.</Text> : null}
              </Box>
            ) : L?.error ? (
              <Text color="error" wrap="wrap">
                Could not follow its log: {L.error}
              </Text>
            ) : L?.heardAt ? (
              <Text dimColor wrap="wrap">
                Its log has no resource readings. Kernels built by kgkit gpu build print them, and gpu push or a kaggle
                kernels push Claude runs adds the monitor to other kernels unless their code says kgmon: off; for a
                kernel pushed another way, paste kaggle-grandmaster's kgkit/kaggle_monitor_cell.py as its first cell.
              </Text>
            ) : (
              <Text dimColor>Connecting to its live log...</Text>
            )}
            {(L?.tail ?? (L?.lastLine ? [L.lastLine] : [])).map((t, i) => (
              <Box key={`log-${i}`} flexDirection="row" columnGap={1}>
                <Box width={5} flexShrink={0}>
                  <Text dimColor>{i === 0 ? 'Log' : ''}</Text>
                </Box>
                <Text dimColor wrap="truncate">
                  {t}
                </Text>
              </Box>
            ))}
          </Box>
        )
      }

      return (
        <Box flexDirection="column" rowGap={1}>
          <Box flexDirection="column" rowGap={1}>
            <Box flexDirection="row" columnGap={1}>
              <Text bold>Running on Kaggle ({running.length})</Text>
              {running.length ? (
                <Button
                  key="cards-all"
                  hotkey="u"
                  label={allOpen ? 'Hide all' : 'Show all'}
                  dimColor
                  onPress={() => void setCards($, () => ({ all: allOpen ? 'closed' : 'open', open: {} }))}
                />
              ) : null}
            </Box>
            {running.length === 0 ? (
              <Text dimColor>
                {cli ? (Object.keys(kernels).length ? 'No kernel is running on any account.' : 'Reading your kernels...') : 'Waiting for the Kaggle CLI.'}
              </Text>
            ) : null}
            <Box flexDirection="column">{running.map(liveCard)}</Box>
          </Box>
          <Box flexDirection="column">
            <Text bold>Other kernels, last 24 h</Text>
            {others.length === 0 && kernelErrors.length === 0 ? <Text dimColor>None.</Text> : null}
            {others.map(({ alias, k }) => (
              <Box key={`k-${k.ref}`} flexDirection="row" columnGap={1}>
                <Box width={11} flexShrink={0}>
                  <Text color={statusColor(k.status)} dimColor={statusColor(k.status) === undefined}>
                    {k.status}
                  </Text>
                </Box>
                <Text wrap="truncate">
                  {k.ref}
                  <Text dimColor>
                    {' '}
                    · {alias} · {age((now - (utc(k.lastRunTime) ?? now)) / 1000)} ago
                  </Text>
                </Text>
              </Box>
            ))}
            {kernelErrors.map(x => (
              <Text key={`ke-${x.alias}`} color="error" dimColor wrap="truncate">
                {x.alias}: {x.error}
              </Text>
            ))}
          </Box>
          {competition ? (
            <Box flexDirection="column">
              <Text bold>
                Submissions · {competition}
                <Text dimColor>{act ? ` as ${act.alias}` : ''}</Text>
              </Text>
              {subs?.error ? <Text color="error" dimColor>{subs.error}</Text> : null}
              {!subs?.value ? <Text dimColor>{act ? 'Reading...' : 'Choose an account on the Accounts tab.'}</Text> : null}
              {subs?.value?.items.length === 0 ? <Text dimColor>No submissions yet.</Text> : null}
              {(subs?.value?.items ?? []).map(s => (
                <Box key={`s-${s.ref}`} flexDirection="row" columnGap={1}>
                  <Box width={9} flexShrink={0}>
                    <Text color={statusColor(s.status)} dimColor={statusColor(s.status) === undefined}>
                      {s.status}
                    </Text>
                  </Box>
                  <Box width={9} flexShrink={0}>
                    <Text bold={s.status === 'COMPLETE'}>{s.publicScore ?? '-'}</Text>
                  </Box>
                  <Text wrap="truncate">
                    {s.fileName}
                    <Text dimColor>
                      {' '}
                      · {age((now - (utc(s.date) ?? now)) / 1000)} ago{s.description ? ` · ${s.description}` : ''}
                    </Text>
                  </Text>
                </Box>
              ))}
            </Box>
          ) : null}
          <Box flexDirection="column">
            <Button
              key="local"
              hotkey="c"
              label={showLocal ? '▾ This computer' : '▸ This computer (local processes)'}
              dimColor={!showLocal}
              onPress={() => void update($, showLocalA, v => !v)}
            />
            {showLocal ? (
              <Box flexDirection="column" rowGap={1}>
                {machineRows}
                <Box flexDirection="column">
                  <Box flexDirection="row" columnGap={1}>
                    <Text bold>Processes ({procs.length})</Text>
                    <Button
                      key="scope"
                      hotkey="s"
                      label={scope === 'ml' ? 'ML work + this session' : 'this session only'}
                      dimColor
                      onPress={() => void update($, scopeA, x => (x === 'ml' ? 'session' : 'ml'))}
                    />
                  </Box>
                  {isWide ? (
                    <Box flexDirection="row">
                      {cell(8, 'PID')}
                      {cell(7, 'CPU')}
                      {cell(7, 'MEM')}
                      {cell(12, 'GPU mem/sm')}
                      {cell(13, 'DISK r/w /s')}
                      {cell(7, 'AGE')}
                      <Text dimColor>WHAT</Text>
                    </Box>
                  ) : null}
                  {procs.length === 0 ? <Text dimColor>Nothing running: no training, notebook, Kaggle CLI or session task.</Text> : null}
                  {procs.map(procRow)}
                  {m?.note ? <Text dimColor>{m.note}</Text> : null}
                </Box>
              </Box>
            ) : null}
          </Box>
        </Box>
      )
    }

    // ---- Quotas
    const quotaTab = () => {
      const barW = Math.max(8, Math.min(30, width - 56))
      const totals = new Map<string, number>()
      for (const v of views) for (const r of quotas[v.alias]?.value ?? []) totals.set(r.resource, (totals.get(r.resource) ?? 0) + r.remainingH)
      return (
        <Box flexDirection="column" rowGap={1}>
          {views.length === 0 ? <Text dimColor>No accounts yet: add one on the Accounts tab.</Text> : null}
          {totals.size > 1 || views.length > 1 ? (
            <Text>
              Left across {views.length} accounts:{' '}
              {[...totals].map(([res, hrs]) => `${res} ${h1(hrs)}h`).join(' · ')}
            </Text>
          ) : null}
          {views.map(v => {
            const q = quotas[v.alias]
            return (
              <Box key={`q-${v.alias}`} flexDirection="column">
                <Text>
                  <Text color={v.isActive ? 'claude' : undefined} bold>
                    {v.isActive ? '● ' : '  '}
                    {v.alias}
                  </Text>
                  <Text dimColor>
                    {v.user ? ` ${v.user}` : ''}
                    {q?.fetchedAt ? ` · updated ${age((now - q.fetchedAt) / 1000)} ago` : ''}
                    {q?.isLoading ? ' · reading...' : ''}
                  </Text>
                </Text>
                {(q?.value ?? []).map(r => {
                  const left = r.totalH ? r.remainingH / r.totalH : 0
                  const color = left < 0.1 ? 'error' : left < 0.3 ? 'warning' : 'success'
                  return (
                    <Box key={`q-${v.alias}-${r.resource}`} flexDirection="row" columnGap={1} paddingLeft={2}>
                      <Box width={4} flexShrink={0}>
                        <Text>{r.resource}</Text>
                      </Box>
                      {width >= 60 ? <Text color={color}>{bar(r.totalH ? r.usedH / r.totalH : 0, barW)}</Text> : null}
                      <Text>
                        <Text color={color} bold>
                          {h1(r.remainingH)}h left
                        </Text>
                        <Text dimColor>
                          {' '}
                          of {h1(r.totalH)}h{until(r.refreshAt, now) ? ` · ${until(r.refreshAt, now)}` : ''}
                        </Text>
                      </Text>
                    </Box>
                  )
                })}
                {q?.error ? (
                  <Box paddingLeft={2}>
                    <Text color="error" wrap="wrap">
                      {q.error}
                    </Text>
                  </Box>
                ) : null}
                {!q ? (
                  <Box paddingLeft={2}>
                    <Text dimColor>{cli ? 'Reading...' : 'Waiting for the Kaggle CLI.'}</Text>
                  </Box>
                ) : null}
              </Box>
            )
          })}
        </Box>
      )
    }

    // ---- Accounts
    const accountsTab = async () => {
      const confirm = await read($, confirmA)
      const c = await read($, cliA)
      return (
        <Box flexDirection="column" rowGap={1}>
          <Box flexDirection="column">
            {views.length === 0 ? <Text dimColor>No Kaggle account registered yet.</Text> : null}
            {views.map(v => (
              <Box key={`a-${v.alias}`} flexDirection="row" flexWrap="wrap" columnGap={1}>
                <Text color={v.isActive ? 'claude' : undefined} bold>
                  {v.isActive ? '●' : '○'} {v.alias}
                </Text>
                <Text>{v.user ?? '?'}</Text>
                <Text dimColor wrap="truncate">
                  {v.tokenPath}
                </Text>
                {!v.hasToken ? <Text color="error">token file missing</Text> : null}
                {v.isActive ? (
                  <Text color="claude">in use</Text>
                ) : (
                  <Button key={`use-${v.alias}`} label="Use" variant="primary" onPress={() => void useAccount($, v.alias)} />
                )}
                <Button
                  key={`rm-${v.alias}`}
                  label={confirm === v.alias ? 'Press again to remove' : 'Remove'}
                  dimColor={confirm !== v.alias}
                  onPress={() => void removeAccount($, v.alias)}
                />
              </Box>
            ))}
          </Box>
          <Box flexDirection="column" borderStyle="round" borderDimColor paddingX={1}>
            <Text bold>Add an account, or replace an account's token</Text>
            <Input
              key={`alias-${formGen}`}
              label="Alias  "
              placeholder="acc4"
              onInput={v => {
                formAlias = v
              }}
              onSubmit={v => {
                formAlias = v
              }}
              submitLabel="next"
            />
            <Input
              key={`token-${formGen}`}
              label="Token  "
              placeholder="paste the API token, or the path of a token file"
              onInput={v => {
                formToken = v
              }}
              onSubmit={v => {
                formToken = v
                void addAccount($)
              }}
              submitLabel="add"
            />
            <Box flexDirection="row" columnGap={1}>
              <Button key="add" label="Add account" variant="primary" onPress={() => void addAccount($)} />
            </Box>
            <Text dimColor wrap="wrap">
              Get a token at kaggle.com/settings, API, Generate New Token. A pasted token shows in the field while you type, is
              checked with Kaggle, then saved to ~/.kaggle/access_token_{'<alias>'} (readable by you alone) and never shown again.
              ~/.kaggle/kg_accounts.json keeps only the alias, the username and the file's path.
            </Text>
          </Box>
          <Box flexDirection="column">
            <Text>
              <Text bold>Kaggle CLI </Text>
              {c.isChecking ? (
                <Text dimColor>looking...</Text>
              ) : c.argv ? (
                <Text dimColor>
                  {c.version} · {c.argv.join(' ')}
                </Text>
              ) : (
                <Text color="error">{c.error ?? 'not found'}</Text>
              )}
            </Text>
            <Input
              key="cli-path"
              label="Path   "
              placeholder="another kaggle executable, e.g. ~/miniconda3/envs/kaggle/bin/kaggle"
              onInput={v => {
                cliPathInput = v
              }}
              onSubmit={v => void setCliPath($, v || cliPathInput)}
              submitLabel="use"
            />
          </Box>
        </Box>
      )
    }

    const body = tab === 'quota' ? quotaTab() : tab === 'accounts' ? await accountsTab() : await activity()

    return (
      <Box flexDirection="column" rowGap={1}>
        {header}
        {body}
      </Box>
    )
  })
}
