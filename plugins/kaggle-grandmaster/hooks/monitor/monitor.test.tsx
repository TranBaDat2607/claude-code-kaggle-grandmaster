import type { EngineInterface } from 'claude-code'
import { expect, test } from 'claude-code/testing'

import type { Kernel, KernelLive } from '../../types'
import { describe, lastLine } from './describe'
import { type Paths, accountsBrief, editRegistry, parseKgmon, parseQuota, status, submissions, utc } from './kaggle'
import { HISTORY_MAX, LOSS_MAX, LiveTracker, curveNotes, curveSpark, curveState, parseKgcurve, parseProgress, spark } from './live'
import { etime, parseGpus } from './probe'
import { age, clockOf, endNotes, limitText, runOf, toastKey } from './session'

// The test kit's runtime has timers; its type library does not name them.
const sleep = (ms: number) =>
  new Promise<void>(resolve => (globalThis as unknown as { setTimeout: (fn: () => void, ms: number) => void }).setTimeout(resolve, ms))

const PANE = {
  plugin: 'kaggle-grandmaster',
  component: 'Pane',
  requestId: 'kaggle-monitor',
  props: {
    title: 'Kaggle',
    isFocused: true,
    bodyColumns: 100,
    placement: 'dock',
    scroll: { offset: 0, bodyRows: 40 },
    view: {},
  },
} as const

const HOME_PATHS: Paths = {
  home: '/home/u',
  sep: '/',
  kaggleDir: '/home/u/.kaggle',
  registry: '/home/u/.kaggle/kg_accounts.json',
  defaultToken: '/home/u/.kaggle/access_token',
}

/**
 * kg_accounts.json as the engine serves it: a version that moves on every write, and `ifVersion` honoured.
 * `others` are writes another session makes, one just before each of the mod's next writes lands. `$` is
 * the slice of a plugin's `$` the registry code calls (the test's own `$` is the engine's, with no `fs`);
 * `stat`, `read` and `write` answer the same as hooks.
 */
function registryFile(initial?: string) {
  const f = { text: initial, version: initial === undefined ? 0 : 1, tries: [] as (number | undefined)[], others: [] as string[] }
  const stat = () => {
    if (f.text === undefined) throw new Error(`stat ${HOME_PATHS.registry} failed: ENOENT`)
    return { kind: 'file' as const, size: f.text.length, mtimeMs: f.version, isLink: false, version: f.version }
  }
  const read = () => {
    if (f.text === undefined) throw new Error(`ENOENT: ${HOME_PATHS.registry}`)
    return f.text
  }
  const write = (text: string, ifVersion?: number) => {
    f.tries.push(ifVersion)
    const other = f.others.shift()
    if (other !== undefined) {
      f.text = other
      f.version++
    }
    if (ifVersion !== undefined && ifVersion !== f.version) return { isSet: false, version: f.version }
    f.text = text
    f.version++
    return ifVersion === undefined ? undefined : { isSet: true, version: f.version }
  }
  const fs = {
    stat: async () => stat(),
    read: async () => read(),
    write: async (_: string, text: string, options?: { ifVersion: number }) => write(text, options?.ifVersion),
  }
  return {
    f,
    $: { fs } as unknown as EngineInterface,
    stat: () => ({ value: stat() }),
    read: () => ({ value: read() }),
    write: (e: { text: string; ifVersion?: number }) => ({ value: write(e.text, e.ifVersion) }),
  }
}

test('a registry save re-reads what another session changed and keeps it: an add, a removal', async () => {
  const file = registryFile(JSON.stringify({ main: { user: 'me' } }))
  // another session's pane adds acc8 between this one's read and its write: that write misses, the next keeps both
  file.f.others.push(JSON.stringify({ main: { user: 'me' }, acc8: { user: 'u8' } }))
  const added = await editRegistry(file.$, HOME_PATHS, true, entries => {
    entries.acc7 = { user: 'u7', token_file: '~/.kaggle/access_token_acc7' }
  })
  expect(typeof added === 'string' ? added : Object.keys(added.entries)).toEqual(['main', 'acc8', 'acc7'])
  expect(JSON.parse(file.f.text!)).toEqual({ main: { user: 'me' }, acc8: { user: 'u8' }, acc7: { user: 'u7', token_file: '~/.kaggle/access_token_acc7' } })
  expect(file.f.tries).toEqual([1, 2]) // every write is conditional: the first missed, the second landed

  // removing acc7 while another session adds acc9: acc9 stays
  file.f.others.push(JSON.stringify({ ...JSON.parse(file.f.text!), acc9: { user: 'u9' } }))
  await editRegistry(file.$, HOME_PATHS, true, entries => {
    delete entries.acc7
  })
  expect(Object.keys(JSON.parse(file.f.text!))).toEqual(['main', 'acc8', 'acc9'])
})

test('a registry save gives up after 3 clashes, and never writes over a file it cannot read as JSON', async () => {
  const file = registryFile(JSON.stringify({ main: {} }))
  for (const n of [1, 2, 3]) file.f.others.push(JSON.stringify({ main: {}, [`other${n}`]: {} }))
  const r = await editRegistry(file.$, HOME_PATHS, true, entries => {
    entries.acc7 = { user: 'u7' }
  })
  expect(r).toMatch(/changed by something else 3 times/)
  expect(JSON.parse(file.f.text!)).toEqual({ main: {}, other3: {} }) // the other writer's, untouched
  expect(file.f.tries.length).toBe(3)

  // half written (or hand-broken): read again, and in the end left as it is
  file.f.text = '{"main": {'
  file.f.tries = []
  const broken = await editRegistry(file.$, HOME_PATHS, true, entries => {
    entries.acc7 = { user: 'u7' }
  })
  expect(broken).toMatch(/not valid JSON/)
  expect(file.f.text).toBe('{"main": {')
  expect(file.f.tries).toEqual([])
})

test('the first registry save creates the file with the default account, only while it is still absent', async () => {
  const file = registryFile()
  await editRegistry(file.$, HOME_PATHS, true, entries => {
    entries.acc7 = { user: 'u7', token_file: '~/.kaggle/access_token_acc7' }
  })
  expect(file.f.tries).toEqual([0])
  expect(JSON.parse(file.f.text!)).toEqual({ main: {}, acc7: { user: 'u7', token_file: '~/.kaggle/access_token_acc7' } })

  // no default token, and another session creates the file first: its accounts are kept, no `main` is made up
  const late = registryFile()
  late.f.others.push(JSON.stringify({ acc8: { user: 'u8' } }))
  await editRegistry(late.$, HOME_PATHS, false, entries => {
    entries.acc7 = { user: 'u7' }
  })
  expect(late.f.tries).toEqual([0, 1])
  expect(JSON.parse(late.f.text!)).toEqual({ acc8: { user: 'u8' }, acc7: { user: 'u7' } })
})

test("a kernel's toast key: one per kernel, in the characters a key takes, at most 64", async () => {
  const ok = /^[A-Za-z0-9_-]{1,64}$/
  for (const ref of ['u/train', 'a-very-long-user-name/' + 'x'.repeat(50), 'a/b_c', 'a_b/c']) expect(toastKey(ref)).toMatch(ok)
  expect(toastKey('u/train')).toBe(toastKey('u/train'))
  expect(toastKey('a/b_c')).not.toBe(toastKey('a_b/c'))
  expect(toastKey('u/' + 'x'.repeat(60) + '1')).not.toBe(toastKey('u/' + 'x'.repeat(60) + '2'))
})

test('a command line reads as what it does', async () => {
  expect(describe('python train.py --fold 3 --model convnext_tiny --epochs 20').what).toBe(
    'Training a model: fold 3, convnext_tiny, 20 epochs',
  )
  expect(describe('/usr/bin/python3 -u -m kgkit gpu wait me/k').what).toBe('Waiting for a Kaggle kernel to finish')
  expect(describe('kaggle competitions submit -c s6e10 -f sub.csv -m x').what).toBe('Submitting to Kaggle (s6e10)')
  expect(describe('"C:\\Py\\python.exe" infer.py').what).toBe('Running inference')
  expect(describe('torchrun --nproc_per_node 2 train_seg.py').name).toBe('train_seg.py')
})

test("a log's last line is its latest progress redraw, controls removed", async () => {
  expect(lastLine('epoch 1\n 10%|#  | 1/10\r 20%|## | 2/10\r\n')).toBe('20%|## | 2/10')
  expect(lastLine('\u001b[32mok\u001b[0m done\n\n')).toBe('ok done')
})

test('quota rows, statuses, times and GPUs parse', async () => {
  const rows = parseQuota(
    '[{"resource":"GPU","used":"29.75h","remaining":"0.25h","total":"30.00h","refreshAt":"2026-11-07T00:00:00+00:00"},' +
      '{"resource":"TPU","used":"0.00h","remaining":"20.00h","total":"20.00h"}]',
  )
  expect(rows.map(r => [r.resource, r.remainingH, r.totalH])).toEqual([
    ['GPU', 0.25, 30],
    ['TPU', 20, 20],
  ])
  expect(status('KernelWorkerStatus.RUNNING')).toBe('RUNNING')
  expect(utc('2026-11-04T22:05:29.263000')).toBe(Date.UTC(2026, 10, 4, 22, 5, 29, 263))
  expect(etime('1-02:03:04')).toBe(93784)
  const g = parseGpus('0, NVIDIA RTX 4090, 87, 18000, 24564\n', '4242, 17000\n', '# gpu pid type sm mem\n 0 4242 C 85 40\n')
  expect(g.devs[0]?.name).toBe('RTX 4090')
  expect(g.memByPid.get(4242)).toBe(17000)
  expect(g.smByPid.get(4242)).toBe(85)
})

test('the pane draws its tabs and switches to Accounts, on every surface', async ($, on) => {
  // Nothing sits beneath the plugin: this hook stands for the engine's clock.
  on('clock.now', () => ({ value: Date.UTC(2026, 10, 6) }))
  for (const surface of ['terminal', 'desktop'] as const) {
    const ui = await $.ui.mount({ ...PANE, surface })
    expect((await ui.find({ type: 'Text', text: /no Kaggle account/ }))?.text).toBe('no Kaggle account')
    await ui.press({ key: 'tab-accounts' })
    expect((await ui.find({ type: 'Text', text: /No Kaggle account registered/ }))?.text).toBe(
      'No Kaggle account registered yet.',
    )
    expect(await ui.find({ type: 'Input', key: 'token-0' })).toBeDefined()
    await ui.press({ key: 'tab-quota' })
    expect(await ui.find({ type: 'Text', text: /No accounts yet/ })).toBeDefined()
    await ui.press({ key: 'tab-activity' })
    await ui.unmount()
  }
})

test('session start declares /kaggle-monitor, then /kg-update, before anything else can fail', async ($, on) => {
  const registered: string[] = []
  on('command.register', (_, e) => {
    registered.push(e.name)
    return { value: { command: e.name } }
  })
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  // Nothing else answers here, so the start that runs on after session.start fails at its first look around.
  let noted = (_: unknown) => {}
  const note = new Promise<unknown>(resolve => (noted = resolve))
  on('state.set', ($, e, next) => {
    if (e.key === 'note') noted(e.value)
    return next(e)
  })
  await $.session.start({ cwd: '/', surface: 'terminal', isInteractive: true })
  expect(registered).toEqual(['kaggle-monitor', 'kg-update'])
  // Waited for, so its note is written while the test runs: past its end the write would be refused.
  expect(JSON.stringify(await note)).toContain('The monitor could not start')
})

test('/kg-update runs kgkit.update with the first Python that answers, and shows its text', async ($, on) => {
  const ran: { argv: readonly string[]; env?: Record<string, string> }[] = []
  on('env.get', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('process.run', (_, e) => {
    const done = (exitCode: number, stdout: string, stderr = '') => ({
      value: { exitCode, stdout, stderr, isStdoutTruncated: false, isStderrTruncated: false },
    })
    if (e.argv[0] === 'uname') return done(0, 'Linux\n')
    ran.push({ argv: e.argv, env: e.init?.env })
    if (e.argv[0] === 'python3') return done(1, '', 'No module named kgkit.update\n')
    const apply = e.argv.includes('--apply')
    const text = apply ? 'Updated: ran claude plugin update x --scope user\nNext: type /reload-plugins' : 'kaggle-grandmaster: Run: claude plugin update x'
    return done(0, `noise\n${JSON.stringify({ text, updated: apply })}\n`)
  })
  const updated = await $.command.run({ command: 'kg-update', args: '', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  expect(updated.text).toContain('type /reload-plugins')
  expect(ran.map(r => r.argv.join(' '))).toEqual(['python3 -m kgkit.update --apply', 'python -m kgkit.update --apply'])
  expect(ran[1]?.env?.PYTHONPATH).toBeTruthy() // the plugin's folder: kgkit is imported from there
  ran.length = 0
  const checked = await $.command.run({ command: 'kg-update', args: 'check', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  expect(checked.text).toBe('Run: claude plugin update x') // the engine heads it with the plugin's name
  expect(ran.map(r => r.argv.join(' '))).toEqual(['python3 -m kgkit.update', 'python -m kgkit.update'])
  const usage = await $.command.run({ command: 'kg-update', args: 'now please', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  expect(usage.text).toContain('Usage: /kg-update')
})

test('/kg-update says what it tried when no Python runs kgkit', async ($, on) => {
  on('env.get', (_, e) => ({ value: e.name === 'KGKIT_PYTHON' ? '/opt/py' : undefined }))
  on('ui.toast', () => ({ value: undefined }))
  // No Python here: only uname answers, every other process.run rejects.
  on('process.run', (_, e, next) =>
    e.argv[0] === 'uname'
      ? { value: { exitCode: 0, stdout: 'Linux\n', stderr: '', isStdoutTruncated: false, isStderrTruncated: false } }
      : next(e))
  const r = await $.command.run({ command: 'kg-update', args: '', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  expect(r.text).toContain('Could not update')
  expect(r.text).toContain('(/opt/py: ')
  expect(r.text).toContain('; python3: ')
  expect(r.text).toContain('KGKIT_PYTHON')
})

test('session start in a competition workspace does not open the pane by itself', async ($, on) => {
  const opened: string[] = []
  let isCompetitionRead = false
  let ticked = () => {}
  const firstTick = new Promise<void>(resolve => (ticked = resolve))
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('ui.open', (_, e) => {
    opened.push(e.id)
    return { value: { isPlaced: true } }
  })
  on('ui.panes', () => {
    ticked()
    return { value: [] }
  })
  on('env.get', () => ({ value: undefined }))
  on('store.get', () => ({ value: undefined }))
  on('clock.now', () => ({ value: Date.UTC(2026, 10, 7) }))
  on('clock.every', () => new Promise(() => {})) // the polling timer never fires here
  on('process.run', () => {
    throw new Error('no processes in this test')
  })
  on('fs.exists', () => ({ value: false }))
  on('fs.read', (_, e) => {
    if (e.path === '/ws/.kaggle-gm/competition.json') {
      isCompetitionRead = true
      return { value: JSON.stringify({ slug: 'playground-s6e11' }) }
    }
    throw new Error(`ENOENT: ${e.path}`)
  })
  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await firstTick // the start runs on after it answers; its last step is a first look at the panes
  expect(isCompetitionRead).toBe(true)
  expect(opened).toEqual([]) // the pane waits for /kaggle-monitor
})

test('session start with an account writes nothing to the status line: the pane shows it', async ($, on) => {
  const statuses: (string | undefined)[] = []
  let ticked = () => {}
  const firstTick = new Promise<void>(resolve => (ticked = resolve))
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('ui.status', (_, e) => {
    statuses.push(e.text)
    return { value: undefined }
  })
  on('ui.panes', () => {
    ticked()
    return { value: [] }
  })
  on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('env.set', () => ({ value: {} }))
  on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : undefined }))
  on('store.set', () => ({ value: undefined }))
  on('clock.now', () => ({ value: Date.UTC(2026, 10, 7) }))
  on('clock.every', () => new Promise(() => {})) // the polling timer never fires here
  on('process.run', () => {
    throw new Error('no processes in this test')
  })
  on('fs.exists', (_, e) => ({ value: e.path === '/home/u/.kaggle/access_token' }))
  on('fs.read', (_, e) => {
    if (e.path === '/ws/.kaggle-gm/competition.json') return { value: JSON.stringify({ slug: 'playground-s6e11' }) }
    throw new Error(`ENOENT: ${e.path}`)
  })
  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await firstTick // the start runs on after it answers; its last step is a first look at the panes
  expect(statuses.filter(t => t !== undefined)).toEqual([])
})

test('a [kgmon] line reads as the Kaggle session\'s resources', async () => {
  const r = parseKgmon(
    '[kg   3.0m] [kgmon] {"v":1,"t":180,"cores":4.0,"cpu":97.5,"ram":[12000,30000],"disk":[900,20000],' +
      '"gpus":[[0,88,11000,15360,"Tesla T4"],[1,3,400,15360,"Tesla T4"]],"doing":["exp/f0 on gpu0"]}',
  )
  expect(r?.cpu).toBe(97.5)
  expect(r?.ram).toEqual([12000, 30000])
  expect(r?.gpus?.[1]).toEqual([1, 3, 400, 15360, 'Tesla T4'])
  expect(r?.doing).toEqual(['exp/f0 on gpu0'])
  expect(parseKgmon('epoch 3 loss 0.2')).toBeUndefined()
  expect(parseKgmon('[kgmon] {"v":2}')).toBeUndefined()
})

test('a running kernel draws its CPU, RAM, GPUs and disk', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = {
    accounts: { shape: 'accounts-1', value: [{ alias: 'acc2', user: 'u2', tokenPath: '~/.kaggle/t', hasToken: true, isActive: true }] },
    kernels: {
      shape: 'kernels-2',
      value: { acc2: { value: [{ ref: 'u2/train-b', title: 'train b', status: 'RUNNING', lastRunTime: '2026-11-06T11:00:00' }], fetchedAt: now } },
    },
    live: {
      shape: 'live-3',
      value: {
        'u2/train-b': {
          ref: 'u2/train-b', alias: 'acc2', isFollowing: true, heardAt: now, readAt: now, t: 3600, cpu: 97, cores: 4,
          ram: [12288, 30720], disk: [1024, 20480], gpus: [[0, 88, 11264, 15360, 'Tesla T4']], doing: ['exp/f0 on gpu0'],
          lastLine: 'epoch 3/10 loss 0.21',
        },
      },
    },
  }
  on('state.get', (_, e) => ({ value: e.key in seeded ? { value: seeded[e.key], version: 1 } : { value: undefined, version: 0 } }))
  for (const surface of ['terminal', 'desktop'] as const) {
    const ui = await $.ui.mount({ ...PANE, surface })
    for (const text of [/u2\/train-b/, /97% now · avg - · 4 cores/, /12\.0 \/ 30\.0 GB/, /88% now · avg - · 11\.0 \/ 15\.0 GB · T4/, /1\.0 \/ 20\.0 GB/, /exp\/f0 on gpu0/, /epoch 3\/10/]) {
      expect((await ui.find({ type: 'Text', text }))?.text).toMatch(text)
    }
    expect(await ui.find({ type: 'Text', text: /Processes \(/ })).toBeUndefined()
    await ui.unmount()
  }
})


test('a training log line reads as its progress', async () => {
  expect(parseProgress('{"epoch": 1.911, "step": 820, "of": 858, "loss": 0.0854, "lr": 1.1e-06}')).toEqual({
    label: 'step', done: 820, total: 858, epoch: 1.911,
  })
  expect(parseProgress('[train] {"epoch": 3, "epochs": 10, "val_auc": 0.91}')).toEqual({ label: 'epoch', done: 3, total: 10 })
  expect(parseProgress('Epoch 2:  45%|####5     | 450/1000 [01:02<01:16, 7.2it/s]')).toEqual({ label: 'Epoch 2', done: 450, total: 1000 })
  expect(parseProgress('fold 2/5 epoch 3/10 loss 0.21')).toEqual({ label: 'epoch', done: 3, total: 10 })
  expect(parseProgress('Step [120/400] loss 1.2')).toEqual({ label: 'step', done: 120, total: 400 })
  expect(parseProgress('loss 0.21 auc 0.93')).toBeUndefined()
})

test('a kernel log keeps its whole run: averages, peaks, thinned history, progress', async () => {
  const tr = new LiveTracker()
  for (let i = 0; i < 500; i++) {
    tr.reading({ t: i * 30, cpu: i % 2 ? 100 : 0, ram: [1000 + i, 30000], gpus: [[0, 50, 2000 + i, 15000, 'T4'], [1, 0, 0, 15000, 'T4']] })
    if (i >= 100 && i <= 200) tr.line(`{"step": ${(i - 100) * 10}, "of": 2000}`)
  }
  const st = tr.stats()
  expect(st.n).toBe(500)
  expect(st.cpuAvg).toBe(50)
  expect(st.ramPeak).toBe(1499)
  expect(st.gpuAvg).toEqual([50, 0])
  expect(st.gmemPeak).toEqual([2499, 0])
  const h = tr.history()
  expect(h.length).toBeLessThanOrEqual(HISTORY_MAX)
  expect(h.length).toBeGreaterThan(HISTORY_MAX / 2 - 2)
  expect(h[h.length - 1]!.t).toBe(499 * 30)
  expect(tr.progress).toEqual({ label: 'step', done: 1000, total: 2000 })
  tr.line('saving checkpoint')  // a line that counts nothing keeps the last progress
  expect(tr.progress?.done).toBe(1000)
  expect(tr.tail).toEqual(['{"step": 990, "of": 2000}', '{"step": 1000, "of": 2000}', 'saving checkpoint'])
  expect(spark([0, 0.5, 1, undefined], 6)).toBe('▁▅█   ')
  expect(spark(Array.from({ length: 100 }, (_, i) => i / 99), 4)).toHaveLength(4)
})

const runningKernels = (now: number, refs: string[]) => ({
  accounts: { shape: 'accounts-1', value: [{ alias: 'acc2', user: 'u2', tokenPath: '~/.kaggle/t', hasToken: true, isActive: true }] },
  kernels: {
    shape: 'kernels-2',
    value: { acc2: { value: refs.map(ref => ({ ref, title: ref, status: 'RUNNING', lastRunTime: '2026-11-06T11:00:00' })), fetchedAt: now } },
  },
  live: {
    shape: 'live-3',
    value: Object.fromEntries(
      refs.map(ref => [
        ref,
        {
          ref, alias: 'acc2', isFollowing: true, heardAt: now, readAt: now, t: 1800, cpu: 53, cores: 4, ram: [7270, 30720],
          disk: [0, 19968], gpus: [[0, 0, 6758, 15360, 'Tesla T4'], [1, 0, 0, 15360, 'Tesla T4']],
          hist: [{ t: 0, cpu: 40, ram: 5000, gpu: [80, 0], gmem: [9000, 0] }, { t: 1800, cpu: 53, ram: 7270, gpu: [0, 0], gmem: [6758, 0] }],
          stats: { n: 2, cpuAvg: 46.5, ramPeak: 8192, gpuAvg: [40, 0], gmemPeak: [9318, 0] },
          progress: { label: 'step', done: 820, total: 858, epoch: 1.911 },
          tail: ['[train] step 818 loss 0.0861', '[train] step 820 loss 0.0854'],
        },
      ]),
    ),
  },
})

test('a running kernel opens to its history, progress and log, and closes to one line', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = runningKernels(now, ['u2/train-a'])
  // Seeded until the pane writes its own value; what it writes (the cards) is read back from the engine.
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  on('store.set', () => ({ value: undefined }))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  // one running kernel: open
  expect(await ui.find({ type: 'Button', text: /▾ RUNNING u2\/train-a/ })).toBeDefined()
  const border = { borderStyle: 'round', borderColor: '#5fafff' }
  expect((await ui.find({ key: 'live-u2/train-a' }))?.props).toMatchObject(border)
  // the session clock: from Kaggle's lastRunTime (11:00) to now (12:00), and the GPU session's 12 h limit
  for (const text of [/· acc2 · 1h00 ·/, /^limit 12h · 11h00 left$/, /step 820\/858 · epoch 1\.9$/, /53% now · avg 47% · 4 cores/, /7\.1 \/ 30\.0 GB · peak 8\.0/,
    /0% now · avg 40% · 6\.6 \/ 15\.0 GB, peak 9\.1 · T4/, /step 818 loss/]) {
    expect((await ui.find({ type: 'Text', text }))?.text).toMatch(text)
  }
  expect(await ui.find({ type: 'Text', text: /Tmp|scratch/ })).toBeUndefined()
  await ui.press({ key: 'card-u2/train-a' })
  expect((await ui.find({ type: 'Text', text: /· CPU 53% · RAM 7\.1\/30\.0 GB · GPU 0% 0% · step 820\/858/ }))?.text).toBeDefined()
  expect(await ui.find({ type: 'Text', text: /now · avg/ })).toBeUndefined()
  // closed: the newest log line stays, the older ones go
  expect((await ui.find({ type: 'Text', text: /└ \[train\] step 820 loss 0\.0854/ }))?.text).toBeDefined()
  expect(await ui.find({ type: 'Text', text: /step 818 loss/ })).toBeUndefined()
  // closed, the card keeps its border
  expect((await ui.find({ key: 'live-u2/train-a' }))?.props).toMatchObject(border)
  await ui.unmount()
})

// ----------------------------------------------------------------------------- training curves
const kgcurve = (j: Record<string, unknown>) => `[fold] [kgcurve] ${JSON.stringify(j)}`

test('[kgcurve] lines become per-fold curves: evaluations, live loss, a resumed fold, never the tail', () => {
  expect(parseKgcurve('loss 0.3')).toBeUndefined()
  expect(parseKgcurve('[kgcurve] {broken')).toBeUndefined()
  const tr = new LiveTracker()
  for (let e = 1; e <= 6; e++) {
    tr.curve(parseKgcurve(kgcurve({ f: 0, x: e - 0.5, u: 'epoch', of: 12, m: 'auc', hi: 1, live: 1, train: { loss: 0.7 - 0.05 * e } }))!)
    tr.curve(parseKgcurve(kgcurve({ f: 0, x: e, u: 'epoch', of: 12, m: 'auc', hi: 1, val: { auc: 0.8 + 0.01 * e, loss: 0.5 }, ref: 0.81 }))!)
  }
  tr.curve(parseKgcurve(kgcurve({ f: 1, x: 1, u: 'epoch', of: 12, m: 'auc', hi: 1, val: { auc: 0.7 }, health: { nan_steps: 3 } }))!)
  expect(tr.tail).toEqual([])
  const [c0, c1] = tr.curves
  expect(c0!.pts.length).toBe(6)
  expect(c0!.loss.length).toBe(6)
  expect(c0!.ref).toBe(0.81)
  expect(c1!.nanSteps).toBe(3)
  // resumed from epoch 3: the points after it are replaced
  tr.curve(parseKgcurve(kgcurve({ f: 0, x: 3, u: 'epoch', of: 12, m: 'auc', hi: 1, val: { auc: 0.7 } }))!)
  expect(tr.curves[0]!.pts.map(p => p[0])).toEqual([1, 2, 3])
  for (let i = 0; i < 300; i++) tr.curve({ f: 0, x: 3, live: 1, train: { loss: 0.3 } })
  expect(tr.curves[0]!.loss.length).toBeLessThanOrEqual(LOSS_MAX)
})

test('a curve is rising, flat or past its peak beyond its own noise; NaN and divergence are flagged', () => {
  const base = { fold: 0, unit: 'epoch', of: 10, metric: 'auc', hi: true, loss: [0.7, 0.5, 0.4], nanSteps: 0 }
  const at = (vs: number[]) => vs.map((v, i) => [i + 1, v] as [number, number])
  expect(curveState({ ...base, pts: at([0.8, 0.82]) }).shape).toBe('early')
  expect(curveState({ ...base, pts: at([0.8, 0.82, 0.84, 0.86, 0.88]) }).shape).toBe('rising')
  expect(curveState({ ...base, pts: at([0.8, 0.85, 0.8501, 0.8499, 0.85, 0.8502]) }).shape).toBe('flat')
  const peak = curveState({ ...base, pts: at([0.8, 0.86, 0.9, 0.88, 0.85, 0.82]) })
  expect(peak.shape).toBe('past_peak')
  expect(peak.best).toEqual([3, 0.9])
  // lower is better: a falling logloss is rising
  expect(curveState({ ...base, metric: 'logloss', hi: false, pts: at([0.6, 0.55, 0.5, 0.45]) }).shape).toBe('rising')
  expect(curveState({ ...base, pts: at([0.8]), nanSteps: 2 }).health).toEqual(['nan'])
  expect(curveState({ ...base, pts: [], loss: [0.7, 0.3, 0.5, 0.9] }).health).toEqual(['diverged'])
  const notes = curveNotes([{ ...base, pts: at([0.8, 0.86, 0.9, 0.88, 0.85, 0.82]), nanSteps: 4 }])
  expect(notes.map(n => n.tone)).toEqual(['error', 'warning'])
  expect(notes[0]!.text).toMatch(/^NaN loss in 4 training steps \(fold 0\)/)
  expect(notes[1]!.text).toBe('auc is past its peak (fold 0): 0.82 now, 0.9 at epoch 3, beyond its noise.')
})

test('a curve sparkline sits on its schedule: the blank on the right is the schedule left', () => {
  const pts: [number, number][] = [[1, 0.8], [2, 0.85], [3, 0.9]]
  const s = curveSpark(pts, 12, true, 12)
  expect(s).toHaveLength(12)
  expect(s.trimEnd().length).toBe(3)
  expect(s[0]).toBe('▁')
  expect(s[2]).toBe('█')
  // 3 evaluations of 6 over 12 columns: the columns between them are drawn, not left blank
  expect(curveSpark([[1, 0.8], [3, 0.9]], 6, true, 12).trim()).not.toMatch(/ /)
  // lower is better is drawn better-up
  expect(curveSpark([[1, 0.6], [2, 0.4]], undefined, false, 2)).toBe('▁█')
  // noise is not stretched: a tiny range drawn within a wider span stays mid-height
  expect(curveSpark([[1, 0.9], [2, 0.9001]], undefined, true, 2, 0.01)).toMatch(/^[▄▅]{2}$/)
})

test('a running kernel draws its curves open and a short line folded; warnings show folded too', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = runningKernels(now, ['u2/train-a'])
  const live = (seeded.live as { value: Record<string, KernelLive> }).value
  live['u2/train-a']!.curves = [{
    fold: 0, unit: 'epoch', of: 12, metric: 'auc', hi: true, nanSteps: 0, valLoss: 0.4011, ref: 0.8912,
    pts: [[1, 0.871], [2, 0.887], [3, 0.897], [4, 0.9031], [5, 0.8995], [6, 0.89]],
    loss: [0.62, 0.5, 0.41, 0.35, 0.32, 0.31],
  }]
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  on('store.set', () => ({ value: undefined }))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect((await ui.find({ type: 'Text', text: /^AUC$/ }))?.text).toBe('AUC')
  expect((await ui.find({ type: 'Text', text: /0\.89 · best 0\.9031 @ep4 · past its peak · vs baseline -0\.0012$/ }))?.text).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /train 0\.31 · val 0\.4011/ }))?.text).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /auc is past its peak \(fold 0\)/ }))?.text).toBeDefined()
  await ui.press({ key: 'card-u2/train-a' })
  expect((await ui.find({ type: 'Text', text: /step 820\/858 · epoch 1\.9 · AUC 0\.89 ↓/ }))?.text).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /└ auc is past its peak/ }))?.text).toBeDefined()
  await ui.unmount()
})

test('two running kernels start closed; Show all opens every card', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = runningKernels(now, ['u2/train-a', 'u2/train-b'])
  // Seeded until the pane writes its own value; what it writes (the cards) is read back from the engine.
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  on('store.set', () => ({ value: undefined }))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect(await ui.find({ type: 'Text', text: /now · avg/ })).toBeUndefined()
  await ui.press({ key: 'cards-all' })
  expect((await ui.find({ type: 'Text', text: /53% now · avg 47%/ }))?.text).toBeDefined()
  await ui.press({ key: 'cards-all' })
  expect(await ui.find({ type: 'Text', text: /now · avg/ })).toBeUndefined()
  await ui.unmount()
})

for (const source of ['clear', 'resume'] as const) {
  test(`a /${source} brings the pane back: the account, the poll and the command`, async ($, on) => {
    // The host's state, held for one session: emptied when it ends, as a /clear or /resume does.
    const held = new Map<string, unknown>()
    let registered = 0
    let polls = 0
    let ticked = () => {}
    let nextTick = new Promise<void>(resolve => (ticked = resolve))
    on('state.get', (_, e) => ({ value: held.has(e.key) ? { value: held.get(e.key), version: 1 } : { value: undefined, version: 0 } }))
    on('state.set', (_, e) => {
      held.set(e.key, e.value)
      return { value: { isSet: true, version: 1 } }
    })
    on('command.register', (_, e) => {
      registered++
      return { value: { command: e.name } }
    })
    on('session.start', (_, e) => ({ cwd: e.cwd }))
    on('session.end', (_, e) => {
      held.clear()
      return { sessionId: e.sessionId }
    })
    on('classic.SessionStart', () => ({}))
    on('ui.panes', () => {
      ticked()
      return { value: [] }
    })
    on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
    on('env.set', () => ({ value: {} }))
    on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : undefined }))
    on('store.set', () => ({ value: undefined }))
    on('clock.now', () => ({ value: Date.UTC(2026, 10, 9) }))
    on('clock.every', () => {
      polls++
      return new Promise(() => {}) // the polling timer never fires here
    })
    on('process.run', () => {
      throw new Error('no processes in this test')
    })
    on('fs.exists', (_, e) => ({ value: e.path === '/home/u/.kaggle/access_token' }))
    on('fs.read', (_, e) => {
      throw new Error(`ENOENT: ${e.path}`)
    })
    const accountShown = async () => {
      const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
      const found = await ui.find({ type: 'Text', text: /^(main|no Kaggle account)$/ })
      await ui.unmount()
      return found?.text
    }

    await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
    await nextTick
    expect(await accountShown()).toBe('main')

    nextTick = new Promise<void>(resolve => (ticked = resolve))
    await $.session.end({ reason: source, sessionId: 's1', resume: { id: 's1' } })
    expect(await accountShown()).toBe('no Kaggle account') // what the person saw before the fix
    await $.classic.SessionStart({ source, cwd: '/ws' })
    await nextTick
    expect(await accountShown()).toBe('main')
    expect(registered).toBe(4) // /kaggle-monitor and /kg-update, at the start and again after the change
    expect(polls).toBe(2)
  })
}

test('a session change with no SessionStart after it: /kaggle-monitor sets the pane up again', async ($, on) => {
  const held = new Map<string, unknown>()
  let polls = 0
  on('state.get', (_, e) => ({ value: held.has(e.key) ? { value: held.get(e.key), version: 1 } : { value: undefined, version: 0 } }))
  on('state.set', (_, e) => {
    held.set(e.key, e.value)
    return { value: { isSet: true, version: 1 } }
  })
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('session.end', (_, e) => {
    held.clear()
    return { sessionId: e.sessionId }
  })
  on('command.run', () => ({ text: '' }))
  on('ui.open', () => ({ value: { isPlaced: true } }))
  on('ui.panes', () => ({ value: [] }))
  on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('env.set', () => ({ value: {} }))
  on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : undefined }))
  on('store.set', () => ({ value: undefined }))
  on('clock.now', () => ({ value: Date.UTC(2026, 10, 9) }))
  on('clock.every', () => {
    polls++
    return new Promise(() => {})
  })
  on('process.run', () => {
    throw new Error('no processes in this test')
  })
  on('fs.exists', (_, e) => ({ value: e.path === '/home/u/.kaggle/access_token' }))
  on('fs.read', (_, e) => {
    throw new Error(`ENOENT: ${e.path}`)
  })
  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await $.session.end({ reason: 'logout', sessionId: 's1', resume: { id: 's1' } })
  await $.command.run({ command: 'kaggle-monitor', args: '', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect((await ui.find({ type: 'Text', text: /^(main|no Kaggle account)$/ }))?.text).toBe('main')
  await ui.unmount()
  expect(polls).toBe(2)
})

test('a log reader that hears nothing for 15 min is replaced; Refresh replaces every reader', async ($, on) => {
  let now = Date.UTC(2026, 10, 9, 12)
  const held = new Map<string, unknown>()
  // Each `kaggle kernels logs -f`: the server's replay of `log`, then nothing at all, as on a connection that died unheard.
  const readers: { argv: readonly string[]; isRead: boolean; isEnded: boolean }[] = []
  let log = '{"epoch": 0.091, "step": 60, "of": 1314}\n'
  let fire = () => {}
  const until = async (what: string, ok: () => boolean | Promise<boolean>) => {
    for (let i = 0; i < 2000; i++) {
      if (await ok()) return
      await sleep(1)
    }
    throw new Error(`never: ${what}`)
  }
  const tick = async (ms: number) => {
    now += ms
    fire()
  }
  on('state.get', (_, e) => ({ value: held.has(e.key) ? { value: held.get(e.key), version: 1 } : { value: undefined, version: 0 } }))
  on('state.set', (_, e) => {
    held.set(e.key, e.value)
    return { value: { isSet: true, version: 1 } }
  })
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('command.run', () => ({ text: '' }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('session.end', (_, e) => ({ sessionId: e.sessionId }))
  on('ui.panes', () => ({ value: [{ id: 'kaggle-monitor', title: 'Kaggle', isShown: true, isFocused: false, isPlaced: true }] }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('env.set', () => ({ value: {} }))
  on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : e.key === 'cli' ? ['/opt/kaggle'] : undefined }))
  on('store.set', () => ({ value: undefined }))
  on('clock.now', () => ({ value: now }))
  on('clock.after', () => ({ value: undefined }))
  on('clock.every', () => new Promise(resolve => (fire = () => resolve({ value: undefined }))))
  on('fs.exists', (_, e) => ({ value: e.path === '/home/u/.kaggle/access_token' || e.path === '/opt/kaggle' }))
  on('fs.read', (_, e) => {
    throw new Error(`ENOENT: ${e.path}`)
  })
  on('process.run', (_, e) => {
    const cmd = e.argv.join(' ')
    const ran = (stdout: string) => ({ value: { exitCode: 0, stdout, stderr: '', isStdoutTruncated: false, isStderrTruncated: false } })
    if (cmd.startsWith('/opt/kaggle kernels list')) {
      return ran(JSON.stringify([{ ref: 'u/train', title: 'train', lastRunTime: '2026-11-09T11:00:00' }]))
    }
    if (cmd === '/opt/kaggle kernels status u/train') {
      return ran('u/train has status "KernelWorkerStatus.RUNNING"\n')
    }
    throw new Error('no such process in this test')
  })
  on('process.spawn', async function* (_, e, next) {
    const me = { argv: e.argv, isRead: false, isEnded: false }
    readers.push(me)
    try {
      yield { stream: 'stdout' as const, text: log }
      me.isRead = true // the pane asks for more only once it has handled the replay
      await new Promise(resolve => next.signal.addEventListener('abort', () => resolve(undefined), { once: true }))
    } finally {
      me.isEnded = true
    }
    return { value: { code: null, signal: 'SIGTERM' } }
  })
  const live = () => readers.filter(r => !r.isEnded).length
  const card = async (text: RegExp) => {
    const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
    const found = await ui.find({ type: 'Text', text })
    await ui.unmount()
    return found?.text
  }
  const warnings = async () => {
    const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
    const found = await ui.findAll({ type: 'Text' })
    await ui.unmount()
    return found.filter(t => t.props.color === 'warning').map(t => t.text)
  }
  // when the kernel's log last had a new line, as the pane holds it
  const heard = () => (held.get('live') as { value?: Record<string, { heardAt?: number }> } | undefined)?.value?.['u/train']?.heardAt

  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await until('a first reader', () => readers.length === 1)
  expect(readers[0]?.argv.join(' ')).toBe('/opt/kaggle kernels logs -f u/train')
  await until('the first line heard', () => heard() !== undefined)
  const heardFirst = heard()

  // a minute on: quiet for a minute is no reason to reconnect
  await tick(60_000)
  await until('a poll', () => (held.get('kernels') as { value?: { main?: { fetchedAt?: number } } })?.value?.main?.fetchedAt === now)
  expect(readers.length).toBe(1)

  // a quiet log is no warning: a slow step can print nothing for a long time
  now += 2 * 3600_000
  expect(await card(/step 60/)).toBeDefined()
  expect(await warnings()).toEqual([])

  // past 15 min without a byte: the next poll ends the reader and starts another, which replays the log
  await tick(60_000)
  await until('a second reader', () => readers.length === 2)
  await until('the first reader ended', () => readers[0]!.isEnded)
  expect(live()).toBe(1)
  // its replay is the same log: nothing new was heard
  await until('the replay read', () => readers[1]!.isRead)
  expect(heard()).toBe(heardFirst)
  expect(await warnings()).toEqual([])

  // Refresh replaces every reader at once; this one's replay has a line more, heard now
  log += '{"epoch": 0.29, "step": 380, "of": 1314}\n'
  await $.command.run({
    command: 'kaggle-monitor',
    args: 'refresh',
    origin: { kind: 'composer' },
    presentation: { isFullscreen: false, columns: 100 },
  })
  await until('a third reader', () => readers.length === 3)
  await until('the second reader ended', () => readers[1]!.isEnded)
  expect(live()).toBe(1)
  await until('the new line read', () => readers[2]!.isRead)
  expect(await card(/step 380/)).toBeDefined()
  expect(heard()).toBe(now)

  // the session's end ends the last one
  await $.session.end({ reason: 'other', sessionId: 's1', resume: { id: 's1' } })
  await until('every reader ended', () => live() === 0)
})

// ---------------------------------------------------------------- the session's limit and end (#104)

test("a [kgmon] line's t0 is when the kernel's clock started", async () => {
  expect(parseKgmon('[kgmon] {"v":1,"t":5,"t0":1762394400,"cores":4}')?.t0).toBe(1762394400)
  expect(parseKgmon('[kgmon] {"v":1,"t":5,"cores":4}')?.t0).toBeUndefined() // a line from before t0
})

test('the run log says which push started the run Kaggle reports, and its -t cap', async () => {
  const log =
    [
      { kernel: 'u/a', version: 3, hours: 6, resource: 'GPU', pushed_at: '2026-11-06T01:00:00Z', status: 'superseded' },
      { kernel: 'u/a', version: 4, hours: 4, resource: 'GPU', pushed_at: '2026-11-06T02:00:40Z', status: 'pushed' },
      // pushed after the run Kaggle reports (a background push still pending): not this run's
      { kernel: 'u/a', hours: 2, resource: 'GPU', pushed_at: '2026-11-06T09:00:00Z', status: 'pending' },
      { kernel: 'u/tpu', hours: 9, accelerator: 'TpuV5E8', pushed_at: '2026-11-05T20:00:00Z', started_at: '2026-11-06T05:00:00Z' },
    ]
      .map(r => JSON.stringify(r))
      .join('\n') + '\nnot json\n'
  expect(runOf(log, 'U/A', '2026-11-06T02:00:05')).toEqual({ capH: 4, resource: 'GPU' })
  expect(runOf(log, 'u/tpu', '2026-11-05T20:00:30')).toEqual({ capH: 9, resource: 'TPU', startedAt: '2026-11-06T05:00:00Z' })
  expect(runOf(log, 'u/other', '2026-11-06T02:00:05')).toBeUndefined()
  expect(runOf('', 'u/a')).toBeUndefined()
})

test('the session clock: the limit, the time left, past it, and a TPU counted from when it was seen running', async () => {
  const k = (over: Partial<Kernel>): Kernel => ({ ref: 'u/a', title: 'a', status: 'RUNNING', lastRunTime: '2026-11-06T02:00:00', ...over })
  const live = (over: Partial<KernelLive>): KernelLive => ({ ref: 'u/a', alias: 'x', isFollowing: true, ...over })
  const at = (h: number, m = 0) => Date.UTC(2026, 10, 6, h, m)
  // a push capped at 4 h (the run log): 28 min left at 05:32, the last half hour
  let c = clockOf(k({ run: { capH: 4, resource: 'GPU' } }), undefined, at(5, 32))
  expect([c.limitH, c.limitFrom, c.phase, limitText(c)]).toEqual([4, 'cap', 'near', 'limit 4h · 28m left'])
  // nothing logged: Kaggle's 12 h maximum; past it at 14:04, the run time stops at the limit
  c = clockOf(k({}), undefined, at(14, 4))
  expect([c.limitFrom, c.phase, age(c.ranMs! / 1000), limitText(c)]).toEqual(['max', 'over', '12h00', 'past the 12h limit'])
  expect(endNotes(c, undefined, 'u/a', at(14, 4))[0]?.text).toBe(
    "Past its 12h limit by 4m: Kaggle has probably cancelled it, though its status still says RUNNING: Kaggle's status lags.",
  )
  // the kernel's own clock: it waited 40 min in the queue, so 36 min are left
  c = clockOf(k({}), live({ t0: at(2, 40) / 1000 }), at(14, 4))
  expect([c.phase, age(c.leftMs! / 1000)]).toEqual(['running', '36m'])
  // the pane saw it queue for an hour: counted from then
  c = clockOf(k({ seenRunningAt: at(3) }), undefined, at(14, 4))
  expect(limitText(c)).toBe('limit 12h · 56m left')
  // a TPU session counts from when it was seen running, not from its push 9 h before; never seen running: no clock
  const tpu = k({ ref: 'u/tpu', lastRunTime: '2026-11-05T20:00:00', run: { capH: 9, resource: 'TPU', startedAt: '2026-11-06T05:00:00Z' } })
  c = clockOf(tpu, undefined, at(6))
  expect([c.limitH, c.phase, limitText(c)]).toEqual([9, 'running', 'limit 9h · 8h00 left'])
  c = clockOf({ ...tpu, run: { resource: 'TPU' } }, undefined, at(6))
  expect([c.startAt, c.phase, limitText(c)]).toEqual([undefined, 'running', 'limit 9h'])
  // the script has ended: saving, its outputs listed; Kaggle closed the log: over, the run time stops there
  const L = live({ scriptEnd: { at: at(13), isError: false }, outputs: { checkedAt: at(13, 9), files: ['submission.csv', 'model.pt'] } })
  c = clockOf(k({}), L, at(13, 10))
  expect(c.phase).toBe('saving')
  expect(endNotes(c, L, 'u/a', at(13, 10))).toEqual([
    { text: 'The script finished 10m ago: Kaggle is saving the outputs.', tone: 'success' },
    { text: 'Outputs: 2 files readable now (submission.csv, model.pt): kaggle kernels output u/a -p <dir>.', tone: 'success' },
  ])
  c = clockOf(k({}), { ...L, logClosedAt: at(13, 20) }, at(13, 40))
  expect([c.phase, age(c.ranMs! / 1000), limitText(c)]).toEqual(['closed', '11h20', 'limit 12h'])
  // closed before the limit, it ended by itself: not cancelled by the limit once the clock passes it
  c = clockOf(k({}), { ...L, logClosedAt: at(13, 20) }, at(14, 5))
  expect([c.phase, c.isOver, limitText(c)]).toEqual(['closed', false, 'limit 12h'])
  expect(endNotes(c, { ...L, outputs: undefined }, 'u/a', at(14, 5))).toEqual([
    { text: "Kaggle has closed its log: the session is over (the script finished 1h05 ago), though its status still says RUNNING: Kaggle's status lags." },
  ])
  // still saving at 13:45: 15 min to the limit, a warning
  c = clockOf(k({}), L, at(13, 45))
  expect(endNotes(c, L, 'u/a', at(13, 45))[1]).toEqual({ text: '15m to the 12h limit: a save the limit cuts off can lose the outputs.', tone: 'warning' })
})

test("a log's end: the notebook converted to HTML, or nbconvert's error; a reading after it means it ran on", async () => {
  const tr = new LiveTracker()
  tr.line('[NbConvertApp] Converting notebook __notebook__.ipynb to notebook') // how a run starts
  expect(tr.scriptEnd).toBeUndefined()
  tr.reading({ t: 600, t0: 1762394400 })
  tr.reading({ t: 630, t0: 1762394500 }) // a later t0 (a second monitor) does not move the start
  expect(tr.t0).toBe(1762394400)
  tr.line('[NbConvertApp] Converting notebook __script__.ipynb to html')
  tr.line('[NbConvertApp] Writing 412093 bytes to __results__.html')
  expect(tr.scriptEnd).toEqual({ t: 630, isError: false })
  tr.reading({ t: 660 }) // the script had converted a notebook of its own: it still runs
  expect([tr.scriptEnd, tr.isResumed]).toEqual([undefined, true])
  tr.line('nbclient.exceptions.CellExecutionError: An error occurred while executing the following cell:')
  expect(tr.scriptEnd).toEqual({ t: 660, isError: true })
})

test('a card in its last half hour warns; past its limit it says Kaggle has probably cancelled it', async ($, on) => {
  // the helper's kernel last ran at 11:00 (UTC) with GPUs: a 12 h session
  let now = Date.UTC(2026, 10, 6, 22, 32)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = runningKernels(now, ['u2/train-a'])
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  on('store.set', () => ({ value: undefined }))
  let ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect(await ui.find({ type: 'Button', text: /▾ RUNNING u2\/train-a/ })).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /^limit 12h · 28m left$/ }))?.props.color).toBe('warning')
  const near = await ui.find({ type: 'Text', text: /28m to its 12h limit and the script has not finished/ })
  expect(near?.props.color).toBe('warning')
  expect((await ui.find({ key: 'live-u2/train-a' }))?.props).toMatchObject({ borderColor: 'warning' })
  await ui.unmount()

  now = Date.UTC(2026, 10, 6, 23, 4)
  ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect(await ui.find({ type: 'Button', text: /▾ PAST LIMIT u2\/train-a/ })).toBeDefined()
  expect(await ui.find({ type: 'Text', text: /· acc2 · 12h00 ·/ })).toBeDefined() // the run time stopped at the limit
  expect(await ui.find({ type: 'Text', text: /^past the 12h limit$/ })).toBeDefined()
  expect(await ui.find({ type: 'Text', text: /Past its 12h limit by 4m: Kaggle has probably cancelled it/ })).toBeDefined()
  expect(await ui.find({ type: 'Text', text: /upload them as a dataset/ })).toBeDefined()
  // its readings stopped half an hour ago: no "last reading" warning on a session that is over
  expect(await ui.find({ type: 'Text', text: /Last reading/ })).toBeUndefined()
  await ui.unmount()
})

test('a closed card whose script has ended shows that and its outputs, not its last log line', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 14)
  on('clock.now', () => ({ value: now }))
  const kernels = runningKernels(now, ['u2/train-a', 'u2/train-b'])
  const live = kernels.live.value as unknown as Record<string, KernelLive>
  live['u2/train-a'] = { ...live['u2/train-a']!, scriptEnd: { at: now - 12 * 60_000, isError: false }, outputs: { checkedAt: now, files: ['sub.csv'] } }
  const seeded: Record<string, unknown> = kernels
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect(await ui.find({ type: 'Button', text: /▸ SAVING u2\/train-a/ })).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /└ The script finished 12m ago: Kaggle is saving the outputs\./ }))?.props.color).toBe('success')
  expect(await ui.find({ type: 'Text', text: /└ Outputs: 1 file readable now \(sub\.csv\)/ })).toBeDefined()
  expect((await ui.find({ key: 'live-u2/train-a' }))?.props).toMatchObject({ borderColor: 'success' })
  expect(await ui.find({ type: 'Button', text: /▸ RUNNING u2\/train-b/ })).toBeDefined()
  expect((await ui.findAll({ type: 'Text', text: /└ \[train\] step 820 loss/ })).length).toBe(1) // train-b's alone
  await ui.unmount()
})

test("a run's cap from the run log: toasts as it nears and passes it, its script's end, its outputs, its closed log", async ($, on) => {
  let now = Date.UTC(2026, 10, 9, 11, 20)
  const held = new Map<string, unknown>()
  const toasts: string[] = []
  const placed: { place?: string; key?: string }[] = []
  const t0 = Date.UTC(2026, 10, 9, 11, 0) / 1000 // the kernel's clock started at its push
  let log = `[kgmon] {"v":1,"t":1200,"t0":${t0},"cores":4,"gpus":[[0,90,9000,15360,"Tesla T4"]]}\n{"step": 60, "of": 1314}\n`
  let status = 'RUNNING'
  let isLogClosed = false // Kaggle closed it: a reader gets the log, then the stream ends
  const readers: { isRead: boolean; isEnded: boolean }[] = []
  const asked: { cwd?: string; stdin?: string; token?: string }[] = []
  let fire = () => {}
  const until = async (what: string, ok: () => boolean | Promise<boolean>) => {
    for (let i = 0; i < 2000; i++) {
      if (await ok()) return
      await sleep(1)
    }
    throw new Error(`never: ${what}`)
  }
  const polled = () => (held.get('kernels') as { value?: { main?: { fetchedAt?: number } } })?.value?.main?.fetchedAt === now
  // The clock moves on and the poll timer fires, again while an earlier poll (Refresh's) still runs and this one is skipped.
  const tick = async (ms: number) => {
    now += ms
    await until(`a poll at +${ms / 60_000} min`, () => {
      if (polled()) return true
      fire()
      return false
    })
  }
  // Refresh: every reader replaced by one that replays the log
  const refresh = async () => {
    const n = readers.length
    await $.command.run({ command: 'kaggle-monitor', args: 'refresh', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
    await until('a new reader', () => readers.length > n && readers[readers.length - 1]!.isRead)
  }
  const card = async () => {
    const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
    const texts = (await ui.findAll({ type: 'Text' })).map(t => t.text)
    const title = (await ui.find({ type: 'Button', text: /u\/train/ }))?.text
    await ui.unmount()
    return { title, texts }
  }
  on('state.get', (_, e) => ({ value: held.has(e.key) ? { value: held.get(e.key), version: 1 } : { value: undefined, version: 0 } }))
  on('state.set', (_, e) => {
    held.set(e.key, e.value)
    return { value: { isSet: true, version: 1 } }
  })
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('command.run', () => ({ text: '' }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('session.end', (_, e) => ({ sessionId: e.sessionId }))
  on('ui.panes', () => ({ value: [{ id: 'kaggle-monitor', title: 'Kaggle', isShown: true, isFocused: false, isPlaced: true }] }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', (_, e) => {
    toasts.push(e.text ?? '')
    placed.push({ place: e.place, key: e.key })
    return { value: undefined }
  })
  on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('env.set', () => ({ value: {} }))
  on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : e.key === 'cli' ? ['/opt/kaggle'] : undefined }))
  on('store.set', () => ({ value: undefined }))
  on('clock.now', () => ({ value: now }))
  on('clock.after', () => ({ value: undefined }))
  on('clock.every', () => new Promise(resolve => (fire = () => resolve({ value: undefined }))))
  on('fs.exists', (_, e) => ({
    value: e.path === '/home/u/.kaggle/access_token' || e.path === '/opt/kaggle' || e.path.endsWith('/kgkit/kaggle_outputs.py'),
  }))
  on('fs.read', (_, e) => {
    // pushed with -t 3600 (`kgkit gpu push --hours 1`)
    const run = { kernel: 'u/train', version: 2, hours: 1, resource: 'GPU', pushed_at: '2026-11-09T11:00:20Z', status: 'running' }
    if (e.path === '/ws/.kaggle-gm/gpu_runs.jsonl') return { value: `${JSON.stringify(run)}\n` }
    if (e.path === '/opt/kaggle') return { value: '#!/opt/env/bin/python3.12\n# -*- coding: utf-8 -*-\nfrom kaggle.cli import main\n' }
    throw new Error(`ENOENT: ${e.path}`)
  })
  on('process.run', (_, e) => {
    const cmd = e.argv.join(' ')
    const ran = (stdout: string) => ({ value: { exitCode: 0, stdout, stderr: '', isStdoutTruncated: false, isStderrTruncated: false } })
    if (cmd.startsWith('/opt/kaggle kernels list')) {
      return ran(JSON.stringify([{ ref: 'u/train', title: 'train', lastRunTime: '2026-11-09T11:00:00' }]))
    }
    if (cmd === '/opt/kaggle kernels status u/train') return ran(`u/train has status "KernelWorkerStatus.${status}"\n`)
    if (cmd === '/opt/env/bin/python3.12 -m kgkit.kaggle_outputs') {
      asked.push({ cwd: e.init?.cwd, stdin: e.init?.stdin, token: e.init?.env?.KAGGLE_API_TOKEN })
      return ran('{"files": ["submission.csv", "oof.npy"], "more": false, "log": "", "error": null}\n')
    }
    throw new Error('no such process in this test')
  })
  on('process.spawn', async function* (_, e, next) {
    const me = { isRead: false, isEnded: false }
    readers.push(me)
    try {
      yield { stream: 'stdout' as const, text: log }
      me.isRead = true
      if (isLogClosed) return { value: { code: 0, signal: null } }
      await new Promise(resolve => next.signal.addEventListener('abort', () => resolve(undefined), { once: true }))
    } finally {
      me.isEnded = true
    }
    return { value: { code: null, signal: 'SIGTERM' } }
  })

  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await until('a first reader', () => readers[0]?.isRead === true)
  await until('the reading', async () => (await card()).texts.some(t => t === 'limit 1h · 40m left'))
  expect((await card()).title).toMatch(/^▾ RUNNING u\/train · main · 20m · limit 1h · 40m left$/)

  // 11:40, 20 min left: not yet the last quarter of a 1 h cap
  await tick(20 * 60_000)
  expect(toasts).toEqual([])
  // 11:47, 13 min left, the script still running: a warning on the card, and a toast
  await tick(7 * 60_000)
  expect(toasts).toEqual(['Kaggle kernel u/train (main): 13m to its 1h limit, and the script has not finished'])
  expect((await card()).texts).toContain(
    '13m to its 1h limit and the script has not finished: Kaggle cancels it at the limit and keeps only what is already in /kaggle/working.',
  )

  // the script ends at 2800 s on the kernel's clock (11:46:40): a new reader replays it, ending in the notebook's
  // conversion to HTML
  log +=
    `[kgmon] {"v":1,"t":2800,"t0":${t0},"cores":4,"gpus":[[0,5,9000,15360,"Tesla T4"]]}\n` +
    '[NbConvertApp] Converting notebook __script__.ipynb to html\n[NbConvertApp] Writing 412093 bytes to __results__.html\n'
  await refresh()
  await tick(6 * 60_000) // 11:53: the poll sees it saving, and looks its outputs up
  await until('the outputs looked up', () => toasts.length === 3)
  expect(toasts.slice(1)).toEqual([
    'Kaggle kernel u/train (main): the script finished; Kaggle is saving its outputs',
    'Kaggle kernel u/train (main): 2 output files readable (kaggle kernels output)',
  ])
  expect(asked[0]?.cwd).toBeDefined()
  expect(JSON.parse(asked[0]!.stdin!)).toEqual({ kernel: 'u/train', max_pages: 1, log: false })
  expect(asked[0]?.token).toBe('/home/u/.kaggle/access_token')
  let seen = await card()
  expect(seen.title).toMatch(/^▾ SAVING u\/train · main · 53m · limit 1h · 7m left$/)
  expect(seen.texts).toContain('The script finished 6m ago: Kaggle is saving the outputs.')
  expect(seen.texts).toContain('7m to the 1h limit: a save the limit cuts off can lose the outputs.')
  expect(seen.texts).toContain('Outputs: 2 files readable now (submission.csv, oof.npy): kaggle kernels output u/train -p <dir>.')

  // 12:01: past the cap, Kaggle still says RUNNING
  await tick(8 * 60_000)
  expect(toasts[3]).toBe("Kaggle kernel u/train (main): past its 1h limit, probably cancelled (Kaggle's status lags)")
  seen = await card()
  expect(seen.title).toMatch(/^▾ PAST LIMIT u\/train · main · 1h00 · past the 1h limit$/)

  // Kaggle closes the log: the next reader gets the replay, then the stream ends; one end, one toast
  isLogClosed = true
  await refresh()
  await until('the closed log read', () => readers[readers.length - 1]?.isEnded === true)
  await until('the card ended', async () => /^▾ ENDED u\/train/.test((await card()).title ?? ''))
  expect((await card()).texts).toContain(
    "Kaggle has closed its log, past its 1h limit: the limit has probably cancelled the session, though its status still says RUNNING: Kaggle's status lags.",
  )
  await tick(60_000)
  expect(toasts.length).toBe(4)

  // the status catches up
  status = 'CANCELLED'
  await tick(60_000)
  expect(toasts[4]).toBe('Kaggle kernel u/train (main): CANCELLED; 2 output files were readable')
  // a run's news is one line on the bar, each replacing the last; its end stands out as a toast of its own
  expect(placed.slice(0, 4)).toEqual(Array(4).fill({ place: 'bar', key: toastKey('u/train') }))
  expect(placed[4]).toEqual({ place: undefined, key: undefined })
  await $.session.end({ reason: 'other', sessionId: 's1', resume: { id: 's1' } })
})

test('a submission Kaggle calls COMPLETE but gives an error for reads ERROR; one whose score is hidden does not', async () => {
  const row = (ref: number, state: string, publicScore: string) => ({
    ref,
    fileName: 'submission.parquet',
    date: '2026-12-24T10:07:12',
    description: '',
    status: `SubmissionStatus.${state}`,
    publicScore,
  })
  const rows = [row(4, 'PENDING', ''), row(3, 'COMPLETE', ''), row(2, 'COMPLETE', ''), row(1, 'COMPLETE', '0.726')]
  let answer = 'Traceback: no such module'
  const asked: unknown[] = []
  const $ = {
    fs: { read: async () => '#!/opt/env/bin/python3.12\n', exists: async () => true },
    process: {
      run: async (argv: string[], init: { cwd?: string; stdin?: string; env?: Record<string, string> }) => {
        const ran = (stdout: string) => ({ exitCode: 0, stdout, stderr: '' })
        if (argv[0] === '/opt/kaggle') return ran(`Warning: outdated\n${JSON.stringify(rows)}`)
        asked.push([argv.join(' '), init.cwd, JSON.parse(init.stdin!), init.env?.KAGGLE_API_TOKEN])
        return ran(answer)
      },
    },
  } as unknown as EngineInterface
  const failed = new Set<string>()
  const poll = async () => {
    const r = await submissions($, { argv: ['/opt/kaggle'], version: '2.2.5' }, { alias: 'main', tokenPath: '/t' }, 'demo', 'linux', '/plugin', failed)
    return typeof r === 'string' ? r : r.items.map(s => s.status)
  }
  // the error cannot be read: Kaggle's word stands, and the next poll asks again
  expect(await poll()).toEqual(['PENDING', 'COMPLETE', 'COMPLETE', 'COMPLETE'])
  answer = '{"selected": [], "scored": [], "error": null, "errors": {"3": "exceeded the allowed runtime"}}\n'
  expect(await poll()).toEqual(['PENDING', 'ERROR', 'COMPLETE', 'COMPLETE'])
  expect(asked[1]).toEqual(['/opt/env/bin/python3.12 -m kgkit.kaggle_submissions', '/plugin', { competition: 'demo', errors: true }, '/t'])
  // a failure is final: with every unscored row known, nothing more is asked
  rows.splice(2, 1)
  expect(await poll()).toEqual(['PENDING', 'ERROR', 'COMPLETE'])
  expect(asked.length).toBe(2)
})

test('the accounts line names every account, its hours, the reading and the reset; never a token', async () => {
  const quotas = {
    main: { value: [{ resource: 'GPU', usedH: 20.8, remainingH: 9.2, totalH: 30, refreshAt: '2026-11-14T00:00:00' }], fetchedAt: Date.UTC(2026, 10, 10, 16, 2) },
    acc6: {
      value: [
        { resource: 'GPU', usedH: 0, remainingH: 30, totalH: 30, refreshAt: '2026-11-14T00:00:00' },
        { resource: 'TPU', usedH: 0, remainingH: 20, totalH: 20 },
      ],
      fetchedAt: Date.UTC(2026, 10, 10, 16, 9),
    },
    acc7: { error: '401 Unauthorized' },
  }
  const list = [{ alias: 'main', user: 'me' }, { alias: 'acc6', user: 'u6' }, { alias: 'acc7' }]
  const b = accountsBrief(list, 'main', quotas)!
  expect(b.text).toContain('(read 2026-11-10 16:02 UTC; next weekly reset 2026-11-14 00:00 UTC)')
  expect(b.text).toContain('main (active) 9.2h · acc6 30.0h (TPU 20.0h) · acc7 not read yet (401 Unauthorized); 39.2h in total')
  expect(b.text).not.toContain('token_file')
  // a few minutes of quota spent is no news; a whole hour, an account or a switch is
  const spent = { ...quotas, main: { ...quotas.main, value: [{ ...quotas.main.value[0]!, remainingH: 9.0 }] } }
  expect(accountsBrief(list, 'main', spent)!.key).toBe(b.key)
  const hour = { ...quotas, main: { ...quotas.main, value: [{ ...quotas.main.value[0]!, remainingH: 8.1 }] } }
  expect(accountsBrief(list, 'main', hour)!.key).not.toBe(b.key)
  expect(accountsBrief(list, 'acc6', quotas)!.key).not.toBe(b.key)
  expect(accountsBrief(list.slice(0, 1), 'main', quotas)).toBeUndefined() // one account: the session section says it
})

test('with the pane hidden every account is read and the model told once, then again on a change', async ($, on) => {
  let now = Date.UTC(2026, 10, 10, 16)
  const held = new Map<string, unknown>()
  let fire = () => {}
  const left: Record<string, number> = { me: 9.2, u6: 30 }
  const reads: string[] = []
  const until = async (what: string, ok: () => boolean | Promise<boolean>) => {
    for (let i = 0; i < 2000; i++) {
      if (await ok()) return
      await sleep(1)
    }
    throw new Error(`never: ${what}`)
  }
  on('state.get', (_, e) => ({ value: held.has(e.key) ? { value: held.get(e.key), version: 1 } : { value: undefined, version: 0 } }))
  on('state.set', (_, e) => {
    held.set(e.key, e.value)
    return { value: { isSet: true, version: 1 } }
  })
  on('command.register', (_, e) => ({ value: { command: e.name } }))
  on('session.start', (_, e) => ({ cwd: e.cwd }))
  on('session.end', (_, e) => ({ sessionId: e.sessionId }))
  on('classic.UserPromptSubmit', () => ({}))
  on('ui.panes', () => ({ value: [] })) // the pane is closed
  on('ui.open', () => ({ value: { isPlaced: true } }))
  on('command.run', () => ({ text: '' }))
  on('ui.log', () => ({ value: undefined }))
  on('ui.toast', () => ({ value: undefined }))
  on('env.get', (_, e) => ({ value: e.name === 'HOME' ? '/home/u' : undefined }))
  on('env.set', () => ({ value: {} }))
  on('store.get', (_, e) => ({ value: e.key === 'active' ? 'main' : e.key === 'cli' ? ['/opt/kaggle'] : undefined }))
  on('store.set', () => ({ value: undefined }))
  on('clock.now', () => ({ value: now }))
  on('clock.after', () => ({ value: undefined }))
  on('clock.every', () => new Promise(resolve => (fire = () => resolve({ value: undefined }))))
  const registry = registryFile(JSON.stringify({ main: { user: 'me' }, acc6: { user: 'u6', token_file: '~/.kaggle/access_token_acc6' } }))
  const files = ['/home/u/.kaggle/access_token', '/home/u/.kaggle/access_token_acc6', '/home/u/.kaggle/access_token_acc7', '/opt/kaggle']
  on('fs.exists', (_, e) => ({ value: files.includes(e.path) }))
  on('fs.stat', (_, e) => {
    if (e.path === HOME_PATHS.registry) return registry.stat()
    throw new Error(`stat ${e.path} failed: ENOENT`)
  })
  on('fs.read', (_, e) => {
    if (e.path === HOME_PATHS.registry) return registry.read()
    throw new Error(`ENOENT: ${e.path}`)
  })
  on('fs.write', (_, e) => {
    if (e.path === HOME_PATHS.registry) return registry.write(e)
    return { value: undefined }
  })
  on('process.run', (_, e) => {
    const cmd = e.argv.join(' ')
    const ran = (stdout: string) => ({ value: { exitCode: 0, stdout, stderr: '', isStdoutTruncated: false, isStderrTruncated: false } })
    if (cmd === '/opt/kaggle quota --format json') {
      const user = String(e.init?.env?.KAGGLE_USERNAME)
      reads.push(user)
      const h = left[user] ?? 0
      return ran(JSON.stringify([{ resource: 'GPU', used: `${30 - h}h`, remaining: `${h}h`, total: '30h', refreshAt: '2026-11-14T00:00:00' }]))
    }
    if (cmd.startsWith('/opt/kaggle kernels list')) return ran('[]')
    if (cmd === '/opt/kaggle config view' && e.init?.env?.KAGGLE_API_TOKEN === '/home/u/.kaggle/access_token_acc7') {
      return ran('- username: u7\n')
    }
    throw new Error('no such process in this test')
  })
  const told = async () => (await $.classic.UserPromptSubmit({ prompt: 'plan the next runs' })).additionalContext ?? []

  await $.session.start({ cwd: '/ws', surface: 'terminal', isInteractive: true })
  await until('both accounts read', () => reads.includes('me') && reads.includes('u6'))
  await until('both readings held', () => Object.keys((held.get('quotas') as { value?: object } | undefined)?.value ?? {}).length === 2 &&
    Object.values((held.get('quotas') as { value: Record<string, { value?: unknown }> }).value).every(q => q.value))
  const first = await told()
  expect(first.length).toBe(1)
  expect(first[0]).toContain('main (active) 9.2h · acc6 30.0h; 39.2h in total')
  expect(first[0]).not.toContain('access_token')
  expect(await told()).toEqual([]) // unchanged: not repeated

  // hidden, the quotas are read again every 30 min, not every 10
  const n = reads.length
  now += 11 * 60_000
  fire()
  await sleep(20)
  expect(reads.length).toBe(n)
  left.u6 = 18.5 // a run on acc6
  now += 20 * 60_000
  fire()
  await until('a second reading', () => reads.length >= n + 2)
  await until('the new value held', () => (held.get('quotas') as { value: Record<string, { value?: { remainingH: number }[] }> }).value.acc6?.value?.[0]?.remainingH === 18.5)
  const again = await told()
  expect(again[0]).toContain('acc6 18.5h')

  // an account added in the pane: the next prompt says so, once, and its quota is read right away.
  // Meanwhile another session's pane registered acc8: its write lands first, and is kept.
  left.u7 = 30
  registry.f.others.push(JSON.stringify({ ...JSON.parse(registry.f.text!), acc8: { user: 'u8', token_file: '~/.kaggle/access_token_acc8' } }))
  await $.command.run({ command: 'kaggle-monitor', args: 'accounts', origin: { kind: 'composer' }, presentation: { isFullscreen: false, columns: 100 } })
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  await ui.input({ key: 'alias-0', text: 'acc7' })
  await ui.input({ key: 'token-0', text: '~/.kaggle/access_token_acc7' })
  await ui.unmount()
  await until('the registry saved', () => !!registry.f.text?.includes('acc7'))
  expect(Object.keys(JSON.parse(registry.f.text!))).toEqual(['main', 'acc6', 'acc8', 'acc7'])
  fire()
  await until('acc7 read', () => reads.includes('u7'))
  await until('acc7 held', () => !!(held.get('quotas') as { value: Record<string, { value?: unknown }> }).value.acc7?.value)
  const added = await told()
  expect(added[0]).toContain('Kaggle account "acc7" (u7) was added in the Kaggle pane at 16:31 UTC')
  expect(added[0]).toContain('acc7 30.0h')
  expect(await told()).toEqual([])
  await $.session.end({ reason: 'other', sessionId: 's1', resume: { id: 's1' } })
})

test('a bad machine: fewer GPUs than the shape promises, a KG_BAD_MACHINE line, or no CUDA GPU (#113)', async () => {
  expect(parseKgmon('[kgmon] {"v":1,"t":5,"cores":4,"gpus":[[0,0,300,15360,"Tesla T4"]],"want":2}')?.want).toBe(2)
  const t4 = (i: number): [number, number, number, number, string] => [i, 0, 300, 15360, 'Tesla T4']
  const tr = new LiveTracker()
  tr.reading({ t: 5, gpus: [t4(0), t4(1)], want: 2 })
  expect(tr.machine).toBeUndefined()
  tr.reading({ t: 35, gpus: [t4(0)], want: 2 })
  expect(tr.machine).toBe('the session got 1 GPU where its shape promises 2')
  const b = new LiveTracker()
  b.line('[kg    0.1m] KG_BAD_MACHINE: NvidiaTeslaT4 promises 2 GPUs, nvidia-smi lists 0. Kaggle sometimes starts')
  expect(b.machine).toBe('the session got 0 GPUs where NvidiaTeslaT4 promises 2')
  const c = new LiveTracker()
  c.line('[gpu1] RuntimeError: No CUDA GPUs are available')
  expect(c.machine).toBe('a process of the kernel found no GPU (No CUDA GPUs are available)')
  // the first diagnosis stands; a reading without `want` (a CPU kernel, an older cell) says nothing
  c.reading({ t: 40, gpus: [t4(0)], want: 1 })
  expect(c.machine).toMatch(/found no GPU/)
  const d = new LiveTracker()
  d.reading({ t: 5, gpus: [] })
  expect(d.machine).toBeUndefined()
})

test('a card on a bad machine says so, open or closed, and how to get a healthy one', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded = runningKernels(now, ['u2/train-a']) as unknown as Record<string, { value: Record<string, KernelLive> }>
  seeded.live!.value['u2/train-a']!.machine = 'the session got 1 GPU where its shape promises 2'
  on('state.get', ($, e, next) => (e.key in seeded ? { value: { value: seeded[e.key], version: 1 } } : next(e)))
  on('store.set', () => ({ value: undefined }))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  expect((await ui.find({ type: 'Text', text: /Bad machine: the session got 1 GPU where its shape promises 2/ }))?.text).toBeDefined()
  expect((await ui.find({ type: 'Text', text: /gpu repush u2\/train-a --yes/ }))?.text).toBeDefined()
  await ui.press({ key: 'card-u2/train-a' })
  expect((await ui.find({ type: 'Text', text: /Bad machine/ }))?.text).toBeDefined()
  await ui.unmount()
})

test('a log without readings points at the monitor cell in kgkit', async ($, on) => {
  const now = Date.UTC(2026, 10, 6, 12)
  on('clock.now', () => ({ value: now }))
  const seeded: Record<string, unknown> = {
    accounts: { shape: 'accounts-1', value: [{ alias: 'acc2', user: 'u2', tokenPath: '~/.kaggle/t', hasToken: true, isActive: true }] },
    kernels: {
      shape: 'kernels-2',
      value: { acc2: { value: [{ ref: 'u2/hand', title: 'hand', status: 'RUNNING', lastRunTime: '2026-11-06T11:00:00' }], fetchedAt: now } },
    },
    live: { shape: 'live-3', value: { 'u2/hand': { ref: 'u2/hand', alias: 'acc2', isFollowing: true, heardAt: now, lastLine: 'epoch 1' } } },
  }
  on('state.get', (_, e) => ({ value: e.key in seeded ? { value: seeded[e.key], version: 1 } : { value: undefined, version: 0 } }))
  const ui = await $.ui.mount({ ...PANE, surface: 'terminal' })
  const text = (await ui.find({ type: 'Text', text: /no resource readings/ }))?.text ?? ''
  expect(text).toMatch(/gpu build/)
  expect(text).toMatch(/kgkit\/kaggle_monitor_cell\.py/)
  expect(text).not.toMatch(/templates\//)
  await ui.unmount()
})
