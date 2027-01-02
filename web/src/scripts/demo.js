import { collectTimings, WINDOW_LIMIT } from './demo-windows.js';
const byId = (id) => document.getElementById(`demo-${id}`);
const page = document.querySelector('.demo-page');
const ja = page.dataset.locale === 'ja';
const text = (en, jp) => (ja ? jp : en);
const assets = page.dataset.assets;
const state = byId('state');
const pieceButtons = [...document.querySelectorAll('button.piece[data-piece]')];
let selected = document.querySelector('.piece-score[data-piece]').dataset.piece;
let gui, player, busy = false, displayLost = false, epoch = 0, queue = Promise.resolve();
const labels = {
  idle: text('Ready. Mind your volume.', '準備完了。音量にご注意ください。'),
  initializing: text('Preparing…', '準備中…'),
  playing: text('Playing', '演奏中'),
  interrupted: text('Interrupted. Press Start to continue.', '中断しています。「開始」を押すと続きから演奏します。'),
  ended: text('Ended. Start again for a new performance.', '演奏終了。もう一度「開始」すると新しい演奏が始まります。'),
  stopped: text('Ready. Mind your volume.', '準備完了。音量にご注意ください。'),
};
// Matches the engine's live amplitude ramp; long enough to stop without a click.
const STOP_FADE_SEC = 0.08;

// ---- Performance counters (explicit allowlist; never sound or sound-derived values) ----
const METRICS_URL = '/demo/metrics';
const STORE = 'conchordal-demo-metrics';
// Keeps the message and its first stack frames; the Worker applies the same limit.
const ERROR_CHARS = 1000;
const IPAD = /Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1;
let stored = null;
try {
  stored = localStorage.getItem(STORE);
  if (stored === 'on') localStorage.removeItem(STORE);
} catch {}
byId('send').checked = stored !== 'off' && !navigator.globalPrivacyControl;
byId('send').onchange = () => {
  try {
    if (byId('send').checked) localStorage.removeItem(STORE);
    else localStorage.setItem(STORE, 'off');
  } catch {}
};
const WINDOW_SEC = 5;
let run = null, pending = null, lastShown = 0;
const round = (value, digits = 2) => value === null || value === undefined || !Number.isFinite(value) ? null : Number(value.toFixed(digits));
function summary(d) {
  return d ? { meanMs: round(d.meanMs), p99Ms: round(d.p99Ms), maxMs: round(d.maxMs) } : null;
}
function distribution(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const q = (p) => { const i = (sorted.length - 1) * p; return sorted[Math.floor(i)] + (sorted[Math.ceil(i)] - sorted[Math.floor(i)]) * (i % 1); };
  return { meanMs: round(values.reduce((a, b) => a + b, 0) / values.length), p99Ms: round(q(0.99)), maxMs: round(sorted.at(-1)) };
}
function beginRun(piece) {
  run = { piece, epoch, end: null, windows: [], underrunAtSec: [], hiddenMs: 0, hiddenSince: document.hidden ? performance.now() : null,
    guiShownMs: 0, guiSince: byId('view').getAttribute('aria-pressed') === 'true' ? performance.now() : null, underruns: 0, latency: null };
}
function observe(result) {
  if (!run || !result.sampleRate) return;
  const timings = result.worker?.windows;
  if (timings && timings !== run.lastTimings) {
    collectTimings(run.windows, timings);
    run.lastTimings = timings;
  }
  if (result.playedFrames === undefined) return;
  const w = Math.floor(result.playedFrames / (WINDOW_SEC * result.sampleRate));
  const window = w < WINDOW_LIMIT ? (run.windows[w] ??= {}) : {};
  window.minBufferedMs ??= Infinity;
  window.underruns ??= 0;
  window.hidden ??= 0;
  window.gui ??= 0;
  if (result.bufferedMs !== undefined && result.state === 'playing') window.minBufferedMs = Math.min(window.minBufferedMs, result.bufferedMs);
  if (result.underruns > run.underruns) {
    window.underruns += result.underruns - run.underruns;
    run.underrunAtSec.push(round(result.playedFrames / result.sampleRate, 1));
    run.underruns = result.underruns;
  }
  // A longer lookahead cannot help a device that computes slower than it plays: say so once.
  const late = (x) => x?.underruns > 0 && x.mean > result.hop / result.sampleRate * 1000;
  if (late(run.windows[w - 1]) && late(run.windows[w - 2])) {
    show(byId('slow'), text(
      'This device cannot compute the performance in real time, so dropouts will continue. Closing other programs or turning Display off may help.',
      'この端末では計算が演奏に追いつかないため、音切れが続きます。ほかのアプリを閉じるか、「画面表示」をオフにすると改善することがあります。'));
  }
  if (document.hidden) window.hidden = 1;
  if (byId('view').getAttribute('aria-pressed') === 'true') window.gui = 1;
  if (!run.latency && player.session?.context) {
    const context = player.session.context;
    run.latency = { baseMs: round(context.baseLatency * 1000), outputMs: round((context.outputLatency ?? NaN) * 1000) };
  }
}
function record(result) {
  const now = performance.now();
  const w = result.worker ?? {};
  const g = gui ? JSON.parse(gui.metrics()) : {};
  const rate = result.sampleRate;
  return {
    v: 1,
    piece: run.piece, tag: page.dataset.tag || null, version: page.dataset.version, commit: page.dataset.commit,
    end: run.end ?? result.state,
    error: result.error ? String(result.error).slice(0, ERROR_CHARS) : null,
    durationSec: rate && result.playedFrames !== undefined ? round(result.playedFrames / rate, 1) : null,
    sampleRate: rate ?? null,
    latency: run.latency,
    initializationMs: round(result.initializationMs),
    buffer: { initialMs: result.bufferMs ?? null, finalMs: rate && w.targetFrames ? round(w.targetFrames / rate * 1000, 0) : null,
      minMs: round(result.minBufferedMs, 1) },
    frames: { generated: w.generatedFrames ?? null, played: result.playedFrames ?? null, missing: result.missingFrames ?? 0 },
    underruns: result.underruns ?? 0, underrunAtSec: run.underrunAtSec.slice(0, 100),
    interruptions: result.interruptions ?? null,
    hop: { count: w.hops ?? 0, meanMs: round(w.meanMs), p50Ms: round(w.p50Ms), p95Ms: round(w.p95Ms), p99Ms: round(w.p99Ms),
      maxMs: round(w.maxMs), overBudget: w.overBudget ?? 0 },
    snapshot: summary(w.snapshot),
    stages: w.stages ? { worker: summary(w.stages.worker), ecology: summary(w.stages.ecology), listener: summary(w.stages.listener) } : null,
    gui: { shownSec: round((run.guiShownMs + (run.guiSince === null ? 0 : now - run.guiSince)) / 1000, 1),
      decode: distribution(g.decode_ms ?? []), ui: distribution(g.ui_ms ?? []), cpu: distribution(g.cpu_ms ?? []) },
    ipad: IPAD,
    hiddenSec: round((run.hiddenMs + (run.hiddenSince === null ? 0 : now - run.hiddenSince)) / 1000, 1),
    windows: { sec: WINDOW_SEC,
      hopMeanMs: run.windows.map((x) => round(x.mean)), hopMaxMs: run.windows.map((x) => round(x.max)),
      minBufferedMs: run.windows.map((x) => x && Number.isFinite(x.minBufferedMs) ? round(x.minBufferedMs, 0) : null),
      underruns: run.windows.map((x) => x.underruns ?? null), hidden: run.windows.map((x) => x.hidden ?? null),
      gui: run.windows.map((x) => x.gui ?? null) },
  };
}
// Indented JSON with each number array on one line, for the live display.
const pretty = (value) => JSON.stringify(value, null, 2).replace(/\[\s+([-\d.,\snul]*?)\s+\]/g, (_, inner) => `[${inner.replace(/\s+/g, ' ')}]`);
function showMetrics(body) {
  byId('metrics').textContent = pretty(body);
}
function send(body) {
  if (!byId('send').checked) return;
  try { navigator.sendBeacon(METRICS_URL, new Blob([JSON.stringify(body)], { type: 'application/json' })); } catch {}
}
function flushPending() {
  if (!pending) return;
  send(pending);
  pending = null;
  byId('hardware').hidden = true;
}
async function hardware() {
  const details = { cores: navigator.hardwareConcurrency ?? null, memoryGb: navigator.deviceMemory ?? null, architecture: null, bitness: null, gpu: null };
  try {
    const hints = await navigator.userAgentData?.getHighEntropyValues(['architecture', 'bitness']);
    if (hints) Object.assign(details, { architecture: hints.architecture || null, bitness: hints.bitness || null });
  } catch {}
  try {
    const gl = document.createElement('canvas').getContext('webgl');
    const info = gl?.getExtension('WEBGL_debug_renderer_info');
    details.gpu = gl ? String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER)).slice(0, 200) : null;
    gl?.getExtension('WEBGL_lose_context')?.loseContext();
  } catch {}
  return details;
}
// One record per performance. After a dropout, ask once whether to add computer details.
async function finishRun(result, end) {
  if (!run) return;
  run.end ??= end ?? 'natural';
  const body = record(result);
  showMetrics(body);
  run = null;
  flushPending();
  if (!byId('send').checked) return;
  if (body.underruns > 0 && end !== 'pagehide') {
    pending = body;
    const details = await hardware();
    if (pending !== body) return;
    byId('hardware-values').textContent = JSON.stringify(details, null, 2);
    byId('hardware').hidden = false;
    byId('hardware-yes').onclick = () => {
      if (pending === body) {
        pending = { ...body, hardware: details };
        showMetrics(pending);
        flushPending();
      }
    };
    byId('hardware-no').onclick = () => { if (pending === body) flushPending(); };
  } else send(body);
}
document.addEventListener('visibilitychange', () => {
  if (!run) return;
  if (document.hidden) run.hiddenSince = performance.now();
  else if (run.hiddenSince !== null) { run.hiddenMs += performance.now() - run.hiddenSince; run.hiddenSince = null; }
});

// The details link opens the folded counters section before jumping to it.
document.querySelector('a[href="#demo-sent"]').onclick = () => { byId('sent').open = true; };

// ---- Playback ----
function controls() {
  const startButton = byId('start');
  const stopButton = byId('stop');
  const active = document.activeElement;
  // While the browser holds the sound back, Start is the gesture that brings it back.
  const interrupted = player?.result.state === 'interrupted';
  startButton.disabled = displayLost || !player || (!interrupted && (busy || !!player.session));
  stopButton.disabled = displayLost || !player || (!busy && !player.session && player.result.state === 'idle');
  if (active === startButton && startButton.disabled && !stopButton.disabled) {
    stopButton.focus({ preventScroll: true });
  } else if (active === stopButton && stopButton.disabled && !startButton.disabled) {
    startButton.focus({ preventScroll: true });
  }
}
// Before any sound the likely cause is a page older than the deployed assets: reload it.
function failure(error, played = false) {
  if (displayLost) return;
  state.dataset.state = 'error';
  state.textContent = (played
    ? text('Unable to play. Try Start again. ', '演奏できませんでした。もう一度「開始」をお試しください。')
    : text('Unable to start. This page may be out of date: reload it, then press Start. ',
      '演奏を開始できませんでした。このページが古くなっている可能性があります。再読み込みしてから「開始」を押してください。')) + (error ?? '');
  byId('error').hidden = false;
  byId('error').textContent = state.textContent;
}
function clock(result) {
  if (!result.sampleRate || result.playedFrames === undefined || !player?.session) return '';
  const s = Math.floor(result.playedFrames / result.sampleRate);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
// Updates arrive about 50 times a second; a live region must change only when its text does.
function show(element, value) {
  if (element.textContent !== value) element.textContent = value;
}
function update(result) {
  if (displayLost) return;
  gui.set_playback_state(result.state);
  state.dataset.state = result.state;
  if (result.state === 'error') failure(result.error, result.playedFrames !== undefined);
  else show(state, labels[result.state] ?? result.state);
  show(byId('time'), clock(result));
  observe(result);
  // The live record is rebuilt only while its panel is open: GUI timing arrays are large.
  if (run && byId('metrics').closest('details').open && performance.now() - lastShown > 1000) {
    lastShown = performance.now();
    showMetrics(record(result));
  }
  const completed = run;
  if (result.state === 'ended' || result.state === 'error') {
    void finishRun(result, result.state === 'error' ? 'error' : undefined);
  }
  controls();
  // A natural end during a switch belongs to the old performance.
  if (result.state === 'ended' && completed?.epoch === epoch && byId('repeat').checked) {
    setTimeout(() => {
      if (epoch === completed.epoch && byId('repeat').checked && !player.session) start(completed.piece);
    }, 0);
  }
}
function select(id) {
  selected = id;
  for (const element of document.querySelectorAll('.piece-score[data-piece], .piece-about[data-piece]')) element.hidden = element.dataset.piece !== id;
  for (const button of pieceButtons) button.setAttribute('aria-pressed', String(button.dataset.piece === id));
}
function stopCurrent(end) {
  if (run && player.session) void finishRun(structuredClone(player.result), end);
  return player.stop(STOP_FADE_SEC);
}
function begin() {
  if (player.result.state === 'interrupted') {
    // Before its first sound a performance loses nothing by starting again on a new device.
    if (player.result.playedFrames) player.resume();
    else start(run?.piece);
  } else if (!busy && !player.session) start();
}
// Any press on the page may bring back a sound that the browser holds.
document.addEventListener('pointerup', () => {
  if (player?.result.state === 'interrupted') player.resume();
}, { capture: true, passive: true });
function start(id = selected) {
  if (displayLost) return;
  byId('error').hidden = true;
  show(byId('slow'), '');
  const current = ++epoch;
  busy = true;
  controls();
  flushPending();
  // A start that the browser holds may never finish, and the queue would wait for it.
  if (player.result.state === 'interrupted') void stopCurrent('switch');
  // Serial disposal keeps rapid piece changes from leaving an AudioContext or Worker behind.
  queue = queue.then(async () => {
    await stopCurrent('switch');
    if (current !== epoch) return;
    select(id);
    gui.reset();
    gui.set_measurement(true);
    state.textContent = labels.initializing;
    // The score shown on the page is exactly the score performed.
    const block = document.querySelector(`.piece-score[data-piece="${id}"]`);
    const script = block.querySelector('pre.score').textContent;
    const config = block.querySelector('pre.config')?.textContent ?? '';
    beginRun(id);
    await player.start({ script, config, bufferMs: 2000 });
  }).catch(failure).finally(() => {
    if (current === epoch) { busy = false; controls(); }
  });
}
function stop() {
  byId('error').hidden = true;
  show(byId('slow'), '');
  const returnFocus = document.activeElement === byId('stop');
  ++epoch;
  byId('repeat').checked = false;
  busy = true;
  // Stop audio immediately, including while a different piece is being prepared.
  const stopping = stopCurrent('exit');
  queue = queue.then(async () => {
    await stopping;
    gui.reset();
    update({ state: 'idle' });
  }).catch(failure).finally(() => {
    busy = false;
    controls();
    if (returnFocus && document.activeElement === byId('stop') && !byId('start').disabled) {
      byId('start').focus({ preventScroll: true });
    }
  });
}
const fullscreen = byId('fullscreen');
// iPhone Safari offers no element full screen; drop the button rather than fail on press.
if (!document.fullscreenEnabled) fullscreen.remove();
fullscreen.onclick = async () => {
  byId('error').hidden = true;
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.querySelector('.instrument').requestFullscreen();
  } catch (error) {
    byId('error').hidden = false;
    byId('error').textContent = text('Full screen is unavailable in this browser. ', 'このブラウザでは全画面表示を利用できません。') + String(error);
  }
};
document.addEventListener('fullscreenchange', () => {
  fullscreen.textContent = document.fullscreenElement ? text('Leave full screen', '全画面を終了') : text('Full screen', '全画面');
});
// The embedded canvas must not trap the document's scroll gesture.
byId('gui').addEventListener('wheel', (event) => {
  if (document.fullscreenElement || event.ctrlKey) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  const factor = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? innerHeight : 1;
  window.scrollBy({ top: event.deltaY * factor, left: event.deltaX * factor, behavior: 'instant' });
}, { capture: true, passive: false });
// Nor may it keep touches or the Tab key: the GUI cancels both. Taps still reach it as pointer
// events, and a pan that the browser takes over must not leave its pointer pressed.
const wrap = document.querySelector('.canvas-wrap');
for (const type of ['touchstart', 'touchmove', 'touchend', 'touchcancel']) {
  wrap.addEventListener(type, (event) => {
    if (!document.fullscreenElement) event.stopImmediatePropagation();
  }, { capture: true, passive: true });
}
wrap.addEventListener('pointercancel', () => {
  document.dispatchEvent(new PointerEvent('pointerup', { clientX: -1, clientY: -1 }));
});
wrap.addEventListener('keydown', (event) => {
  if (event.key === 'Tab') event.stopImmediatePropagation();
}, { capture: true });
// (module (func (result v128) i32.const 0 i8x16.splat i8x16.popcnt))
const simd = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]));
const canvas = byId('gui');
const gl = canvas.getContext('webgl2');
const missing = [];
if (!simd) missing.push('WebAssembly SIMD');
if (typeof AudioWorkletNode === 'undefined') missing.push('AudioWorklet');
if (!gl || gl.isContextLost()) missing.push('WebGL2');
if (missing.length) {
  byId('repeat').disabled = true;
  byId('view').disabled = true;
  state.dataset.state = 'unsupported';
  state.textContent = text(
    `This browser cannot run Conchordal (missing: ${missing.join(', ')}).`,
    `このブラウザでは Conchordal を実行できません（未対応：${missing.join('、')}）。`,
  );
} else {
  try {
    canvas.addEventListener('webglcontextlost', () => {
      displayLost = true;
      ++epoch;
      const result = player?.result;
      void player?.stop();
      if (run && result) void finishRun({ ...result, error: 'display: WebGL2 context lost' }, 'error');
      byId('repeat').checked = false;
      byId('repeat').disabled = true;
      for (const button of pieceButtons) button.disabled = true;
      byId('view').disabled = true;
      byId('error').hidden = true;
      byId('time').textContent = '';
      state.dataset.state = 'unsupported';
      state.textContent = text('WebGL2 was lost. Reload to start a new performance.',
        'WebGL2 が使えなくなりました。再読み込みすると新しい演奏を開始できます。');
      controls();
    }, { once: true });
    const [{ BrowserPlayer }, guiModule] = await Promise.all([
      import(/* @vite-ignore */ `${assets}player.js`),
      import(/* @vite-ignore */ `${assets}gui-pkg/conchordal_web_ui.js`),
    ]);
    await guiModule.default();
    gui = new guiModule.WebGui();
    // The GUI focuses itself as it starts; the visitor's focus stays where it is.
    wrap.inert = true;
    await gui.start(canvas);
    wrap.inert = false;
    // Its hidden text input is not a stop of its own.
    if (canvas.nextElementSibling) canvas.nextElementSibling.tabIndex = -1;
    const fit = () => gui.set_viewport_scale(Math.min(1, canvas.clientWidth / 1200, canvas.clientHeight / 900));
    new ResizeObserver(fit).observe(canvas);
    fit();
    byId('view').onclick = () => {
      const shown = byId('view').getAttribute('aria-pressed') !== 'true';
      byId('view').setAttribute('aria-pressed', String(shown));
      wrap.hidden = !shown;
      gui.set_paused(!shown);
      if (run) {
        if (shown) run.guiSince = performance.now();
        else if (run.guiSince !== null) { run.guiShownMs += performance.now() - run.guiSince; run.guiSince = null; }
      }
      if (shown) fit();
    };
    // Name display failures: the player stops on any snapshot error, and the text alone
    // does not tell the display apart from the engine.
    player = new BrowserPlayer(update, (bytes) => {
      try { gui.push_snapshot(bytes); } catch (error) { throw new Error(`display: ${error?.stack || error}`); }
    });
    byId('start').onclick = begin;
    byId('stop').onclick = stop;
    // While a piece plays or is being prepared, choosing another switches to it;
    // otherwise choosing only selects, and Start plays the selection.
    for (const button of pieceButtons) {
      button.disabled = displayLost;
      button.onclick = () => (busy || player.session ? start(button.dataset.piece) : select(button.dataset.piece));
    }
    update({ state: 'idle' });
    function commands() {
      if (displayLost) return;
      for (const command of JSON.parse(gui.take_commands())) {
        if (command === 'start') begin();
        if (command === 'exit') stop();
      }
      requestAnimationFrame(commands);
    }
    requestAnimationFrame(commands);
    addEventListener('pagehide', () => {
      ++epoch;
      if (run && player.session) void finishRun(structuredClone(player.result), 'pagehide');
      flushPending();
      void player.stop();
    });
  } catch (error) {
    if (!displayLost) {
      state.dataset.state = 'error';
      state.textContent = text('Conchordal could not load. Reload this page to retry. ', 'Conchordal を読み込めませんでした。ページを再読み込みしてお試しください。') + String(error);
    }
  }
}
