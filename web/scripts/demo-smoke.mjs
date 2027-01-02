// Headless check of the built demo page (web/dist): every piece plays without dropouts,
// the page makes no cross-origin request and no CSP violation, and the counters it sends
// are exactly the allowlist. Audio goes to Chrome's fake output; nothing reaches a device.
// usage: node web/scripts/demo-smoke.mjs <dist_dir> <seconds_per_piece> [out.json]
import { spawn } from 'node:child_process';
import { isDeepStrictEqual } from 'node:util';
import { createServer } from 'node:http';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';

const [dist, secondsArg, out] = process.argv.slice(2);
if (!dist || !secondsArg) throw new Error('usage: node demo-smoke.mjs <dist_dir> <seconds_per_piece> [out.json]');
const seconds = Number(secondsArg);
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css',
  '.wasm': 'application/wasm', '.json': 'application/json', '.rhai': 'text/plain', '.toml': 'text/plain',
  '.txt': 'text/plain', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.xml': 'application/xml' };
const posts = [];
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (req.method === 'POST') {
    let body = '';
    req.on('data', (c) => { body += c; });
    req.on('end', () => { posts.push({ path, body }); res.writeHead(204).end(); });
    return;
  }
  let file = normalize(join(dist, path));
  if (!file.startsWith(normalize(dist))) return res.writeHead(403).end();
  try { if (statSync(file).isDirectory()) file = join(file, 'index.html'); res.writeHead(200, { 'Content-Type': types[extname(file)] ?? 'application/octet-stream' }).end(readFileSync(file)); }
  catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const origin = `http://127.0.0.1:${server.address().port}`;

const profile = mkdtempSync(join(process.env.TMPDIR ?? tmpdir(), 'demo-smoke-'));
const chrome = spawn(process.env.CHROME ?? 'google-chrome', ['--headless', '--mute-audio', '--disable-audio-output',
  '--autoplay-policy=no-user-gesture-required', '--disable-dev-shm-usage', '--disable-background-networking',
  '--no-first-run', '--no-default-browser-check', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--window-size=1200,900', '--use-angle=swiftshader', '--enable-unsafe-swiftshader', 'about:blank'],
  { stdio: ['ignore', 'ignore', 'pipe'] });
const wsUrl = await new Promise((resolve, reject) => {
  let log = '';
  chrome.stderr.on('data', (c) => { log += c; const m = log.match(/DevTools listening on (ws:\/\/\S+)/); if (m) resolve(m[1]); });
  chrome.on('exit', () => reject(new Error(`chrome exited: ${log}`)));
});
const exited = new Promise((r) => chrome.on('exit', r));
let closeBrowser = () => {};
// A graceful close lets Chrome remove its own temporary directories.
const cleanup = async () => {
  closeBrowser();
  const killer = setTimeout(() => chrome.kill(), 5000);
  await exited;
  clearTimeout(killer);
  server.close();
  rmSync(profile, { recursive: true, force: true });
};
// Chrome and the server must not outlive a failed check.
try {
  const browser = new WebSocket(wsUrl);
  await new Promise((r) => browser.addEventListener('open', r, { once: true }));
  let id = 0; const waits = new Map(); const events = [];
  browser.addEventListener('message', (e) => {
    const m = JSON.parse(e.data);
    if (m.id) {
      const wait = waits.get(m.id);
      waits.delete(m.id);
      if (wait) m.error ? wait.reject(new Error(JSON.stringify(m.error))) : wait.resolve(m.result);
      return;
    }
    events.push(m);
  });
  const call = (method, params = {}, sessionId) => new Promise((resolve, reject) => {
    const n = ++id; waits.set(n, { resolve, reject }); browser.send(JSON.stringify({ id: n, method, params, sessionId }));
  });
  closeBrowser = () => browser.send(JSON.stringify({ id: ++id, method: 'Browser.close' }));
  const { targetId } = await call('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await call('Target.attachToTarget', { targetId, flatten: true });
  const page = (method, params) => call(method, params, sessionId);
  async function evaluate(expression) {
    const r = await page('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
    return r.result.value;
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  async function until(expression, ms) {
    for (const end = Date.now() + ms; Date.now() < end; await sleep(200)) {
      try { if (await evaluate(expression)) return true; } catch {}
    }
    return false;
  }
  for (const domain of ['Runtime', 'Page', 'Log', 'Network']) await page(`${domain}.enable`);
  await page('Emulation.setDeviceMetricsOverride', { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
  await page('Page.addScriptToEvaluateOnNewDocument', { source:
    `window.__csp = [];
    document.addEventListener('securitypolicyviolation', e => window.__csp.push(e.violatedDirective + ' ' + e.blockedURI));
    window.__audioContexts = [];
    window.AudioContext = class extends AudioContext {
      constructor(...args) { super(...args); window.__audioContexts.push(this); }
    };` });

  // Fields the page may send; anything else in a POST body fails the check.
  const allowed = ['v', 'piece', 'tag', 'version', 'commit', 'end', 'error', 'durationSec', 'sampleRate', 'latency', 'initializationMs',
    'buffer', 'frames', 'underruns', 'underrunAtSec', 'interruptions', 'hop', 'snapshot', 'stages', 'gui', 'ipad', 'hiddenSec', 'windows', 'hardware'];
  const failures = [];
  const results = [];
  const live = "JSON.parse(document.getElementById('demo-metrics').textContent || 'null')";
  const withoutWebGL2 = [];
  const noWebGL2 = await page('Page.addScriptToEvaluateOnNewDocument', { source: `
    const originalContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (kind, ...args) {
      const blocked = !location.pathname.startsWith('/ja/') || this.id === 'demo-gui';
      return kind === 'webgl2' && blocked ? null : originalContext.call(this, kind, ...args);
    };` });
  for (const locale of ['', 'ja/']) {
    await page('Page.navigate', { url: `${origin}/${locale}demo/` });
    if (!await until(`location.pathname === '/${locale}demo/' && document.getElementById('demo-state')?.dataset.state === 'unsupported'`, 10000)) {
      failures.push(`${locale || 'en'}: missing WebGL2 did not block playback`);
      continue;
    }
    const blocked = await evaluate(`(() => {
      const start = document.getElementById('demo-start');
      start.click();
      return { message: document.getElementById('demo-state').textContent, startDisabled: start.disabled,
        audioContexts: window.__audioContexts.length, playerLoaded: performance.getEntriesByType('resource')
          .some(e => new URL(e.name).pathname.endsWith('/player.js')) };
    })()`);
    withoutWebGL2.push({ locale: locale || 'en', unavailableOn: locale ? 'display canvas' : 'all canvases', ...blocked });
    if (!blocked.message.includes('WebGL2') || /AudioWorklet|SIMD/.test(blocked.message)
      || !blocked.startDisabled || blocked.audioContexts !== 0 || blocked.playerLoaded) {
      failures.push(`${locale || 'en'}: unsupported page must name WebGL2 and leave audio inactive`);
    }
  }
  await page('Page.removeScriptToEvaluateOnNewDocument', { identifier: noWebGL2.identifier });
  for (const locale of ['', 'ja/']) {
    await page('Page.navigate', { url: `${origin}/${locale}demo/` });
    if (!await until("!document.getElementById('demo-start').disabled", 60000)) {
      failures.push(`${locale || 'en'}: Start never enabled: ${await evaluate("document.getElementById('demo-state').textContent")}`);
      const csp = await evaluate('window.__csp');
      if (csp.length) failures.push(`${locale || 'en'}: CSP violations: ${csp}`);
      continue;
    }
    if (!await evaluate("document.getElementById('demo-room') === null")) failures.push(`${locale || 'en'}: Room toggle remains`);
    await evaluate("document.querySelector('#demo-sent details').open = true");
    const pieces = await evaluate("[...document.querySelectorAll('.piece-score[data-piece]')].map((e) => e.dataset.piece)");
    const scoreChecks = await evaluate(`Promise.all([...document.querySelectorAll('.piece-score[data-piece]')].map(async (block) => {
      const response = await fetch(block.querySelector('.score-links a[download]').href);
      return { piece: block.dataset.piece, ok: response.ok && block.querySelector('pre.score').textContent === await response.text() };
    }))`);
    for (const check of scoreChecks) {
      if (!check.ok) failures.push(`${locale || 'en'} ${check.piece}: score text differs from served Rhai`);
    }
    for (const piece of locale ? pieces.slice(0, 1) : pieces) {
      const before = posts.length;
      if (pieces.length > 1) await evaluate(`document.querySelector('button.piece[data-piece="${piece}"]').click()`);
      await evaluate("document.getElementById('demo-start').click()");
      if (!await until("document.getElementById('demo-state').dataset.state === 'playing'", 60000)) {
        failures.push(`${piece}: never played: ${await evaluate("document.getElementById('demo-state').textContent")}`);
        continue;
      }
      await sleep(seconds * 1000 / 2);
      if (process.env.SHOTS) {
        for (const [w, h] of [[1200, 900], [1440, 900]]) {
          await page('Emulation.setDeviceMetricsOverride', { width: w, height: h, deviceScaleFactor: 1, mobile: false });
          await evaluate("document.querySelector('.instrument').scrollIntoView()");
          await sleep(1500);
          const shot = await page('Page.captureScreenshot', { format: 'png' });
          writeFileSync(join(process.env.SHOTS, `${locale ? 'ja' : 'en'}-${piece}-${w}.png`), Buffer.from(shot.data, 'base64'));
        }
        const full = await page('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
        writeFileSync(join(process.env.SHOTS, `${locale ? 'ja' : 'en'}-${piece}-full.png`), Buffer.from(full.data, 'base64'));
        await page('Emulation.setDeviceMetricsOverride', { width: 1200, height: 900, deviceScaleFactor: 1, mobile: false });
      }
      // Hidden display: the GUI pauses and the sound continues.
      await evaluate("document.getElementById('demo-view').click()");
      await sleep(seconds * 1000 / 2);
      await evaluate("document.getElementById('demo-view').click()");
      await until(`${live}?.durationSec >= ${seconds * 0.9}`, 10000);
      // Keep the full English stop matrix. Drain one Japanese performance and restart below.
      const natural = locale === 'ja/';
      if (!natural) await evaluate("document.getElementById('demo-stop').click()");
      const expected = natural ? 'ended' : 'idle';
      if (!await until(`document.getElementById('demo-state').dataset.state === '${expected}'`, natural ? 150000 : 10000)) {
        failures.push(`${piece}: never reached ${expected}`);
      }
      await sleep(500);
      const sent = posts.slice(before).filter((p) => p.path === '/demo/metrics');
      const record = await evaluate(live);
      results.push({ locale: locale || 'en', piece, record, posts: sent.length });
      if (!record || record.underruns !== 0 || record.frames.missing !== 0) failures.push(`${piece}: dropouts ${JSON.stringify(record?.frames)}`);
      if (natural && (!record?.frames?.generated || record.frames.played !== record.frames.generated
        || await evaluate("document.getElementById('demo-start').disabled"))) {
        failures.push(`${piece}: incomplete drain or restart disabled`);
      }
      if (!record?.hop?.count) failures.push(`${piece}: no hops`);
      if (!record?.gui?.decode) failures.push(`${piece}: the display received no snapshot`);
      if (sent.length !== 1) failures.push(`${piece}: expected one counters POST, got ${sent.length}`);
      if (sent.length === 1 && !isDeepStrictEqual(record, JSON.parse(sent[0].body))) failures.push(`${locale || 'en'} ${piece}: preview differs from sent JSON`);
      for (const p of sent) {
        const body = JSON.parse(p.body);
        const extra = Object.keys(body).filter((k) => !allowed.includes(k));
        if (extra.length) failures.push(`${piece}: unexpected fields ${extra}`);
        if (body.end !== (natural ? 'natural' : 'exit')) failures.push(`${piece}: end ${body.end}`);
        if (/seed|outputPeak|nonzeroFrames/.test(p.body)) failures.push(`${piece}: audio-derived or seed field sent`);
      }
    }
    const csp = await evaluate('window.__csp');
    if (csp.length) failures.push(`${locale || 'en'}: CSP violations: ${csp}`);
  }
  // Sending turned off: a performance produces no POST.
  {
    const before = posts.length;
    await evaluate("document.getElementById('demo-send').click()");
    if (await evaluate("localStorage.getItem('conchordal-demo-metrics')") !== 'off') failures.push('opt-out was not stored');
    await evaluate("document.getElementById('demo-start').click()");
    if (!await until("document.getElementById('demo-state').dataset.state === 'playing'", 60000)) failures.push('sending off: never played');
    await sleep(2000);
    await evaluate("document.getElementById('demo-stop').click()");
    await sleep(1000);
    if (posts.length !== before) failures.push(`sending off still posted ${posts.length - before}`);
    await evaluate("document.getElementById('demo-send').click()");
    if (await evaluate("localStorage.getItem('conchordal-demo-metrics')") !== null) failures.push('enabling counters kept a stored preference');
  }
  // A device that stops and never comes back: Start begins a silent performance again, and
  // choosing a piece replaces one that has sounded.
  const strand = `(() => { const c = window.__audioContexts.at(-1);
    c.resume = () => new Promise(() => {}); void c.suspend(); return window.__audioContexts.length; })()`;
  const inState = (name) => until(`document.getElementById('demo-state').dataset.state === '${name}'`, 20000);
  const recovery = [];
  for (const [name, sounded, press] of [
    ['before the first sound', false, "document.getElementById('demo-start').click()"],
    ['during a performance', true, "document.querySelectorAll('button.piece')[1].click()"],
  ]) {
    await evaluate("document.getElementById('demo-start').click()");
    if (sounded) {
      await inState('playing');
      await sleep(1000);
    } else await until("window.__audioContexts.at(-1).state === 'running'", 5000);
    const contexts = await evaluate(strand);
    const held = await inState('interrupted');
    await evaluate(press);
    const back = await inState('playing');
    await sleep(1500);
    const now = await evaluate(`({ contexts: window.__audioContexts.length, open: window.__audioContexts.filter(c => c.state !== 'closed').length,
      time: document.getElementById('demo-time').textContent })`);
    recovery.push({ name, held, back, ...now });
    if (!held || !back || now.contexts !== contexts + 1 || now.open !== 1 || !/^0:0[1-9]$/.test(now.time)) {
      failures.push(`stranded device ${name}: ${JSON.stringify(recovery.at(-1))}`);
    }
    await evaluate("document.getElementById('demo-stop').click()");
    await inState('idle');
  }
  const csp = await evaluate('window.__csp');
  if (csp.length) failures.push(`CSP violations: ${csp}`);
  // Losing the actual display context must close the current audio device and cancel repeat.
  let lostWebGL2 = null;
  await evaluate("document.getElementById('demo-repeat').checked = true; document.getElementById('demo-start').click()");
  if (!await until("document.getElementById('demo-state').dataset.state === 'playing'", 60000)) {
    failures.push('context loss: never played');
  } else {
    const contexts = await evaluate('window.__audioContexts.length');
    const induced = await evaluate(`(() => {
      const ext = document.getElementById('demo-gui').getContext('webgl2')?.getExtension('WEBGL_lose_context');
      if (!ext) return false;
      ext.loseContext(); return true;
    })()`);
    if (!induced || !await until("document.getElementById('demo-state').dataset.state === 'unsupported'"
      + " && window.__audioContexts.every(c => c.state === 'closed')", 10000)) {
      failures.push('context loss: playback did not shut down');
    } else {
      lostWebGL2 = await evaluate(`(() => {
        document.getElementById('demo-start').click();
        document.querySelector('button.piece').click();
        return { message: document.getElementById('demo-state').textContent,
          startDisabled: document.getElementById('demo-start').disabled,
          repeat: document.getElementById('demo-repeat').checked,
          contexts: window.__audioContexts.map(c => c.state), record: ${live}?.end, error: ${live}?.error };
      })()`);
      if (!lostWebGL2.startDisabled || lostWebGL2.repeat || lostWebGL2.contexts.length !== contexts
        || !lostWebGL2.message.includes('WebGL2') || lostWebGL2.record !== 'error'
        || !lostWebGL2.error?.includes('WebGL2')) failures.push('context loss: restart, notice or error record');
    }
  }
  // GPC overrides the old stored opt-in and removes it on the next visit.
  await evaluate("localStorage.setItem('conchordal-demo-metrics', 'on')");
  await page('Page.addScriptToEvaluateOnNewDocument', { source:
    "Object.defineProperty(navigator, 'globalPrivacyControl', { value: true, configurable: true });" });
  await page('Page.navigate', { url: `${origin}/demo/` });
  if (!await until("!document.getElementById('demo-start').disabled", 60000)) failures.push('GPC: Start never enabled');
  if (await evaluate("document.getElementById('demo-send').checked") !== false) failures.push('GPC did not disable counters');
  if (await evaluate("localStorage.getItem('conchordal-demo-metrics')") !== null) failures.push('GPC kept the old stored opt-in');
  {
    const before = posts.length;
    await evaluate("document.getElementById('demo-start').click()");
    if (!await until("document.getElementById('demo-state').dataset.state === 'playing'", 60000)) failures.push('GPC: never played');
    await sleep(2000);
    await evaluate("document.getElementById('demo-stop').click()");
    await until("document.getElementById('demo-state').dataset.state === 'idle'", 10000);
    await sleep(1000);
    if (posts.length !== before) failures.push(`GPC still posted ${posts.length - before}`);
    const csp = await evaluate('window.__csp');
    if (csp.length) failures.push(`GPC: CSP violations: ${csp}`);
  }
  const exceptions = events.filter((m) => m.method === 'Runtime.exceptionThrown').map((m) => m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text);
  if (exceptions.length) failures.push(`exceptions: ${exceptions}`);
  const foreign = events.filter((m) => m.method === 'Network.requestWillBeSent').map((m) => m.params.request.url)
    .filter((url) => !url.startsWith(origin) && !url.startsWith('data:') && !url.startsWith('blob:'));
  if (foreign.length) failures.push(`cross-origin requests: ${[...new Set(foreign)]}`);
  const summary = { pass: failures.length === 0, failures, withoutWebGL2, lostWebGL2, recovery, browser: (await call('Browser.getVersion')).product,
    results: results.map(({ locale, piece, record, posts }) => ({ locale, piece, posts, end: record?.end, frames: record?.frames, durationSec: record?.durationSec,
      underruns: record?.underruns, hop: record?.hop, stages: record?.stages, minBufferMs: record?.buffer?.minMs })) };
  if (out) writeFileSync(out, JSON.stringify({ ...summary, records: results.map((r) => r.record), bodies: posts }, null, 1));
  console.log(JSON.stringify(summary, null, 1));
  await cleanup();
  process.exit(summary.pass ? 0 : 1);
} catch (error) {
  console.error(error);
  await cleanup();
  process.exit(1);
}
