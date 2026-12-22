// node web/metrics-worker/test.mjs [record.json]: the endpoint keeps only the allowlist.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import worker from './src/index.js';
import { client, sanitize } from './src/record.js';

const sample = process.argv[2] ? JSON.parse(readFileSync(process.argv[2], 'utf8'))
  : { v: 1, piece: 'b2', version: '0.5.0', commit: 'abcdef12', end: 'natural', underruns: 0,
    hop: { meanMs: 1.5 }, buffer: { minMs: 1900 }, windows: { sec: 5, hopMeanMs: [1.2, 1.4] } };
const kept = sanitize({ ...sample, seed: 42, outputPeak: 0.9, nested: { x: 1 }, hop: { ...sample.hop, extra: 1 } });
assert.equal(kept.seed, undefined);
assert.equal(kept.outputPeak, undefined);
assert.equal(kept.nested, undefined);
assert.equal(kept.hop.extra, undefined);
assert.equal(kept.hardware, undefined);
assert.equal(kept.piece, sample.piece);
assert.deepEqual(kept.windows.hopMeanMs, sample.windows.hopMeanMs);
assert.equal(sanitize({ ...sample, v: 2 }), null);
assert.equal(kept.error, null);
assert.equal(sanitize({ ...sample, end: 'error', error: 'display: RuntimeError' }).error, 'display: RuntimeError');
assert.equal(sanitize({ ...sample, error: 'x'.repeat(1500) }).error.length, 1000);
assert.equal(sanitize({ ...sample, error: { stack: 'x' } }).error, null);
assert.equal(sanitize([]), null);
for (const piece of ['', 'Colony', 'a b', '../x', undefined]) assert.equal(sanitize({ ...sample, piece }), null);
assert.throws(() => sanitize({ ...sample, underruns: -1 }), RangeError);
assert.equal(sanitize({ ...sample, hardware: { cores: 8, serial: 'x' } }).hardware.serial, undefined);
assert.deepEqual(client('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36'),
  { browser: 'Chrome 157', os: 'macOS' });
assert.deepEqual(client('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/19.1 Safari/605.1.15'),
  { browser: 'Safari 19', os: 'macOS' });
assert.deepEqual(client('Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1'),
  { browser: 'Safari 18', os: 'iOS' });
assert.deepEqual(client('Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/135.0.7049.53 Mobile/15E148 Safari/604.1'),
  { browser: 'Chrome 135', os: 'iOS' });
assert.deepEqual(client('Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) FxiOS/136.0 Mobile/15E148 Safari/605.1.15'),
  { browser: 'Firefox 136', os: 'iOS' });
assert.deepEqual(client('Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 EdgiOS/135.0.3179.54 Mobile/15E148 Safari/605.1.15'),
  { browser: 'Edge 135', os: 'iOS' });
assert.equal(client('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/19.1 Safari/605.1.15',
  sanitize({ ...sample, ipad: true }).ipad).os, 'iOS');

const points = [];
const env = { METRICS: { writeDataPoint: (p) => points.push(p) } };
const origin = 'https://www.conchordal.org';
const post = (body, method = 'POST', headers = { Origin: origin }) => worker.fetch(new Request(`${origin}/demo/metrics`,
  { method, body: method === 'POST' ? body : undefined, headers: { 'User-Agent': 'Firefox/150.0 (X11; Linux x86_64)', ...headers } }), env);
assert.equal((await post(JSON.stringify(sample))).status, 204);
assert.equal((await post('', 'GET')).status, 405);
assert.equal((await post('not json')).status, 400);
for (const headers of [{}, { Origin: 'null' }, { Origin: 'https://example.com' }]) {
  assert.equal((await post(JSON.stringify(sample), 'POST', headers)).status, 403);
}
assert.equal((await post(JSON.stringify({ ...sample, windows: { sec: 5, underruns: [0, -3] } }))).status, 400);
assert.equal((await post('x'.repeat(17 * 1024))).status, 413);
assert.equal((await post('{"v":1,"piece":"colony"}')).status, 400);
for (const key of ['hop', 'buffer']) {
  for (const value of [undefined, null, [], 1]) {
    assert.equal((await post(JSON.stringify({ ...sample, [key]: value }))).status, 400);
  }
}
assert.equal(points.length, 1, 'invalid shapes must not write a data point');
const multibyte = JSON.stringify({ ...sample, extra: 'あ'.repeat(6000) });
assert.ok(multibyte.length < 16 * 1024);
assert.ok(new TextEncoder().encode(multibyte).byteLength > 16 * 1024);
assert.equal((await post(multibyte)).status, 413);
let pulls = 0, cancelled = false;
const oversized = new ReadableStream({
  pull(controller) {
    pulls++;
    controller.enqueue(new Uint8Array(pulls === 1 ? 16 * 1024 : 1));
  },
  cancel() { cancelled = true; },
}, { highWaterMark: 0 });
assert.equal((await worker.fetch(new Request('https://www.conchordal.org/demo/metrics',
  { method: 'POST', body: oversized, duplex: 'half', headers: { Origin: origin } }), env)).status, 413);
assert.equal(pulls, 2, 'stop reading at the first byte over the limit');
assert.equal(cancelled, true);
assert.equal(points.length, 1);
assert.equal(points[0].indexes[0], sample.piece);
assert.ok(!points[0].blobs.some((b) => /X11|seed/.test(b)), 'raw User-Agent or seed stored');
console.log('metrics-worker: ok');
