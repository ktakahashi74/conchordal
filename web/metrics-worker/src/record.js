// The demo page's counter record, rebuilt field by field. Anything outside this shape is dropped.
const num = (v) => {
  if (v < 0) throw new RangeError('negative counter');
  return typeof v === 'number' && Number.isFinite(v) ? v : null;
};
const flag = (v) => v === true;
const str = (max) => (v) => (typeof v === 'string' ? v.slice(0, max) : null);
const nums = (max) => (v) => (Array.isArray(v) ? v.slice(0, max).map(num) : []);
const dist = { meanMs: num, p99Ms: num, maxMs: num };
const shape = {
  v: num, piece: str(64), tag: str(32), version: str(32), commit: str(16), end: str(16), error: str(1000), ipad: flag,
  durationSec: num, sampleRate: num, initializationMs: num, underruns: num, interruptions: num, hiddenSec: num,
  underrunAtSec: nums(100),
  latency: { baseMs: num, outputMs: num },
  buffer: { initialMs: num, finalMs: num, minMs: num },
  frames: { generated: num, played: num, missing: num },
  hop: { count: num, meanMs: num, p50Ms: num, p95Ms: num, p99Ms: num, maxMs: num, overBudget: num },
  snapshot: dist,
  stages: { worker: dist, ecology: dist, listener: dist },
  gui: { shownSec: num, decode: dist, ui: dist, cpu: dist },
  windows: { sec: num, hopMeanMs: nums(1000), hopMaxMs: nums(1000), minBufferedMs: nums(1000),
    underruns: nums(1000), hidden: nums(1000), gui: nums(1000) },
  hardware: { cores: num, memoryGb: num, architecture: str(32), bitness: str(8), gpu: str(200) },
};
function pick(value, spec) {
  if (typeof spec === 'function') return spec(value);
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
  return Object.fromEntries(Object.entries(spec).map(([key, inner]) => [key, pick(value[key], inner)]));
}
export function sanitize(body) {
  const record = pick(body, shape);
  if (!record || record.v !== 1 || !record.hop || !record.buffer) return null;
  // The id form of samples/demo/pieces.json (web/scripts/build-demo.mjs).
  if (!/^[a-z0-9-]+$/.test(record.piece ?? '')) return null;
  if (!body.hardware) delete record.hardware;
  return record;
}
// Browser and OS families only; the raw User-Agent is not kept. An iPad names itself a Mac.
export function client(userAgent = '', ipad = false) {
  const browser = [[/Edg(?:iOS|A)?\/(\d+)/, 'Edge'], [/(?:Firefox|FxiOS)\/(\d+)/, 'Firefox'],
    [/(?:Chrome|CriOS)\/(\d+)/, 'Chrome'], [/Version\/(\d+)\S*(?: Mobile\/\S+)? Safari\//, 'Safari']]
    .map(([re, name]) => [userAgent.match(re), name]).find(([m]) => m);
  const os = [[/iPhone|iPad/, 'iOS'], [/Android/, 'Android'], [/CrOS/, 'ChromeOS'], [/Mac OS X|Macintosh/, 'macOS'],
    [/Windows/, 'Windows'], [/Linux/, 'Linux']].find(([re]) => re.test(userAgent));
  return { browser: browser ? `${browser[1]} ${browser[0][1]}` : 'other', os: ipad ? 'iOS' : os ? os[1] : 'other' };
}
