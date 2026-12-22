import { client, sanitize } from './record.js';

// Analytics Engine keeps each data point for three months; blobs total at most 16 KB.
const MAX_BODY = 16 * 1024;

export default {
  async fetch(request, env) {
    if (request.method !== 'POST') return new Response(null, { status: 405, headers: { Allow: 'POST' } });
    // Browsers name the origin of every POST; only the demo page's own site may write records.
    if (request.headers.get('Origin') !== new URL(request.url).origin) return new Response(null, { status: 403 });
    if (Number(request.headers.get('Content-Length')) > MAX_BODY) return new Response(null, { status: 413 });
    const bytes = new Uint8Array(MAX_BODY);
    let size = 0;
    const reader = request.body?.getReader();
    if (reader) {
      try {
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          if (size + value.byteLength > MAX_BODY) {
            await reader.cancel();
            return new Response(null, { status: 413 });
          }
          bytes.set(value, size);
          size += value.byteLength;
        }
      } finally { reader.releaseLock(); }
    }
    const text = new TextDecoder().decode(bytes.subarray(0, size));
    let record;
    try { record = sanitize(JSON.parse(text)); } catch { record = null; }
    if (!record) return new Response(null, { status: 400 });
    const { browser, os } = client(request.headers.get('User-Agent') ?? '', record.ipad);
    const json = JSON.stringify(record);
    if (new TextEncoder().encode(json).byteLength > MAX_BODY) return new Response(null, { status: 413 });
    env.METRICS.writeDataPoint({
      indexes: [record.piece],
      blobs: [record.tag ?? record.version ?? '', record.commit ?? '', browser, os, record.end ?? '', json],
      doubles: [record.underruns ?? 0, record.durationSec ?? 0, record.hop?.meanMs ?? 0, record.hop?.p99Ms ?? 0,
        record.hop?.maxMs ?? 0, record.buffer?.minMs ?? 0, record.hardware ? 1 : 0],
    });
    return new Response(null, { status: 204 });
  },
};
