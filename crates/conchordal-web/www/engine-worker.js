import init, { BrowserEngine } from "./pkg/conchordal_web.js";

let engine, port, targetFrames, produced = 0, played = 0;
let stopped = false, pumping = false, primed = false, completed = false;
let sampleRate, nextMetrics = 0, nextSnapshotFrame = 0, snapshotIntervalFrames = 0;
let firstHopMs, overBudget = 0;
const WINDOW_SEC = 5;
const MAX_HOP_SAMPLES = 1024;
const MAX_SNAPSHOT_SAMPLES = 256;
const MAX_WINDOWS = 120;
// Growth stops where an average-real-time device rides out the stall seen on the M5.
const MAX_TARGET_SEC = 8;
// Matches runtime::UI_MIN_INTERVAL (33 ms), paced in score frames so prefill stays smooth.
const UI_MIN_INTERVAL_MS = 33;

class Timings {
  constructor(capacity) {
    this.samples = new Float64Array(capacity);
    this.count = 0;
    this.sum = 0;
    this.max = null;
  }

  add(value) {
    this.samples[this.count % this.samples.length] = value;
    this.count++;
    this.sum += value;
    this.max = this.max === null ? value : Math.max(this.max, value);
  }

  sortedSamples() {
    return this.samples.slice(0, Math.min(this.count, this.samples.length)).sort();
  }

  distribution() {
    return { count: this.count, meanMs: this.count ? this.sum / this.count : null,
      p99Ms: quantile(this.sortedSamples(), 0.99), maxMs: this.max };
  }
}

function quantile(sorted, p) {
  if (!sorted.length) return null;
  const i = (sorted.length - 1) * p;
  return sorted[Math.floor(i)] + (sorted[Math.ceil(i)] - sorted[Math.floor(i)]) * (i % 1);
}

const times = new Timings(MAX_HOP_SAMPLES);
const snapshotTimes = new Timings(MAX_SNAPSHOT_SAMPLES);
const stageTimes = Array.from({ length: 3 }, () => new Timings(MAX_HOP_SAMPLES));
const windows = Array.from({ length: MAX_WINDOWS }, () => ({ index: -1, hops: 0, sum: 0, max: 0 }));
let lastWindow = -1;

function metrics() {
  const sorted = times.sortedSamples();
  const [worker, ecology, listener] = stageTimes.map((stage) => stage.distribution());
  const hopMeanMs = [], hopMaxMs = [];
  for (let i = Math.max(0, lastWindow - MAX_WINDOWS + 1); i <= lastWindow; i++) {
    const window = windows[i % MAX_WINDOWS];
    if (window.index === i) {
      hopMeanMs.push(window.sum / window.hops);
      hopMaxMs.push(window.max);
    }
  }
  return { snapshot: snapshotTimes.distribution(), stages: { worker, ecology, listener },
    windows: { sec: WINDOW_SEC, first: Math.max(0, lastWindow - MAX_WINDOWS + 1), hopMeanMs, hopMaxMs },
    targetFrames, hops: times.count, generatedFrames: produced, generatedSeconds: produced / sampleRate,
    firstHopMs, meanMs: times.count ? times.sum / times.count : null,
    p50Ms: quantile(sorted, 0.5), p95Ms: quantile(sorted, 0.95), p99Ms: quantile(sorted, 0.99),
    maxMs: times.max ?? undefined, overBudget };
}

function fail(error) {
  stopped = true;
  postMessage({ type: "error", message: String(error?.stack || error) });
}

function pump() {
  pumping = false;
  if (stopped || completed) return;
  try {
    // One hop per task keeps stop/end commands responsive during prefill.
    if (produced - played < targetFrames && !engine.finished()) {
      const start = performance.now();
      const pcm = engine.step();
      const stages = engine.stage_ms();
      for (let i = 0; i < 3; i++) stageTimes[i].add(stages[i]);
      const hop = engine.hop_len();
      const frame = produced + hop;
      if (frame >= nextSnapshotFrame || engine.finished()) {
        const began = performance.now();
        const bytes = engine.snapshot();
        snapshotTimes.add(performance.now() - began);
        // The snapshot describes the score up to the end of this hop's PCM.
        postMessage({ type: "snapshot", buffer: bytes.buffer, frame }, [bytes.buffer]);
        nextSnapshotFrame = frame + snapshotIntervalFrames;
      }
      const elapsed = performance.now() - start;
      firstHopMs ??= elapsed;
      times.add(elapsed);
      if (elapsed > engine.hop_len() / sampleRate * 1000) overBudget++;
      lastWindow = Math.floor(produced / (WINDOW_SEC * sampleRate));
      const window = windows[lastWindow % MAX_WINDOWS];
      if (window.index !== lastWindow) {
        window.index = lastWindow;
        window.hops = 0;
        window.sum = 0;
        window.max = 0;
      }
      window.hops++;
      window.sum += elapsed;
      window.max = Math.max(window.max, elapsed);
      produced += engine.hop_len();
      port.postMessage({ type: "pcm", channels: engine.output_channels(), buffer: pcm.buffer }, [pcm.buffer]);
    }
    if (engine.finished()) {
      completed = true;
      port.postMessage({ type: "end" });
      postMessage({ type: "complete", metrics: metrics() });
    }
    if (!primed && (produced - played >= targetFrames || completed)) {
      primed = true;
      port.postMessage({ type: "primed" });
    }
    if (performance.now() > nextMetrics) {
      postMessage({ type: "metrics", metrics: metrics() });
      nextMetrics = performance.now() + 1000;
    }
    schedule();
  } catch (error) { fail(error); }
}

function schedule() {
  if (!pumping && !stopped && !completed && produced - played < targetFrames) {
    pumping = true;
    // MessageChannel avoids the nested setTimeout 4 ms clamp.
    tasks.port2.postMessage(null);
  }
}

const tasks = new MessageChannel();
tasks.port1.onmessage = pump;
self.onmessage = async ({ data }) => {
  try {
    if (data.type === "init") {
      sampleRate = data.sampleRate;
      port = data.port;
      port.onmessage = ({ data }) => {
        if (data.type === "credit") { played = data.playedFrames; schedule(); }
      };
      port.start();
      await init();
      const start = performance.now();
      engine = new BrowserEngine(data.script, data.config, data.seed, sampleRate);
      const hop = engine.hop_len();
      snapshotIntervalFrames = Math.max(1, Math.round(sampleRate * UI_MIN_INTERVAL_MS / 1000 / hop)) * hop;
      targetFrames = Math.ceil(data.bufferMs * sampleRate / 1000 / hop) * hop;
      postMessage({ type: "initialized", initializationMs: performance.now() - start,
        hop, targetFrames });
      schedule();
    } else if (data.type === "grow") {
      // After an underrun, keep more audio ahead so that a similar stall is absorbed.
      const hop = engine.hop_len();
      targetFrames = Math.min(targetFrames * 2, Math.ceil(MAX_TARGET_SEC * sampleRate / hop) * hop);
      postMessage({ type: "metrics", metrics: metrics() });
      schedule();
    } else if (data.type === "end") {
      engine?.request_end();
      schedule();
    } else if (data.type === "stop") {
      stopped = true;
      engine?.free();
      close();
    }
  } catch (error) { fail(error); }
};
