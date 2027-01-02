// Safari and iOS start an AudioContext only from a gesture, and any context may later be
// suspended or interrupted: by a call, a change of output or the browser itself.
const GESTURE_GRACE_MS = 2000;
const RESUME_RETRY_MS = 500;
const IDLE_CLOSE_MS = 10000;

export class BrowserPlayer {
  constructor(onUpdate = () => {}, onSnapshot = () => {}) {
    this.onUpdate = onUpdate;
    this.onSnapshot = onSnapshot;
    this.device = null;
    this.session = null;
    this.result = { state: "idle" };
  }

  update(fields) {
    Object.assign(this.result, fields);
    this.onUpdate(this.result);
  }

  // Performances that follow each other share one audio device, so that Repeat and a piece
  // change play without another gesture. Only a running device is kept: on iOS one that has
  // stopped may not come back, and a new one starts from the gesture that asks for it.
  open(sampleRate) {
    clearTimeout(this.idle);
    if (this.device?.sampleRate !== sampleRate || this.device.context.state !== "running") {
      this.close();
      this.device = { sampleRate, context: new AudioContext({ sampleRate, latencyHint: "interactive" }) };
    }
    return this.device;
  }

  close() {
    clearTimeout(this.idle);
    const context = this.device?.context;
    this.device = null;
    if (context && context.state !== "closed") Promise.resolve(context.close()).catch(() => {});
  }

  async start({ script, config = "", seed, bufferMs = 2000, sampleRate = 48000 }) {
    if (this.session) throw new Error("A performance is already active");
    if (!Number.isFinite(bufferMs) || bufferMs < 50 || bufferMs > 8000) {
      throw new Error("Buffer must be between 50 and 8000 ms");
    }
    seed ??= crypto.getRandomValues(new Uint32Array(1))[0];
    // iOS mutes the default (ambient) session under the silent switch.
    if (navigator.audioSession) navigator.audioSession.type = "playback";
    const device = this.open(sampleRate);
    const { context } = device;
    const session = { context, snapshots: [], playedFrames: 0 };
    const over = new Promise((resolve) => { session.over = resolve; });
    this.session = session;
    this.result = { state: "initializing", sampleRate: context.sampleRate, seed, bufferMs,
      underruns: 0, missingFrames: 0, interruptions: 0, worker: null };
    this.update({});
    try {
      context.onstatechange = () => this.follow(session);
      session.grace = setTimeout(() => { if (!session.ran) this.hold(session); }, GESTURE_GRACE_MS);
      // Ask within the initiating gesture but do not wait: without one the promise may
      // never settle. The processor emits silence until primed.
      this.resume();
      this.follow(session);
      device.module ??= context.audioWorklet.addModule(new URL("./audio-worklet.js", import.meta.url));
      await Promise.race([device.module, over]);
      if (this.session !== session) return;
      const node = new AudioWorkletNode(context, "conchordal-output", {
        numberOfInputs: 0, numberOfOutputs: 1, outputChannelCount: [2],
      });
      const worker = new Worker(new URL("./engine-worker.js", import.meta.url), { type: "module" });
      Object.assign(session, { node, worker });
      const channel = new MessageChannel();
      node.port.postMessage({ type: "connect", port: channel.port1 }, [channel.port1]);
      node.port.onmessage = ({ data }) => {
        if (this.session !== session) return;
        if (data.type === "primed") {
          session.primed = true;
          this.update({ state: this.phase(session), initialBufferedFrames: data.queued });
          node.port.postMessage({ type: "start" });
        } else {
          if (data.underruns > (session.underruns ?? 0) && session.initialized) worker.postMessage({ type: "grow" });
          session.underruns = data.underruns;
          session.playedFrames = data.playedFrames;
          this.release(session);
          if (this.session !== session) return;
          this.update({ ...data, bufferedMs: data.queuedFrames / context.sampleRate * 1000,
            minBufferedMs: data.minBufferedFrames === null ? null : data.minBufferedFrames / context.sampleRate * 1000 });
          if (data.type === "ended") {
            session.audioEnded = true;
            if (session.workerComplete) this.finish(session);
          }
        }
      };
      worker.onmessage = ({ data }) => {
        if (this.session !== session) return;
        if (data.type === "snapshot") {
          session.snapshots.push(data);
          this.release(session);
          return;
        }
        if (data.type === "error") { this.fail(session, data.message); return; }
        if (data.metrics) this.update({ worker: data.metrics });
        if (data.type === "initialized") {
          session.initialized = true;
          if (session.endRequested) worker.postMessage({ type: "end" });
          this.update({ initializationMs: data.initializationMs,
            hop: data.hop, targetFrames: data.targetFrames });
        }
        if (data.type === "complete") {
          session.workerComplete = true;
          if (session.audioEnded) this.finish(session);
        }
      };
      // A worker script that cannot be fetched reports no message.
      worker.onerror = (event) => { this.fail(session, event.message || "The engine worker did not load"); };
      node.onprocessorerror = () => { this.fail(session, "AudioWorklet processor failed"); };
      session.gain = context.createGain();
      node.connect(session.gain).connect(context.destination);
      worker.postMessage({ type: "init", port: channel.port2, script, config, seed,
        sampleRate: context.sampleRate, bufferMs }, [channel.port2]);
    } catch (error) { this.fail(session, String(error)); }
  }

  phase(session) {
    if (session.held) return "interrupted";
    if (session.endRequested) return "ending";
    return session.primed && session.ran ? "playing" : "initializing";
  }

  // While the device is away nothing is consumed, so the worker stops at its lookahead and
  // the performance continues from the same frame when the device runs again.
  follow(session) {
    if (this.session !== session) return;
    const { state } = session.context;
    if (state === "closed") {
      this.fail(session, "The audio device was closed");
    } else if (state === "running") {
      session.ran = true;
      session.held = false;
      clearInterval(session.retry);
      this.update({ state: this.phase(session) });
    } else if (session.ran && !session.held) {
      this.result.interruptions++;
      this.hold(session);
    }
  }

  hold(session) {
    session.held = true;
    session.retry = setInterval(() => this.resume(), RESUME_RETRY_MS);
    this.update({ state: this.phase(session) });
  }

  // Ask for the device again. Call it from a gesture where the browser requires one.
  resume() {
    Promise.resolve(this.session?.context.resume()).catch(() => {});
  }

  // The worker runs ahead of playback by the lookahead. Each snapshot waits until
  // the audio it describes reaches the output, so the display follows the sound.
  release(session, all = false) {
    const { context } = session;
    const latency = ((context.baseLatency || 0) + (context.outputLatency || 0)) * context.sampleRate;
    const heard = session.playedFrames - latency;
    while (this.session === session && session.snapshots.length && (all || session.snapshots[0].frame <= heard)) {
      try { this.onSnapshot(new Uint8Array(session.snapshots.shift().buffer)); }
      catch (error) { this.fail(session, String(error)); }
    }
  }

  requestEnd() {
    const { session } = this;
    if (!session) return;
    session.endRequested = true;
    if (session.initialized) session.worker.postMessage({ type: "end" });
    this.update({ state: this.phase(session) });
  }

  finish(session, state = "ended", error) {
    if (this.session !== session) return;
    // The final snapshot can arrive on the worker port after the worklet ends.
    if (state === "ended" && session.snapshots?.length) {
      this.release(session, true);
      if (this.session !== session) return;
    }
    this.session = null;
    clearTimeout(session.grace);
    clearInterval(session.retry);
    session.context.onstatechange = null;
    session.over?.();
    session.node?.port.postMessage({ type: "stop" });
    session.node?.disconnect();
    session.node?.port.close();
    session.gain?.disconnect();
    session.worker?.terminate();
    if (state === "error") this.close();
    // An idle device is closed, never suspended, so that no start meets a suspension.
    else if (this.device) this.idle = setTimeout(() => this.close(), IDLE_CLOSE_MS);
    this.update(error === undefined ? { state } : { state, error });
  }

  fail(session, message) {
    this.finish(session, "error", message);
  }

  // A short fade keeps the stop free of a click; the session may end on its own meanwhile.
  // Without a fade the audio device is released as well.
  async stop(fadeSec = 0) {
    const { session } = this;
    if (session && fadeSec > 0 && session.gain && !session.held) {
      const now = session.context.currentTime;
      session.gain.gain.setValueAtTime(1, now);
      session.gain.gain.linearRampToValueAtTime(0, now + fadeSec);
      await new Promise((resolve) => setTimeout(resolve, fadeSec * 1000));
      if (this.session !== session) return;
    }
    if (session) this.finish(session, "stopped");
    if (!(fadeSec > 0)) this.close();
  }
}
