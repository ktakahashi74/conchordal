import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate as settle } from "node:timers/promises";
import { BrowserPlayer } from "./player.js";

// Browser audio as Safari behaves: resume() starts a new context only inside a gesture, and
// outside one its promise never settles, not even after close().
function browser(t) {
  const made = { contexts: [], nodes: [], workers: [], gesture: true, module: Promise.resolve() };
  class AudioContext {
    state = "suspended";
    sampleRate = 48000;
    baseLatency = 0.01;
    outputLatency = 0.01;
    currentTime = 0;
    unlocked = false;
    available = true;
    audioWorklet = { addModule: () => { this.modules = (this.modules ?? 0) + 1; return made.module; } };
    constructor() { made.contexts.push(this); }
    become(state) {
      if (this.state === state || this.state === "closed") return;
      this.state = state;
      this.onstatechange?.();
    }
    resume() {
      this.unlocked ||= made.gesture;
      if (!this.unlocked || !this.available) return new Promise(() => {});
      this.become("running");
      return Promise.resolve();
    }
    async suspend() { this.suspensions = (this.suspensions ?? 0) + 1; this.become("suspended"); }
    async close() { this.become("closed"); }
    createGain() {
      return { gain: { setValueAtTime() {}, linearRampToValueAtTime() {} }, connect() {},
        disconnect: () => { this.disconnected = (this.disconnected ?? 0) + 1; } };
    }
  }
  class AudioWorkletNode {
    sent = [];
    live = true;
    port = { postMessage: (data) => this.sent.push(data.type), close() {} };
    constructor() { made.nodes.push(this); }
    connect(gain) { return gain; }
    disconnect() { this.live = false; }
  }
  class Worker {
    sent = [];
    live = true;
    constructor() { made.workers.push(this); }
    postMessage(data) { this.sent.push(data.type); }
    terminate() { this.live = false; }
  }
  for (const [key, mock] of Object.entries({ AudioContext, AudioWorkletNode, Worker, MessageChannel: class {} })) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    t.after(() => previous ? Object.defineProperty(globalThis, key, previous) : delete globalThis[key]);
    globalThis[key] = mock;
  }
  t.mock.timers.enable({ apis: ["setTimeout", "setInterval"] });
  made.live = () => [...made.nodes, ...made.workers].filter((x) => x.live).length;
  return made;
}

function play(player) {
  const { node, worker } = player.session;
  worker.onmessage({ data: { type: "initialized", hop: 512, targetFrames: 96000 } });
  node.port.onmessage({ data: { type: "primed", queued: 96000 } });
}

function meter(player, playedFrames, type = "meter") {
  player.session.node.port.onmessage({ data: { type, playedFrames, queuedFrames: 0, underruns: 0, minBufferedFrames: 0 } });
}

async function naturalEnd(player) {
  player.session.worker.onmessage({ data: { type: "complete" } });
  meter(player, 48000, "ended");
}

test("Repeat and a piece change play on the device the first gesture started", async (t) => {
  const made = browser(t);
  const player = new BrowserPlayer();
  await player.start({ script: "" });
  play(player);
  made.gesture = false;
  await naturalEnd(player);
  assert.equal(player.result.state, "ended");
  assert.equal(made.live(), 0);

  await player.start({ script: "" });
  play(player);
  assert.equal(player.result.state, "playing");
  const stopping = player.stop(0.08);
  t.mock.timers.tick(80);
  await stopping;
  assert.equal(player.result.state, "stopped");
  assert.equal(made.live(), 0);

  // So does a start soon after a stop.
  t.mock.timers.tick(9000);
  await player.start({ script: "" });
  play(player);
  t.mock.timers.tick(60000);
  assert.equal(player.result.state, "playing");
  assert.equal(player.result.interruptions, 0);
  assert.equal(made.contexts.length, 1);
  assert.equal(made.contexts[0].modules, 1);
  assert.equal(made.contexts[0].disconnected, 2);
});

test("a start never meets a suspension of the player's own", async (t) => {
  const made = browser(t);
  for (const pause of [500, 999, 1000, 1001, 9999, 10000, 10001, 60000]) {
    const player = new BrowserPlayer();
    const first = made.contexts.length;
    await player.start({ script: "" });
    play(player);
    const stopping = player.stop(0.08);
    t.mock.timers.tick(80);
    await stopping;
    // The device stays as it is until it closes.
    t.mock.timers.tick(pause);
    assert.equal(made.contexts[first].state, pause < 10000 ? "running" : "closed");
    await player.start({ script: "" });
    play(player);
    t.mock.timers.tick(60000);
    assert.equal(player.result.state, "playing");
    assert.equal(player.result.interruptions, 0);
    assert.equal(made.contexts.length - first, pause < 10000 ? 1 : 2);
    assert.equal(made.contexts.at(-1).suspensions, undefined);
    await player.stop();
  }
  assert.equal(made.live(), 0);
  assert.ok(made.contexts.every((context) => context.state === "closed"));
});

test("a device that does not come back is replaced at the next start", async (t) => {
  const made = browser(t);
  const player = new BrowserPlayer();
  await player.start({ script: "" });
  play(player);
  made.contexts[0].available = false;
  made.contexts[0].become("suspended");
  t.mock.timers.tick(7000);
  assert.equal(player.result.state, "interrupted");

  await player.stop(0.08);
  await player.start({ script: "" });
  play(player);
  assert.equal(player.result.state, "playing");
  assert.equal(made.contexts.length, 2);
  assert.equal(made.contexts[0].state, "closed");
  await player.stop();
});

test("a device taken away holds the performance and continues it", async (t) => {
  const made = browser(t);
  for (const away of ["suspended", "interrupted"]) {
    const states = [];
    const player = new BrowserPlayer(({ state }) => { if (state !== states.at(-1)) states.push(state); });
    await player.start({ script: "" });
    play(player);
    meter(player, 24000);
    const { session } = player;
    session.context.available = false;
    session.context.become(away);
    t.mock.timers.tick(60000);
    assert.equal(player.result.state, "interrupted");
    assert.equal(player.session, session);
    session.context.available = true;
    t.mock.timers.tick(500);
    assert.equal(player.result.state, "playing");
    meter(player, 48000);
    assert.equal(player.result.playedFrames, 48000);
    assert.equal(player.result.interruptions, 1);
    player.requestEnd();
    session.context.become(away);
    assert.equal(player.result.state, "interrupted");
    player.resume();
    assert.equal(player.result.state, "ending");
    assert.deepEqual(session.node.sent, ["connect", "start"]);
    await player.stop();
    assert.deepEqual(states, ["initializing", "playing", "interrupted", "playing", "ending", "interrupted", "ending", "stopped"]);
  }
  assert.equal(made.live(), 0);
  assert.ok(made.contexts.every((context) => context.state === "closed"));
});

test("a start outside a gesture asks for one, and Stop still releases it", async (t) => {
  const made = browser(t);
  made.gesture = false;
  const player = new BrowserPlayer();
  await player.start({ script: "" });
  play(player);
  assert.equal(player.result.state, "initializing");
  t.mock.timers.tick(2000);
  assert.equal(player.result.state, "interrupted");
  assert.equal(player.result.interruptions, 0);
  made.gesture = true;
  player.resume();
  assert.equal(player.result.state, "playing");
  await player.stop();

  // Stop also frees a start that still waits for its module.
  made.module = new Promise(() => {});
  const starting = player.start({ script: "" });
  await player.stop(0.08);
  await starting;
  assert.equal(player.session, null);
  assert.equal(made.live(), 0);
});

test("failures close the device and the next start opens another", async (t) => {
  const made = browser(t);
  const player = new BrowserPlayer();
  await player.start({ script: "" });
  await made.contexts[0].close();
  assert.equal(player.result.state, "error");
  assert.match(player.result.error, /closed/);

  await player.start({ script: "" });
  made.workers.at(-1).onerror({});
  assert.equal(player.result.state, "error");
  assert.ok(player.result.error);
  assert.equal(made.contexts[1].state, "closed");

  await player.start({ script: "" });
  play(player);
  assert.equal(player.result.state, "playing");
  // Leaving the page after a stop releases the idle device too.
  const stopping = player.stop(0.08);
  t.mock.timers.tick(80);
  await stopping;
  await player.stop();
  assert.deepEqual(made.contexts.map((context) => context.state), ["closed", "closed", "closed"]);
  assert.equal(made.live(), 0);
});

test("late messages cannot finish the next performance", async (t) => {
  browser(t);
  const player = new BrowserPlayer();
  await player.start({ script: "", seed: 1 });
  const first = player.session;
  await naturalEnd(player);
  await player.start({ script: "", seed: 2 });
  play(player);
  first.worker.onerror({ message: "late" });
  first.worker.onmessage({ data: { type: "complete" } });
  player.finish(first);
  await settle();
  assert.equal(player.result.seed, 2);
  assert.equal(player.result.state, "playing");
});

test("natural end drains late snapshots once, manual stop discards them", async (t) => {
  browser(t);
  for (const order of [["snapshot","complete","ended"], ["ended","snapshot","complete"],
    ["snapshot","ended","complete"], ["ended","snapshot","stopped"]]) {
    const seen = [];
    const player = new BrowserPlayer(undefined, bytes => seen.push(bytes[0]));
    await player.start({ script: "", seed: 1 });
    const {node,worker} = player.session;
    for (const type of order) {
      if (type === "ended") node.port.onmessage({ data: { type, playedFrames: 48000, queuedFrames: 0 } });
      else if (type === "stopped") await player.stop();
      else worker.onmessage({ data: { type, buffer: Uint8Array.of(7).buffer, frame: 48000 } });
    }
    assert.deepEqual(seen, order.includes("stopped") ? [] : [7]);
    assert.equal(player.session, null);
  }
});
