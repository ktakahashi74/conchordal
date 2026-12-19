import assert from "node:assert/strict";
import test from "node:test";
import { BrowserPlayer } from "./player.js";

test("late device close cannot finish the next performance", async () => {
  for (const reason of ["ended", "error", "stopped"]) {
    const states = [];
    const player = new BrowserPlayer(({state}) => states.push(state));
    const closed = Promise.withResolvers();
    const first = player.session = {context: {close: () => closed.promise}};
    const pending = reason === "ended" ? player.finish(first)
      : reason === "error" ? player.fail(first, "old failure") : player.stop();
    assert.equal(player.session, null);
    const next = player.session = {context: {close: async () => {}}};
    player.result = {state: "playing", seed: 2};
    closed.resolve();
    await pending;
    assert.deepEqual(player.result, {state: "playing", seed: 2});
    await player.finish(next);
    await player.finish(next);
    assert.deepEqual(states, ["ended"]);
  }
});

test("natural end drains late snapshots once, manual stop discards them", async (t) => {
  const mocks = {
    AudioContext: class {
      sampleRate = 48000;
      baseLatency = 0.01;
      outputLatency = 0.01;
      audioWorklet = { addModule() {} };
      resume() {}
      close() {}
      createGain() { return { connect() {} }; }
    },
    AudioWorkletNode: class {
      port = { postMessage() {}, close() {} };
      connect(gain) { return gain; }
      disconnect() {}
    },
    Worker: class { postMessage() {} terminate() {} },
    MessageChannel: class {},
  };
  for (const [key, mock] of Object.entries(mocks)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, key);
    t.after(() => previous ? Object.defineProperty(globalThis, key, previous) : delete globalThis[key]);
    globalThis[key] = mock;
  }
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
    await Promise.resolve();
    assert.deepEqual(seen, order.includes("stopped") ? [] : [7]);
    assert.equal(player.session, null);
  }
});
