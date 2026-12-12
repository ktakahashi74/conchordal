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
