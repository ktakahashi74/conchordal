import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import test from 'node:test';
import { setImmediate as settle } from 'node:timers/promises';
import { BrowserPlayer as Player } from '../../crates/conchordal-web/www/player.js';

// Load the page with controlled assets and the real player's stop/finish ordering.
let player;
const starts = [];
const listeners = {};
let resumed = 0;
export class BrowserPlayer extends Player {
  async start({ script }) {
    player = this;
    starts.push(script);
    this.session = {
      context: { currentTime: 0, close: async () => {} },
      gain: { gain: { setValueAtTime() {}, linearRampToValueAtTime() {} }, disconnect() {} },
    };
    this.result = { state: 'playing' };
    this.update({});
  }
}
Player.prototype.resume = () => { resumed++; };
export default async function init() {}
export class WebGui {
  start() {}
  set_viewport_scale() {}
  set_playback_state() {}
  set_measurement() {}
  metrics() { return '{}'; }
  reset() {}
}

test('repeat honors a switch when the old piece ends during its stop fade', async (t) => {
  const hooks = registerHooks({
    resolve(specifier, context, next) {
      if (specifier.startsWith('test-asset:')) return { shortCircuit: true, url: import.meta.url };
      return next(specifier, context);
    },
  });
  t.after(() => hooks.deregister());
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const element = (piece = 'colony') => ({
    dataset: { piece, assets: 'test-asset:' },
    getContext: () => ({ isContextLost: () => false }),
    getAttribute: () => 'false', closest: () => ({ open: false }),
    querySelector: () => ({ textContent: piece }),
    setAttribute() {}, addEventListener() {}, remove() {},
  });
  const buttons = [element(), element('entrances')];
  const elements = {};
  const getElementById = id => elements[id] ??= element();
  Object.assign(globalThis, {
    document: {
      getElementById, addEventListener(type, listener) { (listeners[type] ??= []).push(listener); },
      querySelector: selector => element(selector.includes('entrances') ? 'entrances' : 'colony'),
      querySelectorAll: selector => selector.startsWith('button.') ? buttons : [],
    },
    AudioWorkletNode: class {}, ResizeObserver: class { observe() {} },
    requestAnimationFrame() {}, addEventListener() {},
  });
  await import('../src/scripts/demo.js');
  elements['demo-send'].checked = false;
  getElementById('demo-repeat').checked = true;
  elements['demo-start'].onclick();
  await settle();
  assert.deepEqual(starts, ['colony']);
  buttons[1].onclick();
  await settle();
  await player.finish(player.session);
  t.mock.timers.tick(1);
  await settle();
  t.mock.timers.tick(100);
  await settle();
  assert.deepEqual(starts, ['colony', 'entrances']);

  await player.finish(player.session);
  t.mock.timers.tick(1);
  await settle();
  assert.deepEqual(starts, ['colony', 'entrances', 'entrances']);

  // Only a sound that the browser holds is asked for again by a press on the page.
  const press = () => { for (const listener of listeners.pointerup) listener(); };
  press();
  assert.equal(resumed, 0);
  player.update({ state: 'interrupted' });
  press();
  assert.equal(resumed, 1);
  assert.equal(starts.length, 3);

  // Start continues a performance that has sounded and begins a silent one again.
  player.update({ playedFrames: 48000 });
  elements['demo-start'].onclick();
  await settle();
  assert.equal(resumed, 2);
  assert.equal(starts.length, 3);
  player.update({ playedFrames: undefined });
  elements['demo-start'].onclick();
  await settle();
  t.mock.timers.tick(100);
  await settle();
  assert.equal(resumed, 2);
  assert.deepEqual(starts.slice(3), ['entrances']);
});

test('rolling worker timings keep their original playback window numbers', async () => {
  const { collectTimings } = await import('../src/scripts/demo-windows.js');
  const rows = [{ underruns: 3 }];
  for (const count of [119, 120, 121]) {
    const first = Math.max(0, count - 120);
    const means = Array.from({ length: count - first }, (_, i) => i + first);
    collectTimings(rows, { first, hopMeanMs: means, hopMaxMs: means.map(x => x + 1) });
    assert.equal(rows.length, count);
    assert.deepEqual(rows[0], { underruns: 3, mean: 0, max: 1 });
    assert.equal(rows[count - 1].mean, count - 1);
  }
});
