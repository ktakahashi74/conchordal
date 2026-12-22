# Quick Start

Run a scenario script with the real-time instrument (release mode is
recommended for real-time DSP):

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

## Minimal Sound

```rhai
place(sine().amp(0.08).sustain(), at(440.0));
wait(2.0);
```

`place(population_spec, placement)` creates a `Population` immediately at the
current script time. The returned handle can update or release that living
population while the piece runs.

## Basic Objects

- **PopulationSpecs** describe founder voices and population policy. Start one
  with `sine()`, `harmonic()`, `modal()`, `saw()`, `square()`, or `noise()`.
- **Placements** decide where inhabitants enter: field targets `consonance()`,
  `dissonance()`, `edge()`, and `gap()` (cloud by default, `.peak()` for the
  extremum), plus `random()`, `at()`, and `line()`.
- **Populations** are the stable handles returned by `place()`. Their founder
  voices begin at placement; live methods update the running voices.
- **Flora** and **Rain** (`flora()`, `rain()`) add spectral growth and impact
  textures that share the same acoustic habitat.
- **Sections** (`section()`, `play()`) scope placed inhabitants and release
  them automatically when the block returns.

A `Population` is one handle for all of its voices. A placement with
`.count(6)` creates six founder voices under that handle; if voices later die
and respawn, the `Population` stays the same while its members and generations
turn over. See [Population — Voices with Identity](../concepts/voice_life.md).

```rhai
let population_spec = harmonic()
    .amp(0.08)
    .sustain()
    .brightness(0.35);

section("plain entry", || {
    place(population_spec, line(220.0, 440.0).count(3));
    wait(4.0);
});
```

## Placing Into the Field

`consonance(root_hz).peak()` places voices at high Consonance Field positions
around a root. Because the field is computed from live habitat sound, an anchor
changes where those peaks appear.

```rhai
let anchor = harmonic()
    .amp(0.06)
    .sustain()
    .anchor();

let voice = harmonic()
    .amp(0.04)
    .sustain();

section("field placement", || {
    place(anchor, at(110.0));
    wait(1.0);

    place(voice, consonance(110.0).peak().range(1.0, 4.0).count(6).spacing(0.9));
    wait(6.0);
});
```

See [Consonance Field — A Terrain for Evaluating Pitch](../concepts/consonance.md)
for how voices enter, move, survive, and respawn inside the field.

## Live Patching

Configure initial-only properties (body, timing, lifecycle, and respawn) on a
`PopulationSpec` before calling `place()`. The returned `Population` exposes
only live updates (such as `amp()`, `temperature()`, `glide()`,
`reattack_above()`, `gate_snap()`) and `release()`. The
[API Reference](../reference/api.md) marks each method as initial-only or
live-patchable.

```rhai
let spec = harmonic().amp(0.04).sustain().seek_consonance();
let population = place(
    spec,
    consonance(220.0).peak().count(3)
);
population.amp(0.02); // live update at the current script time
population.glide(0.8);
wait(3.0);
release(population);
```

## A Complete Miniature

```rhai
seed(7);

let anchor = harmonic()
    .amp(0.05)
    .sustain();

let colony = harmonic()
    .amp(0.035)
    .sustain()
    .seek_consonance()
    .glide(0.4)
    .avoid_neighbors(0.6);

section("emergence", || {
    place(anchor, at(110.0));
    wait(2.0);

    place(colony, consonance(90.0, 900.0).count(8).spacing(0.8));
    wait(8.0);
});
```

## Checking a script before playing

```bash
cargo run --release -- samples/01_a_single_voice.rhai --compile-only
```

`--compile-only` evaluates the script and validates every placement, option,
and conflict without starting audio or the GUI. Warnings show the source
position and explain any ignored option. They also name the value used in place
of a number outside a word's range. Invalid enum names, conflicting same-axis
choices, and NaN or infinite numbers stop evaluation with an error. A valid
finite score using `site()` also prints its source location and identifies
`conchordal-render` as the host that can run it.

## Where to go next

- [Editor Setup (LSP)](editor_setup.md) — completion, hover documentation, and
  diagnostics in your editor.
- [Performance](observing.md) — running with or without the GUI, replaying with
  `--seed`, inspecting JSONL reports, and comparing variants.
- [Habitat and Inhabitants — Sound-Coupled Ecology](../concepts/inhabitants.md)
  — what defines an inhabitant and how the three built-in inhabitants differ in
  what persists with identity:
  - [Population — Voices with Identity](../concepts/voice_life.md) — discrete
    living Voices with pitch, energy, and generations.
  - [Flora — Growth over a Band](../concepts/flora.md) — continuous spectral
    density growing across a frequency extent.
  - [Rain — Impacts and What They Strike](../concepts/rain.md) — stochastic
    modal impacts and the resonant objects they strike.
- [Voice and Landscape — Sound–Environment Feedback](../concepts/ecological_loop.md)
  — the audio-to-terrain feedback loop.
- [Consonance Field — A Terrain for Evaluating Pitch](../concepts/consonance.md)
  — field placement, pitch movement, and modal timbre.
- [Rhythm — Opportunities, Actions, and Rest](../concepts/rhythm.md) — timing
  intentions, articulation, rest, and the shared acoustic meter.
- [Musical Memory and Form](../concepts/memory_and_form.md) — sequence memory,
  tonal context, harmonic rhythm, expressive endings, and listener profiles.
- [Routing and the Listener Twin](../concepts/routing.md) — habitat vs
  presentation buses and optional DCC feedback.
- [Timeline and Structure](../concepts/timeline.md) — scopes, ramps, rooms,
  spatial sites, and endless performances.
- [Curated Samples](../reference/samples.md) — the 18-sample listening path.
