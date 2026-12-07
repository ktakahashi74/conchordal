# Curated Samples

Seventeen samples live in `samples/`, numbered in the order of this book's
chapters. Read a chapter, then run the samples listed under its name with the
real-time instrument:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

The samples demonstrate capabilities and behavior; they are not musical works.
Twelve show one capability each. Five are scenes composed from several: Flora,
Rain on Glass, Three Windows, Stone and Wire, and Folded Air.

## Quick Start

Chapter: [Quick Start](../tutorial/quick_start.md).

1. **A Single Voice** (`01_a_single_voice.rhai`) — one Voice enters, holds its
   pitch, and leaves.
2. **Constellation** (`02_constellation.rhai`) — six placements: a line, peaks,
   density cloud, dissonance strain, spectral gaps, and random chance.

[Performance](../tutorial/observing.md) uses sample 7 as its running example.

## Habitat and Inhabitants

Chapters: [Habitat and Inhabitants](../concepts/inhabitants.md),
[Population](../concepts/voice_life.md), [Flora](../concepts/flora.md), and
[Rain](../concepts/rain.md).

Every sample places Populations of Voices; sample 7 shows one Population
keeping its identity while its Voices turn over. Two samples introduce the
other inhabitants.

3. **Flora** (`03_flora.rhai`) — a sounding Population shapes the terrain
   while `flora()` grows and retunes around it purely through sound.
4. **Rain on Glass** (`04_rain_on_glass.rhai`) — beatless `rain()` impacts
   sway with 1/f density while their struck resonant bars reveal an unheard
   habitat field.

## Voice and Landscape

Chapter: [Voice and Landscape](../concepts/ecological_loop.md).

5. **Gravity** (`05_gravity.rhai`) — the same root under two anchors; peaks
   respond to what is sounding rather than to a fixed scale.
6. **Settling** (`06_settling.rhai`) — scattered Voices glide toward positions
   where the field holds them: placement is not movement.
7. **Generations** (`07_generations.rhai`) — Voices live, starve, and respawn
   onto consonant peaks.

## Consonance Field

Chapter: [Consonance Field](../concepts/consonance.md). Sample 2 covers
placement into the field.

8. **Tension** (`08_tension.rhai`) — Voices settle onto consonance, heat up and
   stray with `temperature()`, then cool and resolve.
9. **Three Windows** (`09_three_windows.rhai`) — three independent strands
   re-attack on pitch adoption (`reattack_above(0)`) at different proposal
   intervals.
10. **Bells** (`10_bells.rhai`) — modal struck bodies; the final bell lets the
    live field pick its own partials.

## Rhythm

Chapter: [Rhythm](../concepts/rhythm.md). Samples 11–13 set the three timing
verbs side by side; samples 14 and 15 turn opportunities into notes, held lines,
and rests.

11. **Heartbeat** (`11_heartbeat.rhai`) — `metric()`: an explicit
    synchronization demonstration driven by a dedicated downbeat carrier.
12. **Murmuration** (`12_murmuration.rhai`) — `entrained()`: a flock without a
    conductor; each Voice keeps its own pace and adapts toward the recurrences
    it hears.
13. **Flow** (`13_flow.rhai`) — `flow()`: non-metric renewal drifting across
    the field.
14. **Stone and Wire** (`14_stone_and_wire.rhai`) — two `metric()` Populations
    turn while a crossing sustained strand weaves across them.
15. **Folded Air** (`15_folded_air.rhai`) — a companion rests and returns,
    switching live between `reattack_above()`, `glide()`, and `gate_snap()`.

## Timeline and Structure

Chapter: [Timeline and Structure](../concepts/timeline.md).

16. **Autumn Cycle** (`16_autumn_cycle.rhai`) — a directed harmonic arc that
    turns and returns home. `play()` repeats one gesture over eight roots
    written in the script; the field places the upper Voices of each step.
17. **Emergence and Resolution** (`17_emergence_and_resolution.rhai`) — a
    colony heats up and settles, driving the shared meter purely from its own
    onsets with no beat carrier.

## Chapters without a numbered sample

- [Routing and the Listener Twin](../concepts/routing.md): samples 4, 6–13,
  and 17 hold a terrain anchor with `send(habitat_bus)`. In sample 5 the
  sounding anchor is itself the subject.
- [Musical Memory and Form](../concepts/memory_and_form.md):
  `harmonic_rhythm()` appears in `samples/demo/colony.rhai`.
- [Timeline and Structure](../concepts/timeline.md): `room()` and `ramp()`
  appear in the pieces in `samples/demo/`. No script under `samples/` uses
  `parallel()`, `site()`, or `endless()`; the examples in that chapter are
  compiled by the test suite.

## Demo pieces and research assays

`samples/demo/` holds the four pieces performed on the website's demo page:
Colony, Line, Rain, and Weave. They are compositions and use controls the
numbered samples leave out: measured rooms, Flora that rests and answers
onsets, Rain that leans toward the heard beat, and replacements paced by
`harmonic_rhythm()`. `samples/research/` holds pinned comparison assays outside
the path.

The 17 numbered samples and the demo pieces omit `seed(...)` so each
performance unfolds freshly (replay any kept run with `--seed`). Sample 11 is
the only numbered sample with a dedicated beat carrier, because
synchronization is its subject.

## Offline rendering

The `conchordal` instrument never writes audio to disk — performances are
ephemeral by design. For offline WAV rendering use the separate
`conchordal-render` binary, which shares the core engine.
