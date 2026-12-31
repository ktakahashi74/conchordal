# Curated Samples

Eleven samples live in `samples/`, numbered in the order of this book's
chapters. Read a chapter, then run the samples listed under its name with the
real-time instrument:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

The samples demonstrate capabilities and behavior; they are not musical works.
Nine show one capability each. Two are scenes composed from several: Flora and
Rain on Glass.

## Quick Start

Chapter: [Quick Start](../tutorial/quick_start.md).

1. **A Single Voice** (`01_a_single_voice.rhai`) — one Voice enters, holds its
   pitch, and leaves.
2. **Constellation** (`02_constellation.rhai`) — six placements: a line, peaks,
   density cloud, dissonance strain, spectral gaps, and random chance.

[Performance](../tutorial/observing.md) uses sample 5 as its running example.

## Habitat and Inhabitants

Chapters: [Habitat and Inhabitants](../concepts/inhabitants.md),
[Population](../concepts/voice_life.md), [Flora](../concepts/flora.md), and
[Rain](../concepts/rain.md).

Every sample places Populations of Voices; sample 5 shows one Population
keeping its identity while its Voices turn over. Two samples introduce the
other inhabitants.

3. **Flora** (`03_flora.rhai`) — a sounding Population shapes the terrain
   while `flora()` grows and retunes around it purely through sound.
4. **Rain on Glass** (`04_rain_on_glass.rhai`) — beatless `rain()` impacts
   sway with 1/f density while their struck resonant bars reveal an unheard
   habitat field.

## Voice and Landscape

Chapter: [Voice and Landscape](../concepts/ecological_loop.md).

5. **Generations** (`05_generations.rhai`) — Voices live, starve, and respawn
   onto consonant peaks.

## Consonance Field

Chapter: [Consonance Field](../concepts/consonance.md). Sample 2 covers
placement into the field.

6. **Tension** (`06_tension.rhai`) — Voices settle onto consonance, heat up and
   stray with `temperature()`, then cool and resolve.

## Rhythm

Chapter: [Rhythm](../concepts/rhythm.md). Samples 7–9 set the three timing
verbs side by side.

7. **Heartbeat** (`07_heartbeat.rhai`) — `metric()`: an explicit
   synchronization demonstration driven by a dedicated downbeat carrier.
8. **Murmuration** (`08_murmuration.rhai`) — `entrained()`: a flock without a
   conductor; each Voice keeps its own pace and adapts toward the recurrences
   it hears.
9. **Flow** (`09_flow.rhai`) — `flow()`: non-metric renewal drifting across
   the field.

## Timeline and Structure

Chapter: [Timeline and Structure](../concepts/timeline.md).

10. **Autumn Cycle** (`10_autumn_cycle.rhai`) — a directed harmonic arc that
    turns and returns home. `play()` repeats one gesture over eight roots
    written in the script; the field places the upper Voices of each step.
11. **Emergence and Resolution** (`11_emergence_and_resolution.rhai`) — a
    colony heats up and settles, driving the shared meter purely from its own
    onsets with no beat carrier.

## Chapters without a numbered sample

- [Routing and the Listener Twin](../concepts/routing.md): samples 4–9 and 11
  hold a terrain anchor with `send(habitat_bus)`.
- [Musical Memory and Form](../concepts/memory_and_form.md):
  `harmonic_rhythm()` appears in `samples/demo/colony.rhai`.
- [Timeline and Structure](../concepts/timeline.md): `room()` and `ramp()`
  appear in the pieces in `samples/demo/`. No script under `samples/` uses
  `parallel()`, `site()`, or `endless()`; the examples in that chapter are
  compiled by the test suite.

## Demo pieces and research assays

`samples/demo/` holds the four pieces performed on the website's demo page:
Entrances, Colony, Line, and Rain. They are compositions and use controls the
numbered samples leave out: measured rooms, Flora that rests and answers
onsets, Rain that leans toward the heard beat, replacements paced by
`harmonic_rhythm()`, and Voices of different speeds that share one time with
`follow_rhythm()` and gather their pitch changes with a moving body
(`move_along()`, `gather_moves()`). `samples/research/` holds pinned comparison assays outside
the path.

The 11 numbered samples and the demo pieces omit `seed(...)` so each
performance unfolds freshly (replay any kept run with `--seed`). Sample 7 is
the only numbered sample with a dedicated beat carrier, because
synchronization is its subject.

## Offline rendering

The `conchordal` instrument never writes audio to disk — performances are
ephemeral by design. For offline WAV rendering use the separate
`conchordal-render` binary, which shares the core engine.
