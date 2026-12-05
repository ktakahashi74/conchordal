# Curated Samples

Eighteen samples live in `samples/`, split into two groups. Samples 1–12
introduce the instrument's capabilities one at a time; samples 13–18 combine
those capabilities into longer scenes. Run any of them with the real-time
instrument:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

## Capability demonstrations (1–12)

1. **A Single Voice** (`01_a_single_voice.rhai`) — one Voice enters, holds its
   pitch, and leaves.
2. **Constellation** (`02_constellation.rhai`) — six placements: a line, peaks,
   density cloud, dissonance strain, spectral gaps, and random chance.
3. **Gravity** (`03_gravity.rhai`) — the same root under two anchors; peaks
   respond to what is sounding rather than to a fixed scale.
4. **Tension** (`04_tension.rhai`) — Voices settle onto consonance, heat up and
   stray with `temperature()`, then cool and resolve.
5. **Settling** (`05_settling.rhai`) — scattered Voices glide toward positions
   where the field holds them.
6. **Bells** (`06_bells.rhai`) — modal struck bodies; the final bell lets the
   live field pick its own partials.
7. **Heartbeat** (`07_heartbeat.rhai`) — an explicit synchronization
   demonstration driven by a dedicated downbeat carrier.
8. **Murmuration** (`08_murmuration.rhai`) — a flock without a conductor: each
   Voice keeps its own `intrinsic_rate()` and adapts via `entrained()`.
9. **Rain** (`09_rain.rhai`) — non-metric `flow()` renewal drifting across the
   field.
10. **Generations** (`10_generations.rhai`) — Voices live, starve, and respawn
    onto consonant peaks.
11. **Autumn Cycle** (`11_autumn_cycle.rhai`) — a directed harmonic arc that
    turns and returns home.
12. **Emergence and Resolution** (`12_emergence_and_resolution.rhai`) — a
    colony heats up and settles, driving the shared meter purely from its own
    onsets with no beat carrier.

## Composed scenes (13–18)

13. **Three Windows** (`13_three_windows.rhai`) — three independent strands
    re-attack on pitch adoption (`reattack_above(0)`) at different proposal
    intervals.
14. **Stone and Wire** (`14_stone_and_wire.rhai`) — two `metric()` Populations
    turn while a crossing sustained strand weaves across them.
15. **Folded Air** (`15_folded_air.rhai`) — a companion rests and returns,
    switching live between `reattack_above()`, `glide()`, and `gate_snap()`.
16. **Open Court** (`16_open_court.rhai`) — a denser metrical crowd fills the
    court around two independent sustained paths.
17. **Flora** (`17_flora.rhai`) — a sounding Population shapes the terrain
    while `flora()` grows and retunes around it purely through sound.
18. **Rain on Glass** (`18_rain_on_glass.rhai`) — beatless `rain()` impacts
    sway with 1/f density while their struck resonant bars reveal an unheard
    habitat field.

## Reading and running

Samples 1–6 walk the consonance terrain (placement, gravity, tension,
movement, and modal timbre). Samples 7–9 introduce the three timing verbs
(`metric()`, `entrained()`, `flow()`). Sample 10 closes the ecological loop
into survival and respawn; 11–12 combine multiple layers. Samples 13–18 combine
sustained articulation, rests, Flora, and Rain.

All 18 top-level samples omit `seed(...)` so each performance unfolds freshly
(replay any kept run with `--seed`). Larger showcase scenes live in
`samples/demo/`, and pinned comparison assays live in `samples/research/`.

## Offline rendering

The `conchordal` instrument never writes audio to disk — performances are
ephemeral by design. For offline WAV rendering use the separate
`conchordal-render` binary, which shares the core engine.
