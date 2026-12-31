# Samples

Eleven samples, numbered in the order of the chapters of the
[Conchordal Script Reference](https://www.conchordal.org/docs/rhai/). Read a
chapter, then run the samples listed under its name:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

The headings below are the chapter titles. Each one also names the sections of
the [technical note](https://www.conchordal.org/technote/) that describe the
same mechanism. The samples demonstrate capabilities and behavior; they are not
musical works. Nine show one capability each. Two are scenes composed from
several: Flora and Rain on Glass.

```text
samples/
  01 … 11       the path, in chapter order
  demo/         the four pieces performed on the website's demo page
  research/     pinned comparison assays, outside the path
```

## Quick Start

Chapter: [Quick Start](../docs/rhai_book/src/tutorial/quick_start.md).

1. **A Single Voice** (`01_a_single_voice.rhai`) — one voice appears, holds
   its breath, and leaves. `place()`, `wait()`, `release()`, `section()`.
2. **Constellation** (`02_constellation.rhai`) — six ways to enter a field: a
   line, the peaks, the density, the strain, the gaps, and chance. `line()`,
   `consonance().peak()`, `consonance()`, `dissonance()`, `gap()`, `random()`.

The [Performance](../docs/rhai_book/src/tutorial/observing.md) chapter runs
sample 5 with and without the GUI, replays it, and reads its report.

## Habitat and Inhabitants

Chapters: [Habitat and Inhabitants](../docs/rhai_book/src/concepts/inhabitants.md),
[Population](../docs/rhai_book/src/concepts/voice_life.md),
[Flora](../docs/rhai_book/src/concepts/flora.md),
[Rain](../docs/rhai_book/src/concepts/rain.md).
Technical note: §5.1, §5.6, §5.7.

Every sample places Populations of Voices; sample 5 shows one Population
keeping its identity while its Voices turn over. Two samples introduce the
other inhabitants.

3. **Flora** (`03_flora.rhai`) — a spectral mass grows around a sounding
   Population and follows its retune through sound. `flora()`, `fade()`; only
   the Population is retuned.
4. **Rain on Glass** (`04_rain_on_glass.rhai`) — impacts sway in density; the
   bars they strike drift toward an unheard field and follow it when it turns.
   `rain()`, `rate()`, `sway()`, `objects()`; the field is sent to
   `habitat_bus` only.

## Voice and Landscape

Chapter: [Voice and Landscape](../docs/rhai_book/src/concepts/ecological_loop.md).
Technical note: §3, §5.2.

5. **Generations** (`05_generations.rhai`) — voices live, starve, and are
   reborn where harmony can hold them. `endurance()`, `recovery()`,
   `consonance_viability()`, `respawn_consonance()`, `respawn_capacity()`.

## Consonance Field

Chapter: [Consonance Field](../docs/rhai_book/src/concepts/consonance.md).
Technical note: §3.2–§3.4, §5.1.1, §5.3.

Sample 2 covers placement into the field.

6. **Tension** (`06_tension.rhai`) — the voices settle onto consonance, grow
   restless and stray, then cool and settle again. `seek_consonance()` with a
   live `temperature()`.

## Rhythm

Chapter: [Rhythm](../docs/rhai_book/src/concepts/rhythm.md).
Technical note: §4, §5.4.

Samples 7–9 set the three timing verbs side by side.

7. **Heartbeat** (`07_heartbeat.rhai`) — `metric()`: a dedicated downbeat
   Voice supports an explicit synchronization demonstration.
   `rhythm_role()`, `microtiming()`, `listen_first()`.
8. **Murmuration** (`08_murmuration.rhai`) — `entrained()`: a flock without a
   conductor; each voice keeps its own pace and leans toward the recurrences
   it hears, and no shared beat is targeted. `entrainment()`.
9. **Flow** (`09_flow.rhai`) — `flow()`: time without a beat, falling along
   the field.

## Timeline and Structure

Chapter: [Timeline and Structure](../docs/rhai_book/src/concepts/timeline.md).
Technical note: §6.3.

10. **Autumn Cycle** (`10_autumn_cycle.rhai`) — a directed harmony; the season
    turns and comes home. One gesture repeated with `play()`. The eight roots
    are written in the script; the field places the three upper Voices of each
    step.
11. **Emergence and Resolution** (`11_emergence_and_resolution.rhai`) — a
    colony heats up and settles, with rhythmic input from its own onsets and no
    dedicated beat carrier. One section whose form is a sequence of live
    updates: `temperature()`, `freq()`, `amp()`, `glide()`.

## Chapters without a numbered sample

- [Routing and the Listener Twin](../docs/rhai_book/src/concepts/routing.md):
  samples 4–9 and 11 hold a terrain anchor with `send(habitat_bus)`, sensed
  by the ecology and absent from the presented sound.
- [Musical Memory and Form](../docs/rhai_book/src/concepts/memory_and_form.md):
  `harmonic_rhythm()` appears in `demo/colony.rhai`. The other controls of the
  chapter need a `--features research` build.
- [Timeline and Structure](../docs/rhai_book/src/concepts/timeline.md):
  `room()` and `ramp()` appear in the pieces in `demo/`. No script under
  `samples/` uses `parallel()`, `site()` or `endless()`; the chapter's own
  examples are compiled by the test suite.

## `demo/`

The four pieces performed on the [demo page](https://www.conchordal.org/demo/):
*Entrances*, *Colony*, *Line* and *Rain*. They are compositions, and they use
controls the numbered samples leave out: measured rooms, Flora that rests and
answers onsets, Rain that leans toward the heard beat, replacements paced by
`harmonic_rhythm()`, and Voices of different speeds that share one time with
`follow_rhythm()` and gather their pitch changes with a moving body
(`move_along()`, `gather_moves()`). `demo/pieces.json` states for each piece what the score
specifies and what the performance generates.

## Running

All scripts under `samples/` are compile-checked by the test suite, so they
match the current API. Check one without playing it:

```bash
cargo run --release -- samples/01_a_single_voice.rhai --compile-only
```

The numbered samples and the demo pieces do not call `seed()`: each run starts
from a fresh scenario seed, and `--seed` replays a kept one. *Heartbeat* is the
only numbered sample with a dedicated beat carrier, because synchronization is
its subject.

The `conchordal` instrument never writes audio to disk. For offline WAV
rendering use the separate `conchordal-render` binary, which shares the core
engine but is not the instrument.

## `research/`

Comparison assays with fixed seeds. They study the instrument rather than play
it, and are not part of the path; see [`research/README.md`](research/README.md).
