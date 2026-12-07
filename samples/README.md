# Samples

Seventeen samples, numbered in the order of the chapters of the
[Conchordal Script Reference](https://www.conchordal.org/docs/rhai/). Read a
chapter, then run the samples listed under its name:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
```

The headings below are the chapter titles. Each one also names the sections of
the [technical note](https://www.conchordal.org/technote/) that describe the
same mechanism. The samples demonstrate capabilities and behavior; they are not
musical works. Twelve show one capability each. Five are scenes composed from
several: Flora, Rain on Glass, Three Windows, Stone and Wire and Folded Air.

```text
samples/
  01 … 17       the path, in chapter order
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
sample 7 with and without the GUI, replays it, and reads its report.

## Habitat and Inhabitants

Chapters: [Habitat and Inhabitants](../docs/rhai_book/src/concepts/inhabitants.md),
[Population](../docs/rhai_book/src/concepts/voice_life.md),
[Flora](../docs/rhai_book/src/concepts/flora.md),
[Rain](../docs/rhai_book/src/concepts/rain.md).
Technical note: §5.1, §5.6, §5.7.

Every sample places Populations of Voices; sample 7 shows one Population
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

5. **Gravity** (`05_gravity.rhai`) — the same root under two suns; the peaks
   listen to what is sounding. One placement, two anchor spectra
   (`brightness()`): from sound to terrain.
6. **Settling** (`06_settling.rhai`) — scattered voices glide to where the
   field can hold them. `random()` entry, then `seek_consonance()`: placement
   is not movement.
7. **Generations** (`07_generations.rhai`) — voices live, starve, and are
   reborn where harmony can hold them. `endurance()`, `recovery()`,
   `consonance_viability()`, `respawn_consonance()`, `respawn_capacity()`.

## Consonance Field

Chapter: [Consonance Field](../docs/rhai_book/src/concepts/consonance.md).
Technical note: §3.2–§3.4, §5.1.1, §5.3.

Sample 2 covers placement into the field.

8. **Tension** (`08_tension.rhai`) — the voices settle onto consonance, grow
   restless and stray, then cool and settle again. `seek_consonance()` with a
   live `temperature()`.
9. **Three Windows** (`09_three_windows.rhai`) — three lines attack on pitch
   adoption and leave by their own doors. `reattack_above(0)` at three
   `proposal_interval()` values; each line chooses its pitch from the field
   without its own sound (`leave_self_out()`).
10. **Bells** (`10_bells.rhai`) — struck bodies; the last bell lets the field
    choose its partials. `modal()`, `modal_table()`, `stiff_string_modes()`,
    `landscape_density_modes()`.

## Rhythm

Chapter: [Rhythm](../docs/rhai_book/src/concepts/rhythm.md).
Technical note: §4, §5.4.

Samples 11–13 set the three timing verbs side by side. Samples 14 and 15
turn opportunities into notes, held lines, and rests.

11. **Heartbeat** (`11_heartbeat.rhai`) — `metric()`: a dedicated downbeat
    Voice supports an explicit synchronization demonstration.
    `rhythm_role()`, `microtiming()`.
12. **Murmuration** (`12_murmuration.rhai`) — `entrained()`: a flock without a
    conductor; each voice keeps its own pace and leans toward the recurrences
    it hears, and no shared beat is targeted. `entrainment()`.
13. **Flow** (`13_flow.rhai`) — `flow()`: time without a beat, falling along
    the field.
14. **Stone and Wire** (`14_stone_and_wire.rhai`) — two metrical voices turn
    while an independent line crosses. Finite `metric().cycles(1)` notes with
    `rhythm_role()` and `measure_accent()`, against a held line that
    re-attacks on pitch adoption.
15. **Folded Air** (`15_folded_air.rhai`) — a companion rests and returns,
    changing articulation across sections. `cycles()` with `rest()`,
    `articulation_persistence()`, and a live switch between `glide()`,
    `gate_snap()` and `reattack_above()`.

## Timeline and Structure

Chapter: [Timeline and Structure](../docs/rhai_book/src/concepts/timeline.md).
Technical note: §6.3.

16. **Autumn Cycle** (`16_autumn_cycle.rhai`) — a directed harmony; the season
    turns and comes home. One gesture repeated with `play()`. The eight roots
    are written in the script; the field places the three upper Voices of each
    step.
17. **Emergence and Resolution** (`17_emergence_and_resolution.rhai`) — a
    colony heats up and settles, with rhythmic input from its own onsets and no
    dedicated beat carrier. One section whose form is a sequence of live
    updates: `temperature()`, `freq()`, `amp()`, `glide()`.

## Chapters without a numbered sample

- [Routing and the Listener Twin](../docs/rhai_book/src/concepts/routing.md):
  samples 4, 6–13 and 17 hold a terrain anchor with `send(habitat_bus)`, sensed
  by the ecology and absent from the presented sound. In *Gravity* the
  sounding drone is itself the subject.
- [Musical Memory and Form](../docs/rhai_book/src/concepts/memory_and_form.md):
  `harmonic_rhythm()` appears in `demo/colony.rhai`. The other controls of the
  chapter need a `--features research` build.
- [Timeline and Structure](../docs/rhai_book/src/concepts/timeline.md):
  `room()` and `ramp()` appear in the pieces in `demo/`. No script under
  `samples/` uses `parallel()`, `site()` or `endless()`; the chapter's own
  examples are compiled by the test suite.

## `demo/`

The four pieces performed on the [demo page](https://www.conchordal.org/demo/):
*Colony*, *Line*, *Rain* and *Weave*. They are compositions, and they use
controls the numbered samples leave out: measured rooms, Flora that rests and
answers onsets, Rain that leans toward the heard beat, and replacements paced
by `harmonic_rhythm()`. `demo/pieces.json` states for each piece what the score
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
