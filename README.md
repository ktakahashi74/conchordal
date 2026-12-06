# Conchordal

**A psychoacoustic instrument for generative composition**

> **v0.6.0 Alpha** — December 2026.
> Alpha release: listen live in your browser or script the engine locally.
> Features are still evolving and scripting APIs may change before beta.

[Listen live in your browser](https://www.conchordal.org/demo/), read the
[paper](https://doi.org/10.48550/arXiv.2603.25637), explore the
[technical note](https://www.conchordal.org/technote/), or start with the
[Rhai scripting guide](https://www.conchordal.org/docs/rhai/).

![Conchordal Interface](assets/screenshot1.png)

## Concept: Emergence over Composition

Conchordal is a computational ecosystem where sound is treated as living
material.

It does not rely on equal temperament or a metronomic grid. Instead, autonomous
**Voices** inhabit a continuous perceptual **Landscape** derived from the sound
they collectively produce. Scenario scripts place Voices as persistent
**Populations**; all Populations sharing the runtime terrain form the
**Community**.

Harmony emerges as Voices reshape and respond to a Consonance Field built from
sensory roughness and harmonicity. Rhythm emerges as their onset oscillators
couple to a shared meter driven by the Community itself. When lifecycle and
viability policies are enabled, perceptual fit also affects energy, death, and
respawn. The artist shapes the conditions and the arc; the exact pitches,
timing, and turnover emerge during performance.

## The Architecture

The generative core has three interacting layers. A separate listener-side loop
observes the sound presented to the audience.

### 1. The Landscape (The Cognitive Environment)

The Landscape represents auditory structure in frequency and time:

* **Consonance Field (Pitch):** A causal auditory filterbank reassigns
  habitat sound into a compressed Log2-frequency density. Dedicated kernels compute:
    * **Roughness (R):** sensory dissonance from interference within critical bands.
    * **Harmonicity (H):** periodicity and virtual-pitch template matching.
    * **Consonance (C):** an evaluation field derived from roughness and harmonicity.

* **Emergent Meter (Time):** Instead of a fixed filterbank or imposed clock,
  a forced limit-cycle oscillator listens to the Community's own onsets, learns
  a shared beat, and reports confidence through phase locking. Each Voice chooses its
  relationship to heard timing:
    * **Metric:** strong attraction to the shared beat.
    * **Entrained:** participation adapts to heard recurrence.
    * **Flow:** weakly coupled, clustered renewal timing without a beat grid.

  The Director shapes where a pulse can form through soft priors such as
  `meter_stability` and `temporal_basin`; it does not schedule the beat.

### 2. The Community (The Collective)

Sound is not a singular event but a mass phenomenon. The runtime **Community**
aggregates every placed **Population** that shares the Landscape, handling the
density, diversity, and collective spectral footprint that feeds back into the
environment. A Population keeps its identity while its living members and
generations change.

Alongside Populations, **Flora** grows, consumes resources and dies across the
spectral terrain, synthesizing tonal lanes and residual bands. **Rain** produces
Poisson impacts with 1/f fluctuations and excites resonant objects. All three
interact through habitat sound and the shared auditory model.

### 3. The Voice (The Agent)

The atomic unit of the system. Each **Voice** is an autonomous entity:
* **Perception–action coupling:** It reads the effective Consonance Field and
  couples its onset phase to the shared emergent meter.
* **Metabolism:** Configured lifecycle policies can make articulation consume
  energy and consonance replenish it.
* **Autonomy:** Configured pitch, rhythm, phonation, and respawn policies act
  locally without a central note sequencer.

### 4. Presentation and the Listener

Every Voice can feed two independent buses. The **habitat bus** drives auditory
analysis and the Landscape; the **presentation bus** is what the audience,
offline renderer, and ListenerTwin receive. Both are enabled by default, while
scripts may route a Voice to either side deliberately.

An **acoustic room** can add stereo reflections to the presentation bus alone
(`presentation`, the default at 48 kHz) or also to the habitat bus, so the ecology
hears the room too (`both`).
Other sample rates default to dry sound; `room("off")` explicitly disables the room.

The **ListenerTwin** estimates stability, resolvability, tension, attention,
and meter from the presented sound only. Optional Direct Cognitive Coupling
(DCC) can feed a bounded listener-derived exploration pressure back into pitch
behavior. It is report/UI-only by default (`coupling_strength = 0.0`).

## The Role of the Artist: Scenarios as Macro-Structure

While the *micro-structure* (harmony, rhythm, articulation) emerges autonomously, the **macro-structure** (the timeline and narrative arc) is crafted by the artist.

Using **Rhai** scripts, the creator acts not as a composer of notes, but as a
**Director of Ecosystems**. Through a scenario file, you define:

* **Phases:** sectional progression with `section`, `play`, `parallel`, and `wait`.
* **Interventions:** placing or releasing Populations and live-patching controls
  such as search `temperature`.
* **Terrain:** placement strategies, routing, `meter_stability`, and
  `temporal_basin` shape where harmony and pulse can form.
* **Constraints:** bodies, registers, lifecycles, and respawn policies define
  the space in which the system evolves.

This allows for the creation of structured "works" where the overall form is deliberate, but the momentary details are emergent.

## Technical Stack

* The core instrument, DSP, ALife runtime, and GUI are written in **Rust**.
* CI covers **Linux, macOS, and Windows**.
* A multi-threaded runtime isolates the audio callback with an SPSC ring buffer
  and uses channels for rendering, analysis, UI, and reporting handoffs.
* **Causal auditory filterbank** with hop statistics, frequency reassignment and
  critical-band loudness compression; its linear power projection supplies
  spectral history and resource power for Flora and sites.
* **ALife engine** with configurable energy metabolism, lifecycle, respawn,
  local pitch search, and phase synchronization to a shared beat estimator driven
  by radiated sound. Onset clocks blend intrinsic and heard rates according to
  beat confidence and correct their wrapped phase error.
* Scenario scripting via an embedded **Rhai** interpreter for dynamic control.
* Real-time psychoacoustic and ListenerTwin visualization via `egui`.

## Getting Started

### Installation & Run

Install a current stable Rust toolchain. On Ubuntu, also install the native
dependencies used by CI:

```bash
sudo apt-get install libasound2-dev libpipewire-0.3-dev libclang-dev \
    libudev-dev libwayland-dev libxkbcommon-dev libfontconfig1-dev pkg-config
```

Linux builds enable CPAL's native PipeWire backend. CPAL uses ALSA when
PipeWire is unavailable.

Then run a sample scenario in release mode (recommended for real-time DSP):

```bash
git clone https://github.com/ktakahashi74/conchordal.git
cd conchordal
cargo run --release -- samples/12_emergence_and_resolution.rhai
```

The alpha ships with eighteen ordered samples under `samples/`, in two groups.
Samples 1–12 introduce instrument capabilities one at a time; 13–18 are
longer scenes composed by combining those capabilities:

```bash
cargo run --release -- samples/01_a_single_voice.rhai
cargo run --release -- samples/07_heartbeat.rhai
cargo run --release -- samples/12_emergence_and_resolution.rhai
```

See [`samples/README.md`](samples/README.md) for both groups. Samples 1–12
are API and behavior demonstrations, not musical works. Samples 13–18 are
first composed scenes kept in the same directory; a fuller set of
compositions arrives with the beta.
`samples/research/` holds comparison assays outside the path.

### Scenario scripting example

Create a scenario using Rhai scripts as follows and save it as `sample.rhai`.

```rhai
let soft = sine()
    .amp(0.08)
    .sustain();

place(soft, line(220.0, 440.0).count(3));
wait(2.0);
```

Then run the script with:

```bash
cargo run --release -- sample.rhai
```

### Testing and other commands

Before submitting code changes, run:

```bash
cargo fmt --all -- --check
cargo clippy -- -D warnings
cargo test
```

The following command generates plot images under `target/plots/` for visual
kernel checks.

```bash
cargo test --features plotcheck plot_
```

### Running options

See the complete current CLI surface with:

```bash
cargo run --release -- --help
```

Common operations:

* Config file: `--config config.toml`
* Headless playback: `--nogui`
* Silent simulation: `--play=false`
* Evaluate and validate the script without GUI or audio: `--compile-only`
* Write a JSONL runtime report: `--report run.jsonl`
* Replay a logged run: `--seed <SEED>`
* Start on a performance cue: `--wait-user-start`
* Keep the window open after playback: `--wait-user-exit`
* Exit when the scenario ends: `--wait-user-exit=false`

Meter input configuration is documented in the [rhythm guide](docs/rhai_book/src/concepts/rhythm.md#research-controls).

`[audio].output_gain_db` sets playback and offline WAV gain. An explicit value
overrides the room-mode default. The engine adds the scene's `output_gain()` in
dB and applies the combined gain immediately before the output limiter, including
when `limiter = "none"`. The ecology, modeled listener and JSONL bus records
receive the original bus levels. GUI peaks, level meters and the waveform include
the output gain.

Without a room declaration, a 48 kHz performance uses `presentation` (other
rates play dry). With the room off or dry, the default is **+4.0 dB**. At 0 dB, 54 full dry
renders of the 18 top-level samples with seeds 21, 22 and 23 gave a maximum
limiter input peak of 0.6136277318000793 (`14_stone_and_wire.rhai`, seed 22),
giving 4.066421943023734 dB before rounding.

In York Minster's `presentation`, a score without sites places every source 12 m
from the audience. The default output gain is **-5.0 dB** for `presentation` and for
`both` with sites. At 0 dB, 54 full presentation renders of the 18 top-level
samples with seeds 21, 22 and 23 gave a maximum limiter input peak of
1.679440975189209 across both channels (`17_flora.rhai`, seed 22).
The calibrations take the greatest 0.5 dB step at or below
`20 * log10(0.98 / max_peak)`, using the default peak limiter ceiling of 0.98.
The 12 m result before rounding was -4.678773385040718 dB.

In `both`, a score without sites retains the York measurement-distance balance
at 23.5 m and its **-10.5 dB** default from the original wet calibration.

These are York Minster values. The other rooms (`room(mode, kind)` or
`[room].kind`) were calibrated by the same procedure in `presentation` on
2026-12-01: **-0.5 dB** for `maes_howe` (maximum peak 1.0191162), **-6.5 dB** for
`st_andrews_lyddington` (1.9562916) and **-11.0 dB** for `r1_reactor_hall`
(3.2897434), each from `14_stone_and_wire.rhai`. `both` uses the same value for
these rooms. The York control in the same run gave 1.3240182 (-2.6 dB before
rounding); its adopted default stays -5.0 dB.
Other scripts, seeds and gain settings can engage the limiter.

The configured and combined gains must each yield a finite, positive `f32`
amplitude multiplier. This setting adds 0 dB to the scene gain in every room mode.

```toml
[audio]
output_gain_db = 0.0
```

For example, run headless while recording a report:

```bash
cargo run --release -- sample.rhai --nogui --report run.jsonl
```

Compile-only checking:

```bash
cargo run --release -- sample.rhai --compile-only
```

Setting log levels with `RUST_LOG`:

```bash
RUST_LOG=debug cargo run --release -- sample.rhai
```

Log levels are `error`, `warn`, `info`, `debug`, and `trace`.

### Offline WAV rendering

The `conchordal` instrument never writes audio to disk. Render a kept scenario
with the separate `conchordal-render` binary:

```bash
cargo run --release --bin conchordal-render -- \
    samples/12_emergence_and_resolution.rhai -o performance.wav --seed <SEED>
```

The renderer shares the core engine but is not the real-time instrument.

For multi-seed variant trials, blind auditioning, and bit-exact WAV identity checks across revisions, use `conchordal-atelier` (`trial`, `audition`, `reveal`, `diff`, `identity`, `decide`):

```bash
cargo run --release --bin conchordal-atelier -- \
    identity --seeds 1,2 before.rhai after.rhai
```

## Timeline & Roadmap

- **circa 1994** — Core concept conceived
- **Aug 25, 2025** — Project started
- **Dec 25, 2025** — Source & web release (pre-alpha)
- **Mar 2026** — v0.3.0 pre-alpha paper release
- **Aug 2026** — v0.4.0 Alpha for the [ALIFE 2026 oral presentation](https://2026.alife.org/wp-content/uploads/sites/2/2026/08/ALIFE2026-Program-Semifinal-2026-08-10-Rev5-1.pdf#page=8): emergent-meter rhythm/harmony ecology, ListenerTwin, and a tiered scripting API
- **Oct 2026** — v0.5.0 Alpha: sustained articulation, adaptive meter, unified self-exclusion, and runtime/API hardening
- **Dec 2026** — v0.6.0 Alpha: browser instrument, causal auditory front end, Flora on temporal DCC, acoustic room, and evidence-labeled listener models ← *current*
- **2026–2027** — Beta with first compositions

## Contributing

Start with the [documentation guide](docs/README.md) for scenario authoring,
implementation notes, and development operations. See the [changelog](CHANGELOG.md)
for changes since the latest release.

## License

Distributed under the terms of both the MIT license and the Apache License (Version 2.0).

## Citation

For research use, see [`CITATION.cff`](CITATION.cff). The preferred citation is
the accompanying paper, “Conchordal: Emergent Harmony via Direct Cognitive
Coupling in a Psychoacoustic Landscape”
([arXiv:2603.25637](https://doi.org/10.48550/arXiv.2603.25637)).

## Author

Created by Koichi Takahashi <contact@conchordal.org>
