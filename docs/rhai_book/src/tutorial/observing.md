# Performance

[Quick Start](quick_start.md) explains how to write and run a minimal
scenario. This chapter describes the actual performance workflow: starting
the real-time instrument, ending a run, performing without the GUI, and then
recording or replaying what happened.

## Performing with the GUI

Start a scenario with the real-time instrument:

```bash
cargo run --release -- samples/05_generations.rhai
```

The scenario is compiled, the GUI opens, and playback begins automatically.
The script supplies the macro-timeline: `place()` introduces Populations,
Flora, and Rain, `wait()` advances script time, and `section()` or `play()`
releases every inhabitant created inside its scope. During that timeline, the
GUI's **Habitat** view shows all active inhabitants together above the
Landscape alongside the ListenerTwin while their acoustic feedback evolves in
real time.

The progress bar shows scenario time. While playback is running, the control
at its right exits the performance; closing the window or pressing Ctrl-C also
stops it. It is not a pause button, and the GUI is not a live script editor.
To change the scenario, stop the run, edit the Rhai file, and run it again.

To prepare the GUI first and begin on a cue, add `--wait-user-start`. Press
Space or click the start control when ready:

```bash
cargo run --release -- samples/05_generations.rhai --wait-user-start
```

By default the GUI remains open when the scenario finishes, allowing the
final state to be inspected. Close it with the playback control or window
close button. Add `--wait-user-exit=false` when it should close automatically
at the end.

## Performing without the GUI

`--nogui` starts immediately and exits when the scenario finishes. It still
plays through the default audio device:

```bash
cargo run --release -- samples/05_generations.rhai --nogui
```

Use `--play=false` only for a silent simulation or report-only run:

```bash
cargo run --release -- samples/05_generations.rhai --nogui --play=false --report run.jsonl
```

`--nogui` disables both wait-for-start and wait-for-exit. Offline WAV output
is a different operation provided by `conchordal-render`; the real-time
instrument itself never records audio.

## Listen, inspect, revise

A scenario specifies which Populations enter, when they enter, and the
policies that guide their behavior. It does not predetermine the exact pitches,
rhythmic synchronization, survival, or respawn outcome of a performance;
those emerge from interaction with the changing Landscape. Run the scenario,
listen to the result, inspect what happened, adjust the script, and run it
again.

`conchordal` (the instrument) never writes audio to disk, in any build
profile. A performance is designed as an ephemeral event that leaves no audio
inside the instrument after it ends.

## Replaying a performance

Every run logs its seed:

```text
scenario seed: 3821650944810716341 (replay with --seed 3821650944810716341)
```

Top-level samples start with a fresh seed each time. To repeat the random
choices for a score, pass the logged value when you run it again.

```bash
cargo run --release -- samples/05_generations.rhai --seed 3821650944810716341
```

For an offline comparison, use the same renderer build, score, configuration,
and seed. The live instrument gets its sample rate from the device. With no
explicit room, 48 kHz enables the presentation room and other rates use the
direct sound. A WAV from `conchordal-render` is a new performance.
A script-level `seed(...)` call always wins over the flag, since it runs during script evaluation and overwrites whatever seed the
run started with — reach for it only when a script itself must be
reproducible regardless of how it is invoked.

## Reports

Run with `--report`, pointing at a file to write:

```bash
cargo run --release -- samples/05_generations.rhai --report run.jsonl
```

New outputs are written directly to the requested paths. If a report, profile, or offline
WAV already exists, a successful run replaces it. On failure, the original
survives and the error identifies any retained partial output. Give each output
its own destination, separate from the score and the configuration. Use a
private directory. Replacement creates a new file and may change ownership
or access control lists in a shared directory.

`--report` works on both `conchordal` (including with `--nogui`) and
`conchordal-render` (recording JSONL telemetry alongside an offline WAV). Reports hold
measurements of the performance. The instrument never records the audio itself.

`--report-spectral-history` adds `spectral_history` records: the recent spectrum
of the habitat and presentation buses, every 0.1 seconds. They can make the
file several times larger, so request them only for an analysis that reads
them.

The file is JSON Lines — one record per line, tagged by `type`. The record
families are:

- `meta` — the effective seed, engine version, sample rate, hop size, room mode,
  and room name (`null` when off), written first.
- `scene_marker` — the start of a `section("name", || { ... })` reached during
  performance. Stopping early leaves later sections out of the report.
- `performance_end` — the end of score playback in seconds (`score_end_sec`),
  excluding the release and room tail added on shutdown. `script_failed`
  records whether the script failed, independently of what it printed.
- `spawn` / `respawn` / `death` — population turnover per voice: `spawn` and
  `respawn` carry the entry frequency (and, for `respawn`, the parent voice);
  `death` carries configured nominal endurance, energy-depletion time,
  observable `lifetime_sec` (including the envelope tail), an early-life
  consonance snapshot (`first_k_mean`), and phase-locking at death
  (`plv_at_death`).
- `onset` — per-voice onset time, strength, frequency, phase-locking, and
  scaffold context.
- `population_step` — active Population size (including `alive_count: 0` while
  awaiting replacement), mean frequency, Consonance Field score and level, and
  frequency entropy over time.
- `listener_state` — the `ListenerTwin`'s four perceptual levels
  (`stability_level`, `nearby_improvement_level`, `static_pull_level`, and
  `attention_level`), beat/subdivision/measure tracking, and analysis lag.
- `rhythm_observation` — instantaneous global Kuramoto and environment rhythm
  state. `rhythm_summary` reports onset density, inter-onset-interval
  regularity, and burstiness globally and per Population; its Kuramoto summary
  is global only. Onsets and the onset window refer to Voices. An absent
  window or undefined density is `null`. The scene row gives the full
  rhythm observation span separately (`observation_start_sec` and
  `observation_end_sec`), plus `rain_impact_count` and `flora_samples`.
  Flora samples count reports, not attacks.
- `listener_confidence_summary` — peak and late-window beat confidence.
- `dcc_pressure` — listener-derived tension pressure and the pitch-temperature
  bonus applied by DCC.
- `phonation_gate_open` — when a voice's phonation gate opens, and the
  consonance value it opened at.
- `flora` — a Flora's biomass and resource across its extent, latent peaks,
  births, and retirements.
- `rain_impact` — one Rain impact: its position in samples, frequency, level,
  and the object it strikes, if any. `rain_field` records, once a second, the
  field each Rain reads over its extent and the tuning of its objects.

The remaining records follow the models inside the instrument. Most scores
never need them:

- `habitat_sensation` — harmonicity and roughness of the mixed habitat sound,
  averaged over its sounding components (`null` when nothing is audible).
- `habituation` — mean and peak habituation, and how far it lowers the
  Consonance Field score. `habituation_scan` holds the full scans once a
  second. `onset_habituation_scan` is added when an inhabitant uses
  `rest_on_habituation()` or `respond_to_onsets()`.
- `respond` — pitch proposals that `respond_to_onsets()` brings forward for a
  Voice. `span_gap` records the rests and returns of `rest_on_habituation()`.
- `harmonic_rhythm` and `harmonic_voice` — the shared opportunities declared by
  `harmonic_rhythm(N)`, and what each participating Voice does with them.
- `participation_context` and `participation_outcome` — for `entrained()` and
  `flow()` Voices, the band energy expected around an onset and the energy then
  observed. `local_prediction_match` and `local_prediction_error` score the
  underlying forecasts, and `estimator_status` counts the predictors stopped
  by a numerical failure.
- `listener_contour` — pitch episodes and gaps heard in the presented sound,
  with how expected each step was.
- `spectral_history` — the recent spectrum of each bus at eight ages, with
  `--report-spectral-history` only.
- `hop_timing` — processing time of each hop against its time budget.

Research builds add further records for the controls they enable.

Reading the raw JSONL answers narrow questions well: "when did Population 3's
membership actually turn over?" or "what did `static_pull_level` do right after
that anchor entered?"

## Reading a report

The stream is plain JSONL, so section-level questions are one filter away
with any JSON tool. For example, every death with its lifetime and early-life
consonance:

```bash
jq -c 'select(.type == "death")
       | {time_sec, population_id, configured_endurance_sec,
          energy_depletion_sec, lifetime_sec, first_k_mean}' run.jsonl
```

Bucket those by your `scene_marker` times and "did the colony starve in
section IV, and at what consonance?" becomes a direct read. There is no
bespoke digest tool: which summaries matter depends on the piece, and a
one-off filter (or a script) shaped to the question beats a fixed report
format.

## Comparing revisions with `conchordal-atelier`

When revising a scenario across multiple seeds, the separate offline CLI
`conchordal-atelier` automates rendering, blind listening, and comparison using
`conchordal-render` (without touching the real-time instrument's air-gap):

- `identity` renders two scores across requested seeds and checks whether every
  interleaved PCM sample matches bit-for-bit (useful after refactoring a score).
- `trial` renders named variants across a seed set and summarizes WAV peaks,
  population turnover, and per-section telemetry.
- `audition --blind` plays randomized clips through `mpv` while recording a
  key; `reveal` prints the mapping, `diff` compares variant summaries, and
  `decide` logs a choice with script, config, and renderer hashes.

```bash
cargo run --release --bin conchordal-atelier -- \
    identity --seeds 1,2 before.rhai after.rhai
```

`trial` saves the exact input scores under `scores/`. Partial failures remain
in the manifest. If all renders fail the command exits unsuccessfully.
Only a variant with a successful run can be chosen. Use
`decide DIR --variant NAME --note TEXT` for a named choice. For a blind
choice use `decide DIR --audition ID --pick A --note TEXT` with the ID
printed by that audition. An earlier blind key cannot override a name.

`trial` prints one line as each run finishes and records it in the manifest.
Ctrl-C keeps the finished runs, which can already be auditioned. Repeat the
same command to render the rest and write the summary. It refuses to continue
if a score, the configuration, the renderer or the list of runs has changed.
An audition made before that must be repeated before a blind choice, because
the manifest has changed.

Trial format 2 records SHA-256 digests for the WAV and report. Both files
are checked when preparing an audition and recording a decision. Blind
auditions use independent copies, which are also checked. A decision also
checks the saved score and configuration. Run an older trial again in a new
directory before auditioning it or recording a new decision.

Auditions include each effective seed once per variant after filtering.
`diff` shows how many effective seeds overlap and flags unmatched groups.
Its columns summarize all successful, distinct seeds for each variant.
`identity` reports overrides and repeated pairs.

### Listen for the moss in *Line*

Copy `samples/demo/line-moss-response.rhai` to `line-off.rhai` and change only
the moss’s `respond_to_onsets(16)` to `respond_to_onsets(0)`. From the
repository root, render both with the same 48 kHz configuration. Listen to the
moss as the line releases at 18 seconds and enters again at 30 seconds.
Listen again at 61–73 seconds. After a trial, `audition DIR --section absence
--occurrence 2` plays the second gap. The interval ends at the next marker
or the end of score playback, whichever comes first. Use `--len` to shorten
it. To hear the tail, use `--from` with a time in seconds inside the WAV.

```bash
cargo run --release --bin conchordal-render -- samples/demo/line-moss-response.rhai --seed 21 -o line-on.wav
cargo run --release --bin conchordal-render -- line-off.rhai --seed 21 -o line-off.wav
```

## The GUI

The GUI shows the same landscape and listener-twin state live, as it runs.
Reports exist for reading *after* listening — for the moments you noticed
something but couldn't hold every number in your head at once.
