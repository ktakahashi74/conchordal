# Engineering Reference

Start with the [current architecture](../architecture-current.md) for the system
overview and [repository guidelines](../../AGENTS.md) for rules that apply to
every task. Consult the contracts and validation details below when changing the
corresponding subsystem.

## Module Map

- Source lives in `src/` with focused modules:
  - `core/` (Psychoacoustic DSP primitives):
    - `log2space.rs`: Log-frequency coordinate system (octave-based).
    - `auditory_frontend.rs` / `auditory_statistics.rs`: Causal complex filterbank,
      hop boxcars, reassigned power, critical-band compression and S6 density. The
      physical power scan (`linear_power_scan`) places each channel's hop energy at its
      instantaneous frequency, split linearly between the two nearest bins, and divides
      by the bank's coverage at that frequency, so a sine of amplitude A sums to A²/2.
      It serves Flora resources, temporal taps and spectral history. The NSGT
      that used to provide this scan was removed on 2026-12-05.
    - `harmonicity_kernel.rs`: Virtual pitch/root detection via harmonic templates.
    - `roughness_kernel.rs`: Sensory dissonance calculation via interference kernels.
    - `phase.rs`: Phase wrap/diff utilities (shared across rhythm + kernels).
    - `landscape.rs`: Real-time integration of Roughness and Harmonicity.
    - `attack_listener.rs`: Attacks confirmed in a mix, without source labels, from the
      loudness gained in 32 critical bands. The one habitat listener feeds the meter,
      `temporal_expectation.rs` and, from the first Voice that uses `follow_rhythm()`,
      `attack_rhythm.rs`. `ListenerTwin` runs another on the presentation bus. Do not
      derive onsets from the three `DorsalStream` energies: their ripple is not an attack.
      Give every new reader of the habitat beat the state after `BeatLead`
      (`runtime/phases.rs`), so that beat and players do not chase each other.
      With `listen_first()`, a metric Voice reads the last confirmed attack and
      the led beat at the same hop boundary. This adjusts phase only. The clock
      keeps the basin's starting rate and withholds gates while still.
      `AttackRhythm` keeps one listening body for each `move_along()` value in
      use and moves it on once per hop (`move_bodies`). The first body rehears up
      to 20 seconds of habitat attacks. A further value takes over from the body
      that has listened longest. A value unused for 20 seconds is dropped. Voices
      read the body and keep only their part, their turns and their draws. Only
      the habitat ear reserves the 335-entry deque of recent attacks. Move it to
      `AttackRhythm` when the first follower arrives and pop before pushing
      at capacity. Never pass another Voice's clock or phase.
      Before the first onset, keep the exact arrival across hop boundaries
      and deferred turns. A stopped part permits the ordinary private clock
      only after a first turn. Discard a pending private plan if motion
      returns before it fires. The first onset ends the entry rule. The
      per-Voice body report remains opt-in and research-only.
    - `body_meter.rs`: A body of parts from slow to fast that moves with the heard
      attacks (Candidate). Parts take levels a ratio of two or three apart, and the
      felt movement lies mostly in the heaviest moving part. Voices with
      `move_along()` read one that follows the shared attacks and their sizes (new loudness, not a share)
      (`attack_rhythm.rs`, `temporal_participation.rs`). The listener of the research build observes with another.
    - `attack_rhythm.rs`: Resonators graded in rate and the landscape of coming attack
      times. The worker lends it to the Voices for one hop and takes it back before
      listening again.
    - `fft.rs`: Symmetric Blackman-Harris window construction.
    - `stream/potentials.rs`: Shared harmonicity and roughness scratch for streaming,
      synchronous body analysis, and exact leave-self-out evaluation.
    - `stream/loo.rs`: actual habitat PCM self-removal and per-source analysis histories.
      A source sends an opaque `OwnerKey` (namespace, id, generation) and an
      `ObservationRequest` (`hr`, `onset_history`, `resource_power`, `density_mass`,
      `level`, `tonal_context`); `core` compares keys whole and never interprets the
      namespace. An observer reserves onset history at birth if the source can use
      it. Live self-exclusion controls consumption and clears pending responses
      when disabled. Tonal context is refreshed every hop. One `Observer::new` enables resource power on the
      pre-birth stream before taking the H/R copy. `EcologyViews::observations` holds every
      published `Observation` (optional `Perception`, power, mass and level scans) and
      `observation(owner)` uses binary search over the published keys.
    - `erb.rs`: Equivalent Rectangular Bandwidth scales.
  - `audio/` (Real-time I/O):
    - `output.rs`: cpal stream management (ringbuffer producer).
    - `limiter.rs`: Output peak limiter, soft clipping, and interval meters.
    - `writer.rs`: Disk recording (WAV).
  - `synth/` (Synthesis engine):
    - Modal resonator bank and mode-table primitives (Hz/sec domain).
  - `ui/` (Egui views and plots):
    - `windows.rs` and `plots.rs` only. The frame types the worker publishes live in
      `src/viewdata.rs`, not here.
  - `life/` (Voices and behaviors):
    - Voice/Community models, temporal cores, fields, and phonation.
    - `flora.rs`: spectral biomass dynamics, ERB cells, lanes, and sound atoms.
    - `owner.rs`: the Voice (0), Flora (1) and Rain (2) observation namespaces. Voice and
      Flora equal the `harmonic_relations::Source::kind` values that enter dedicated
      draws, so they must not change.
    - `placed.rs`: `PlacedSource`, the runtime contract shared by placed non-Voice
      sources (owner, site, observation request, own habitat PCM, render, scenario-end
      release, tail, finish, onset history, Habitat projection). Storage stays concrete
      (`Community::flora`, `Community::rain`); `Community::placed`/`placed_mut`/
      `render_inputs` always visit Flora before Rain, which fixes the f32 habitat sum.
      Per-kind advance, rhythm, preview and reports stay outside the trait.
    - `time/`: shared temporal primitives, including `MeterObservation` (the habitat
      meter heard from audio) and `ramp::LinearRamp` (gain ramps of `ceil(seconds * fs)`
      samples in closed form, matching the room reservation's non-Voice fade bound).
    - `community.rs` holds the hop-path core; the `community/` submodules split out
      action dispatch (`actions.rs`), spawn-frequency choice (`frequency.rs`),
      respawn/inheritance (`respawn.rs`), and metric-phase reporting (`social.rs`).
    - `voice.rs` owns the `#[path]` submodules `voice_life.rs`,
      `pitch_controller.rs`, `pitch_core.rs`, `sound_body.rs` (files stay flat
      under `src/life/`).
    - `phonation_engine.rs` owns the flat `#[path]` modules `phonation_clock.rs`,
      `phonation_rules.rs`, and `phonation_timing.rs`. `temporal_participation.rs`
      selects acoustic opportunities and `voice_actuator.rs` applies them.
      `rhythm_follower.rs` is one Voice's use of the rhythm heard by all.
      `voice_life.rs` owns metabolism, and `DroneSway` is a render Author rule.
  - `scripting/` (Rhai engine, API registration, generated docs):
    - `spec.rs`: PopulationSpec builders and resolution.
    - `placement.rs`: Placement builders and routing values.
    - `context.rs`: Script context, handles, and positioned diagnostics.
    - `engine.rs`: Registration; `tests/`: spec, placement, and context suites.
  - `runtime/` (thread wiring, worker loop, scenario execution):
    - `wiring.rs`: `wire_runtime(WiringOptions)`, the single wiring path shared by
      `init_runtime` (GUI/headless) and `run_render` (offline), plus run/join entrypoints.
    - `worker.rs`: `WorkerConfig` / `WorkerChannels` / `WorkerState`, `worker_loop`,
      `process_hop`, and finalization. One hop delegates to the modules below.
    - `analysis_sync.rs`: `wait_for_analysis`, `apply_landscape_updates`,
      `wait_for_listener`, merge, and ecology/listener habituation.
    - `phases.rs`: `advance_population`, `emit_hop_reports`, `render_and_route_audio`,
      `drive_habitat_meter`, and body/temporal routing.
    - `ui_frame.rs`: UI frame construction and `send_runtime_ui_frame`. It fills the
      `HabitatFrame`: Voices and placed sources grouped by inhabitant namespace and
      Rhai placement call site (runtime id without an origin), with stable site colours
      and per-point runtime ids. Voice weight is energy; sounding comes from the
      renderer's live tones. Header floats are made finite.
    - `monitor.rs`: `AudioMonitor` and `log_guard_meter`. With `--telemetry`, one line
      per stats interval: `telemetry [rss_bytes=…] [heap_live_bytes=…] hop_mean_us=…
      hop_max_us=… slow_hops=… underrun_frames=… rebuilds=… voices=… populations=…
      flora=… rain=… births=… deaths=… [watermark_margin_min_sec=…]`. `births`/`deaths`
      are interval differences of `Community::lifecycle_totals`; the UI receives the totals.
    - `scenario_load.rs`: Script compilation, validation, and compile-only diagnostics.
    - `step.rs`: `StepEngine` for the browser (feature `web`): one call runs the
      worker hop, ecology analysis and listener analysis in order on one thread.
      While presentation PCM is bit-identical to habitat PCM, listener analysis
      reuses the field's perception; on the first differing hop it adopts the
      field's pre-hop front end and continues alone.
      The step writes raw interleaved presentation PCM to a single in-memory
      slot. The host applies `output_gain()` and the Limiter. Snapshot requests
      read the current state after analysis, independently of PCM delivery.
      Endless scores and background-thread analyses are rejected.
  - `temporal_cognition/` (declared by `temporal_cognition.rs`): ordered auditory
    evidence, grouping, body observation, arrival, proposals, and opt-in T2 integration.
  - `listener_twin/` (listener-side model).
  - `scenario.rs` + `scenario/control.rs` / `scenario/lifecycle.rs`: scenario IR,
    voice control config, lifecycle config.
  - `viewdata.rs`: worker -> UI snapshot contract (`UiFrame` and friends). It is
    deliberately outside `ui/` so `runtime/` has no dependency on `ui/`.
    `viewdata_web.rs` projects a `UiFrame` to the display-only snapshot that the
    web GUI decodes (`gui/src/frame.rs`: a JSON header, binary float arrays, and
    frequency axes only when they change, kept by a per-session encoder/decoder).
    The wire version is 6. `HabitatFrame` and its parts are defined once in
    `gui/src/frame.rs` and re-exported here; its habituated level and band values
    travel in the binary part. The GUI draws the Habitat panel from these primitives
    (bands anchored to ground or canopy, points, legend) without branching on
    inhabitant kind.
  - `clock.rs` / `handoff.rs`: wall-clock `Instant` (`web_time` on wasm) and the
    directly owned handoff buffers that replace channels on the web path.
  - `config.rs` / `dcc_coupler.rs`: TOML config, DCC coupling.
  - `cli.rs`: Instrument CLI arguments.
  - `runtime_profile.rs`: Hop timing, run profiles, and `profile-alloc` instrumentation.
  - `bin/`: `render.rs` (`conchordal-render`), `atelier.rs` + `atelier/` (`conchordal-atelier`), and `gen_rhai_defs.rs`.
- Entrypoints: `src/main.rs` (instrument) and `src/app.rs` (GUI and shutdown
  ownership); engine/thread wiring lives in `wire_runtime` (`src/runtime/wiring.rs`).
- Features: `native` (default) brings the GUI, cpal, CLI and WAV writer. The browser
  engine builds with `--no-default-features --features web` and has no threads,
  file system or audio I/O.
- Browser version: `crates/conchordal-web/` holds the wasm-bindgen host, Web Worker,
  AudioWorklet and measurement page (`build.sh`, `README.md`). `gui/` is the egui
  web GUI; it shares `src/ui/` drawing with the native GUI.
- `web/` (Astro site sources; build with `npm ci && npm run build` in `web/`) lives at the repository root, not under `src/`.
- Samples: execution-test scripts live under `tests/scripts/`. Compile-only samples stay under `samples/`.
  The live demo's pieces and their `pieces.json` live in `samples/demo/` (unseeded);
  the demo page is built by `web/scripts/build-demo.mjs` (see `web/scripts/README.md`).

## DSP Allocation Budget

Prefer `f32`. Minimize allocations in `worker_loop` and the
cpal callback. Reuse scratch or pre-allocated ringbuffers. Audit the actual call path;
the following is a conditional budget, not an exact allocation census.

### Runtime, Routing, and Publication

- **Finite score**: Compilation transfers the completed scenario once. The score
  end precedes any automatic release tail and is rounded up to the hop boundary.
- **Incremental score**: Endless scripts own their Engine and action builders on a
  dedicated thread. The producer allocates the score outbox on first publication.
  It accounts for action count and heap capacity. Popped items stay charged until
  dispatch consumes them. The worker does not allocate score queues or copy
  action payloads. It returns credit and frees
  consumed items. Runtime action effects, LOO registration and UI/report snapshots
  retain their separate allocation costs.
- `render_and_route_audio` (`src/runtime/phases.rs`) creates two `Arc<[f32]>`
  chunks for the presentation and habitat buses, shared with WAV/listener/analysis
  channels as needed. Wet WAV and StepEngine handoffs also own an interleaved
  chunk. The device reads the renderer’s prepared stereo scratch via its ring.
  When a scenario has self-exclusion consumers, `process_hop`
  also transfers one recycled packet of per-Voice habitat PCM. Capture storage is
  allocated at birth and returned by the analysis worker; steady-state capture
  has no per-Voice allocation. Recycling backpressure counts toward worker time.
  In strict W/W the renderer owns a pre-scanned pool of room streams. Each
  (kind, ID, generation) with a reader advances once per render hop, including
  rests and release. SourcePcm.habitat and the self-sound external reader use
  the same wet contribution, while the body window keeps dry PCM. A Rain
  contributes only its drops to its own stream. Birth and reuse allocate no
  room history. The strict reservation includes overlapping placements and
  retiring generations through their last reader. A proved fixed-gate
  deadline bounds the number of overlapping respawn cohorts. Unknown deadlines
  use the full finite score. A shortage stops the worker or step engine
  before the affected hop reaches PCM, reports, analysis or UI. Packet recycling and analysis gaps do not advance or reset
  the room. A clock jump resets every bus and invalidates own histories.
  D/W reserves P and R. W/W adds H and the reserved own streams. Hop timing
  counts these buses in reserved, active and peak. R is presentation-only.
  ListenerTwin, presentation spectra, the rhythm meter and DCC read left P.
  The L/R display measures both output channels after gain and before the
  limiter. Mono duplicates the peak. The output peak is the larger of the two.
  On normal wet shutdown, keep Ending through dry release and the last wet
  bus's exclusive FIR end. The hop covering that end is the final output;
  a bus with no input adds no wait. Compare finite scores before the
  dispatched Finish tick and measure release and room tails separately.
- `apply_landscape_updates` (`src/runtime/analysis_sync.rs`) allocates the observed
  field `Arc` for `GeneratorModel::observe_consonance_field_level` only when gate prediction
  is collected and analysis or valuation has changed with an available frame.
- `drive_and_apply_habituation` (`src/runtime/analysis_sync.rs`) advances the default
  `channel_p` drive in place from the S6 density: no root projection and no
  steady-state drive/projection storage. `channel_q` likewise, plus one extra
  channel-state scan allocated at construction. Only `drive = "root_projection"`
  obtains an owned harmonicity projection from `potential_h_from_log2_spectrum`: per
  hop on the ecology path, and per received listener frame in
  `observe_listener_analysis_results` (the default GUI has both paths). Habituation
  is enabled by default; explicitly disabling it skips all of this.
- ListenerTwin groups bin masses into local-maximum components with cached mass,
  component-mass and ascent-owner buffers. Its presentation-only E0 predictor owns
  256 completed acoustic windows and preallocated support/history scratch. Initial
  observation and frequency-space changes may allocate; ordinary observations,
  successor retrieval, completion, eviction, reference censoring and gap reuse storage.
  Dominant-peak search runs only inside `prediction_enabled`. Retrieval and the
  sequential marginal share the frozen audible/silent reference support. The
  Copy snapshot freezes q (coverage backoff to that marginal) for surprise and
  arrival; p_known and coverage separately describe conditional entropy. Prediction does not feed generation; the existing DCC path
  reads only `static_pull_level` (formerly `tension_level`).
- `build_runtime_ui_frame` (`src/runtime/ui_frame.rs`) clones the Landscape and
  builds spectrum, Voice, phase, and temporal/body snapshots. `send_runtime_ui_frame`
  rate-limits ordinary GUI frames with `UI_MIN_INTERVAL`; terminal delivery retains
  one pending snapshot for retry. GUI frames also own the presentation-meter and
  auditory-salience hop batch since the last successful delivery. A reused,
  30-second-bounded worker buffer retains undelivered hops; only frame construction
  copies the batch. Headless and offline render pass `ui_tx = None`
  and construct neither initial nor runtime UI frames.
  GUI wiring also publishes mixed-habitat harmonic support at zero valuation
  weights in every scene. Its two analysis buffers reuse storage; UI-retained
  snapshots can require owned publication copies. Display-only support does not
  enable LOO support scans or the harmonic temporal-relations worker. When the
  scene can never activate support weights or history, analysis stores only the
  projection inputs; `build_runtime_ui_frame` finishes the projection on an owned
  copy for delivered frames only.
- Reporting allocates only when enabled, across `emit_hop_reports`, participation
  context/decision collection in `advance_population`, prediction/body/outcome paths
  in `render_and_route_audio` and `drive_habitat_meter` (`src/runtime/phases.rs`),
  listener contour/hop timing in `process_hop`, and `finish_run`
  (`src/runtime/worker.rs`). Do not treat `emit_hop_reports` as the whole report cost.
- `merge_latest_analysis_results` (`src/runtime/analysis_sync.rs`) clones frequency
  spaces only on Log2Space reconfiguration. `idle_silence` (`src/runtime/worker.rs`)
  is allocated before the loop. The old analysis-lag warning allocation is gone;
  `AudioMonitor` (`src/runtime/monitor.rs`) aggregates slow-hop warnings at stats cadence.

### Voice, Community, and Flora Scratch

The `life` layer has its own conditional allocations. The prediction scan in
`TerrainPredictor::predict_consonance_field_level_at` (`src/life/generator_model.rs`)
builds a Vec/Arc when extrapolating two observations; `cache_pred_next_gate` reuses
the gate result until invalidated. Native runs without a UI skip this diagnostic
prediction. `Community::advance_substep_sequential_current`
(`src/life/community.rs`) computes rotating indices directly, without an order Vec.
`Community::respawn_on_new_deaths` (`src/life/community/respawn.rs`) returns before
Vec/BTreeMap construction if no new death exists. `dying_ids` in
`Community::apply_background_turnover` allocates only when a death is selected.
Preserve reused `Community` buffers (`advance_scratch`, `gate_open_scratch`,
`dead_id_scratch`), pitch proposal scratch (`src/life/pitch_core.rs`), and
`PhonationEngine` buffers (`scratch_candidates`, `scratch_merged`, `scratch_grid`
in `src/life/phonation_engine.rs`). Clear and refill them. A listening body
(`BodyMeter`, `src/core/body_meter.rs`) allocates once, when the first Voice with its
`move_along()` value enters. Hearing an attack, fitting the levels and advancing do not allocate.

Flora's own advance/render/capture has zero steady-state allocations, including lane births and retirements; placement, reconfiguration, and reporting may allocate.
Flora capture allocates one hop buffer at placement and one recycled packet entry
at first capture; existing storage is reused through fade and retirement. Flora
power and H/R/level publication owns scans and allocates. Reports include resource/consumption
scans and lane state at seconds and lifecycle changes; their allocations are
outside the renderer contract.

### Analysis and Self-Exclusion

The power scan is enabled once at wiring: on the mixed bus for spectral history,
its temporal observation tap or mixed-bus Flora resources; on the presentation
bus only for spectral history or its tap. The GUI no longer requests it. Spectral
history exists only for a report run with `--report-spectral-history`, its sole
reader. Without a consumer the projection is
skipped; gap publication still waits the same sample-counted window
(`[analysis].nfft`). Voice observers skip it.

The analysis worker (`src/core/analysis_worker.rs`) is a separate thread. Streaming
and synchronous analysis share front-end/potential scratch; `AnalysisStream::process`
(`src/core/stream/analysis.rs`) returns a borrowed Landscape. The worker clones only
at publication (every Ordered frame or the last Latest frame), attaching a spectral
history snapshot when a report asked for one. This still allocates; the former
per-hop count is obsolete.

A scenario reserves observers for populations with pitch/environment self-exclusion,
including a later enabling patch. The renderer captures those Voices by ID and
generation from birth. Each analysis observer subtracts actual own habitat PCM
before the auditory front end, using a clone of the mixed stream's pre-birth
history. The default remains full H/R self-exclusion. Population
`tail_roughness_aversion(w)` is an initial/live Author rule, default 0, finite
[0,1]. Only with positive w and `leave_self_out(true)`, a candidate that actually
replaces a held Tone with Off/On reads a separate field with external H and
`R_w = (1-w)*R_external + w*R_mixed` from the same observation and grid, using
the existing a/b/c/d and sigmoid. Zero bypasses this view; one retains the
accepted VR-1 view, including existing tails and the outgoing Tone in R.
Invalid weights warn and use sanitize01; positive w without self-exclusion
has no effect and warns once per Population. Candidate classification follows
Lock, the existing rearticulate-above boundary, projected target and onset
eligibility, including shared harmonic opportunities. Holds, Glide, GateSnap,
deferred participation without a proposal-triggered On, missing observations,
environment recovery and Flora retain their existing contracts. Shared LOO
snapshots are never overwritten. This is an author rule, not a future-tail
predictor; its score scratch is allocated on first use and reused thereafter.
Both histories reset on gaps. For a finite score, the runtime collects the
IDs of Populations that will need self-exclusion at any point. It checks that
plan on placement, so a later switch to self-exclusion has history from birth.
Only registered Populations contribute to observer work on each hop.
Processing uses reused scratch; publication owns per-Voice H/R and
score scans and therefore allocates. Each habitat-routed Flora with
`leave_self_out(true)` (the default) also evaluates H/R through an auditory observer cloned from the mixed pre-birth history.
The same observer projects its resource power from its own filterbank, so H/R and
resources read the same subtracted PCM and no separate resource analysis runs.
Presentation-only Flora and `leave_self_out(false)` Flora use mixed C/H and
keep only their power observer; the latter still excludes own PCM from resources.
Observer storage is allocated at birth, processing reuses scratch, and publication
owns H/R/score/level and power scans. Flora retains consumed growth/seed scans
in placement-allocated buffers for reports and missing-observation holds.

A habitat-routed Rain with `leave_drops_out(true)` captures only its impacts'
actual habitat PCM (its objects stay in the field) in a placement-allocated hop
buffer and one recycled packet entry at first capture. Its H/R observer is built
at birth like a Voice observer; publication owns its H/R, score and mass scans.
Rain advance, strikes (including `objects_follow_drops` retuning) and rendering
allocate nothing in steady state; its `rain_field`/`rain_impact` reports allocate
only while reports are enabled. Rain `follow_meter(focus)` (Author rule,
Experimental, default 0, live) reads the shared habitat meter, reserved from run
start for any positive placement or patch; each detected level's confidence gives
`kappa = focus * A1^-1(c)` (cap 512) and weights the impact rate by
`exp(sum kappa (cos phi - 1))`, normalised to mean 1 over the slowest level's
cycle, so impacts move in time but are not added. Zero leaves the rate and every
impact bit-identical; the weight is allocation-free and draws no random numbers. `OwnerKey`
namespaces separate Voice, Flora and Rain identities. Voice observer clones skip the power projection and disable the
mixed stream's resource tracker because they consume only H/R. The auditory filterbank, hop
boxcars and ERB-context scratch allocate at construction and reuse storage.
Body skip advances filters and hop statistics; selected updates apply S4–S6 once.
Flora power publication requires full-window coverage; gaps hold timestamped
consumption and geometry changes discard it. Allocation
census with `profile-alloc` (`L1_ANALYSIS_ALLOC=1`, power and history enabled, 48 kHz, hop 512,
window 16384, 892 bins, Ordered, one hop per batch) measured 19 allocations / 64928 bytes
without LOO and 23 / 75840 with one Voice LOO observer, the same before and after the
NSGT removal (2026-12-05). Its first packet used 78 / 358200 (88 / 711584 before),
including observer construction and test-only assay storage. A separate
64-hop test measured zero allocations / zero bytes for the selected auditory
front end, including body skip and intermittent updates.
These counts exclude input PCM ownership and UI cloning. Births and
gap/reconfiguration resets are outside the steady-state processing claim.

Self-exclusion observers run sequentially on one analysis thread, so sustained
analysis cost above the hop budget makes the audio worker wait and can interrupt
output; cost estimates must include retiring Voice and Flora observers.
Habitat-routed Flora adds one H/R evaluation per hop to its existing power cost
only with `leave_self_out(true)`; `false` has no H/R observer cost.
Voice and Flora H/R observers already use the same `voice_observer()` factory:
the power projection is disabled and the resource tracker is removed from that clone.
A Flora H/R observer that also needs resource power projects it from its own bank;
a Flora power-only observer (`PowerObserver`) runs a copy of the bank and the
projection without H/R statistics. H/R processing borrows the
Landscape; snapshots own scans, and Flora level revaluation runs on the worker.
Whole-analysis elapsed time includes the mixed stream, other observers,
publication and scheduler delays; differences between scenarios or revisions
are not a direct measurement of one H/R observer. The ignored
`flora_observer_pcm_acquisition` and `flora_voice_observer_cost` tests capture
actual single-Flora habitat PCM and replay identical subtraction and pre-birth
history through both observers, with stage timings and H/R equality checks.
The shared density-normalization floor applies to general analysis as well as LOO,
independently of Flora placement or self-exclusion consumers.

While an observer's input has equalled the stream's input bit for bit since birth
(its own PCM silent so far) and the stream computes every part the observer requests,
the observer keeps no bank, H or R and reads the stream's analysis. Before the first
hop that differs, and before a gap, a reset or the stream dropping attack history the
observer still needs, it clones the stream's state and continues alone; it never
shares again. Its publication is bit-identical to a self-analyzing observer
(`silent_observers_share_the_stream_bit_for_bit`).

Use `--features profile-alloc` when measuring or asserting allocations; without it,
allocation counts are unavailable. Runtime measurements live in `runtime_profile.rs`.
CI selects these tests by name (`alloc`, `reuse`), so give a new allocation test one of those words.

### SIMD Implementation and Native Build Baseline

- **SIMD**: Explicit SIMD uses `fearless_simd`: select the level once per call
  (`dispatch!(Level::new(), ...)` or a `Level::as_*` token) and run generic
  `#[inline(always)]` kernels. Values that reach the ecology must be bit-identical on
  every SIMD level of a native build (SSE2 to AVX-512, NEON): no `mul_add`, and any
  cross-lane reduction uses a fixed logical width and order. The browser (wasm) build
  runs the same source but need not match native bit for bit: its RNG type and math
  rounding differ (author decision 2026-11-06, ledger §9.3.130). Known native
  exception: rustfft (also inside realfft) picks AVX, SSE or scalar per CPU, and FFT
  results can differ in their low bits between them. Flora resource power, which
  differed this way through the NSGT, no longer uses an FFT (2026-12-05); other FFT
  users have not been checked across levels, and this is open. Test that every level
  returns the same bits, and test the result against a scalar reference
  (`core::roughness_kernel` row sums) or an f64 one (`core::auditory_frontend` lanes and
  the critical-band power of `core::auditory_statistics`). A kernel may run only on the
  levels where it is faster if the other levels keep a bit-identical path. Kernels called per sample
  (synthesis) use `Level::baseline()`, the compile-time level, so they inline without
  runtime dispatch. On blanche, `~/.cargo/config.toml` builds with
  `target-cpu=native` (AVX-512, FMA), so its baseline level and `cfg!(target_feature)`
  differ from CI and other machines, which build for the portable baseline.

### Subnormal Hygiene

Apple Silicon, ARM64 and AMD Zen 5 handle `f32` subnormals at full rate, while
WebAssembly SIMD128 enforces IEEE-754 subnormals without FTZ/DAZ and stalls on
Intel x86-64 microcode assists. Wall-clock timings on dev hosts do not detect
subnormal regressions.

Audited hot recursive `f32` decay paths and their declared contracts:
- `core::auditory_frontend::Bank` (`BANK_FLUSH_BLOCK = 64`, `BANK_STATE_FLUSH = 1e-15`,
  `BANK_POWER_FLUSH = 1e-30`): `read_lanes` flushes complex state pairs `(re, im)`
  every 64 samples, at each stage's own scale, and energy/correlation at the hop's end.
  Every SIMD level returns the same bits, and a state that survives a flush leaves
  normal squares at the block's end at supported sample rates/bandwidths.
- `core::auditory_frontend::Reassignment` and `core::psycho_state::normalize_density_into`
  (`DENSITY_FLUSH = 1e-28`): applies a single post-deposit flush (never a
  pre-deposit flush before accumulation, so same-bin contributions sum first),
  within the documented `+ DENSITY_FLUSH` consumer allowance in `aud_m1_v4_state`,
  and flushes normalized bins below `1e-28` before `RoughnessGeometry` products.
- `synth::resonator::ResonatorBank` (`RESONATOR_FLUSH_BLOCK = 64`,
  `RESONATOR_STATE_FLUSH = 1e-15`): tracks a persistent 64-sample countdown
  independent of caller block size (1..=4096 samples) down to `T60 = 5 ms`.
- `life::sound::oscillator_bank::OscillatorBank`: flushes `drive_env` and
  `spectral_env` below `1e-15` (0 ULP effect on modulation outputs).

Changes to these paths or new hot recursive `f32` loops must carry deterministic
`f32::is_subnormal()` regressions covering pre-flush intermediates, retained
states, downstream consumer outputs, block-partition invariance and per-hop SIMD
bit-identity (including Wasm `simd128` via `for_each_simd_level!`). Slower
control-rate states (`AuditoryHistory`, `OnsetHabituation`, `OnsetDetector`,
`MeterNetwork`) are outside the current hot-path flush set; audit them if
long-silence assays or hot consumers expose them.

## Anti-Bloat Rules

- Extract helpers when they clarify a responsibility, isolate a testable rule
  or remove duplication. Use a new type when it protects a meaningful invariant.
  Avoid speculative interfaces and impossible error paths.
- Keep comments in concise English and explain intent or constraints.
- Keep the public surface to what external callers actually use, including
  `tests/`, `src/bin/`, `examples/`, `gui/` and `crates/conchordal-web/`.
  Most submodules under `core/` and `life/` are `pub(crate)`
  (see `src/core.rs`, `src/life/mod.rs`); `src/lib.rs`, `src/scenario.rs` and
  `src/scripting/mod.rs` restrict their own submodules the same way. Widen a module or
  item to `pub` only when an out-of-crate consumer needs it, and say which one.
- Shared scalar helpers live in `src/core/float.rs` (`sanitize01`, `finite_or`,
  `sanitize_nonnegative_finite`, `unit_gaussian`). Call them instead of respelling the
  formula; the documented exception is `core::roughness_kernel`, whose Gaussian
  spelling is pinned bit-exact by its own tests.

## Numerical acceptance

- Numerical precision follows the consumer's adopted acceptance criteria. Do not
  promote an exact optimization's intermediate float bits, branch choices or
  evaluation order into an additional requirement for every predictive fast path.
  Reordered or approximate arithmetic may use the existing error budget, measured
  end to end against the unchanged reference; do not spend the whole budget anew
  at each stage. Preserve identity, clocks, routing, known/unknown status, declared
  support, finite output and the registered controls and resource requirements.
- Keep exact arithmetic where a concrete invariant depends on it. The adopted
  single-round closed-amplitude law retains its existing finite-zero certificate
  and bounded evaluator. Reuse that evidence; do not repeat its universal sweep
  for native integration or require analogous proofs of unrelated arithmetic.
  Existing exact scientific controls and explicitly scoped regression tests
  remain in force; they do not impose waveform compatibility on a new renderer.

- Every strict precision, tolerance or load target names the consumer decision
  or invariant it protects. One that cannot is removed; it is not kept for lack
  of proof that it is unnecessary. Derive tolerances from the principle, from
  the error that changes the consumer's decision, or from the declared supported
  range.
- Where a proposal is enough, do not require the best: a Voice acts on local
  perception and reaction. Do not build exhaustive candidate tables or exact
  pre-hearing predictions unless a consumer needs them.

## Testing Policy

- For changes under `src/`, run `just test` on the final revision. The recipe
  uses `RUST_BACKTRACE=1 cargo test -- --nocapture`. Set `CARGO` to select
  a wrapper. Keep `test_report.txt` (stdout and stderr) and `test_status.txt`
  (exit code and time) together. Before each run the recipe moves any previous
  records into a unique directory under `.orchestration/test-history/` in
  that worktree. Move required evidence to the unit before retiring the tree.
  Run only one writer per worktree.
- Reusable auditory consumer acquisitions and their input/reference tools are
  described in [auditory validation](../../tests/research/auditory-validation.md).
- **Inline tests** (`#[cfg(test)] mod tests` in the same source file) are for module-internal logic and private APIs.
- **Integration tests** (`tests/` directory) are for public API and cross-module behavior; treat them as black-box specs.
- **Crate-internal test modules** hold larger suites that require private APIs:
  `src/life/tests.rs`, `src/scripting/tests/{mod,spec,placement,context}.rs`, runtime
  `tests.rs` / `shutdown_tests.rs`, and nested temporal-cognition `tests.rs` files.
  Flat `#[path = "*_tests.rs"]` modules (for example `phonation_engine_tests.rs`,
  `shape_policy_clock_tests.rs`, and `core/meter_hierarchy_tests.rs`) remain attached
  to the owning module for private access. Use these forms only when that access is
  needed; keep public/cross-module black-box specifications under `tests/`.
- **Demo headroom regression** (`tests/demo_headroom.rs`): reads `samples/demo/pieces.json`
  and steps every demo piece through its actual `output_gain` and default `Limiter`
  routing (both script-declared room and `[room] mode = "off"`) through complete
  tails on fixed seeds, rejecting non-finite pre-limiter samples and asserting
  zero pre-limiter ceiling crossings (`peak <= ceiling`). This is a bounded
  regression guard against reverb or gain drift, not an exhaustive proof over all
  seeds.

## Releasing

1. On a clean checkout of the current `main`, run `cargo update` at the root, in `gui`
   and in `crates/conchordal-web`, so the native and browser builds take the same
   versions. Commit the three lockfiles on their own, before the version commit. All
   three must name the same `wasm-bindgen`, because one tool processes both browser
   modules. When it moves, install that version of `wasm-bindgen-cli` for local
   browser builds.
2. Run the release checks on the updated tree. The browser demo is part of them,
   because an update can change its sound or its cost. If one crate breaks a check,
   hold it back with `cargo update -p <crate> --precise <version>` and record the
   reason in the commit message.
3. Commit the version and the CHANGELOG date, push on the author's go-ahead, and tag
   that commit once CI passes. The demo follows
   [Release and deployment](../../web/scripts/README.md#release-and-deployment).

## Architecture Notes for Agents

The instrument has no audio output file option. Keep WAV rendering in
`src/bin/render.rs`. Only explicit native diagnostics such as `--report` and
`--profile` write local records. Browser hosts never save or send audio or
audio-derived values. The measurement page (`crates/conchordal-web/www/page.js`)
and public demo (`web/src/scripts/demo.js`) use performance-counter allowlists.
The demo shows a notice and an off switch, posts once per performance, and
requires a post-dropout opt-in for hardware details. The worker in
`web/metrics-worker/` reconstructs the record from its own allowlist.

- The core perception model is **Landscape**. It ingests PCM through a causal complex auditory filterbank (bandwidth factor
  1/4), channel-dependent hop boxcars, frequency reassignment and critical-band
  loudness compression. Its Log2Space-aligned density feeds two potentials:
  1. **Roughness (R)**: Amplitude fluctuations within critical bands (dissonance).
  2. **Harmonicity (H)**: Periodicity/Template matching (consonance/fusion).
- Sound bodies (synthesis methods) are replaceable modules; the boundary is in
  `docs/design-notes/timbre.md` ("Core and body modules"). Anything the ecology
  evaluates is computed by the core from radiated sound. A body's self-report (ratios,
  spectral or energy forecasts) is a fast path only and must match the body's own
  render in the conformance tests. New ecology code must not branch on body kind;
  existing branches are migrated in Phase 3 of
  `docs/superpowers/plans/2026-09-29-timbre-synthesis.md`.

## Frequency and Consonance

### Terminology: predictive/perceptual vs potential/representation (R/H/C)

We use two orthogonal axes. Do not mix them.

#### Axis A: WorldModel layer (origin)
- **predictive** (`pred_*`): hypothesis derived from NoteBoard / internal model (zero-latency).
- **perceptual** (`perc_*`): evidence derived from actual audio analysis (auditory filterbank; delayed).

`perceptual` is reserved for this axis only.

The `pred_` / `perc_` prefixes are used only where both origins coexist and must be
distinguished — chiefly the WorldModel layer (`src/life/generator_model.rs`,
`src/listener_twin/`). Kernel-layer scans that have only one possible origin carry no
prefix (`r_pot_scan`, `h_pot_scan`, `c_score_scan`). Do not add a prefix that
distinguishes nothing.

#### Axis B: representation (kernel output vs transformed views)
- **potential** (`*_pot_*`): raw kernel output / physical-ish quantity (unnormalized).
- **score** (`*_score_*`): kernel score (unbounded real value).
- **level** (`*_level_*`): bounded level in `[0,1]`, `level = sigmoid(beta * (score - theta))`.
- **mass** (`*_mass_*`): non-negative, pre-normalization mass used before PMF normalization.
- **density** (`*_density_*`): normalized PMF/PDF.
- **energy** (`*_energy_*`): minimization form, `energy = -score`.
- **state** (`*_state_*`): a bounded `[0,1]` view of a potential, normalized against a
  reference (`src/core/psycho_state.rs`). Distinct from `level`, which is a sigmoid of a
  score.

Potential/representation is orthogonal to pred/perc. Real examples from the tree:
- unprefixed kernel scans: `r_pot_scan`, `h_pot_scan`, `c_score_scan`,
  `c_level_scan`, `c_density_scan`, `c_energy_scan`
- state views: `r_state01_scan`, `h_state01_scan`, produced by
  `r_pot_scan_to_r_state01_scan` / `h_pot_scan_to_h_state01_scan`
  (`src/core/psycho_state.rs`)
- prefixed, where both origins coexist: `pred_c_field_level_scan`,
  `perc_c_field_level_scan`, `perc_habituation_state_scan`

### Consonance: Field / Density
- Inputs are `H01` and `R01`, sanitized into `[0,1]`.
- Field is a bilinear evaluation terrain for behavior, hill-climb, prediction, and UI:
  `field_score = a*H01 + b*R01 + c*H01*R01 + d`.
- Density is a spawn distribution derived from non-negative mass then normalized to PMF.
- Density uses `mass = max(0, H01^w_H * (1 - rho_eff*R01))`.
  `set_roughness_aversion(w_R)` scales `rho_eff = rho*w_R` and field coefficients
  `b`, `c`; `set_harmonicity_preference(w_H)` scales only field coefficient `a`
  and sets the density exponent. The interaction term stays with roughness valuation.
- Density evaluates `ConsonanceKernel::density_with_rho(rho_eff)` with `H01^w_H`.
  At `w_H = 1` the original H01 path is bit-exact; at `w_H = 0`, including H01=0,
  the H factor is 1. Both weights default to 1 and leave H/R sensation unchanged.

### Consonance Variants (Current)
1. `consonance_field_score`
- Definition: `a*H01 + b*R01 + c*H01*R01 + d`.
- Implementation: `ConsonanceKernel` in core + `src/core/landscape.rs`.
- Usage: hill-climb evaluation in `src/life/pitch_core.rs`.
2. `consonance_field_level`
- Definition: `sigmoid(beta*(score-theta))`.
- Usage: base value and the source for the eroded view. It enters the habituation
  drive only under `drive = "root_projection"` (`drive_and_apply_habituation`,
  `src/runtime/analysis_sync.rs`). Voice behavior and the listener read variant 6; Flora growth reads
  this base level because its consumer–resource dynamics already supply band fatigue.
3. `consonance_field_energy`
- Definition: `-score`.
- Usage: retained for minimization view and consistency checks.
4. `consonance_density_mass`
- Definition: `max(0, H01^w_H*(1-rho_eff*R01))`.
- Implementation: `ConsonanceKernel::density_with_rho(rho)` + `src/core/landscape.rs`.
- Usage: Flora placement reads this base mass. It also supplies the eroded mass and
  `build_consonance_density` (`src/core/landscape.rs`). Range-local spawn reads
  variant 6, not this one.
5. `consonance_density` (base PMF)
- Definition: normalized base density mass; uniform fallback on all-zero totals.
- Implementation: `recompute_consonance` in `src/core/landscape.rs` normalizes it once.
  `apply_habituation` updates effective mass without renormalizing this base PMF.
  `build_consonance_density` separately builds an occupancy-masked base PMF on request.
- Usage: currently exercised only by inline tests. Spawn placement goes through
  `SpawnStrategy::Field` (see the Rhai Spawn API section), not through this PMF.
6. `consonance_field_score_eff` / `consonance_field_level_eff` / `consonance_density_mass_eff`
- Definition: variants 1, 2 and 4 after habituation erosion is applied.
- Implementation: fields at `src/core/landscape.rs`, written by
  `Landscape::apply_habituation` (`src/core/landscape.rs`); driven per hop from
  `apply_landscape_updates` (`src/runtime/analysis_sync.rs`) when
  `[psychoacoustics.habituation]` is enabled.
- Usage split:
  - Voice behavior, listener and Voice spawn read the eroded views:
    `src/life/community/frequency.rs`, `src/life/pitch_core.rs` (through
    `Landscape::evaluate_pitch_score_log2`, `src/core/landscape.rs`),
    `src/listener_twin/mod.rs`.
  - UI and diagnostics read the base views (`src/ui/windows.rs`), so the display
    shows the un-eroded terrain.
- With habituation explicitly disabled the `_eff` views equal their base variants
  bit-exact, so reading the eroded view is always correct for Voice behavior.
  Flora reads base level and `harmonicity01` after removing its own actual habitat
  PCM by default; initial-only `leave_self_out(false)` and presentation-only Flora
  read mixed C/H without an H/R observer. Resource power always excludes own PCM.
  Voice defaults to false and Flora to true because a Flora has many partials
  whose own harmonic lattice can sustain its growth and seed positions. Placement
  reads mixed base mass because own audio does not yet exist. Gaps retain the existing runtime stop rule;
  no mixed C/H fallback is used. Its habitat audio still
  drives habituation. Every Flora uses beat opportunities with a shared
  habitat audio-only meter and a private CouplingClock. Wiring creates the meter
  only if the scenario contains a Flora placement; it observes from run
  start, including audio before that placement. Internal onset commands
  never drive that meter. Pending windows reserve current excess once; support
  loss and release retire immediately. Changes apply at sample crossings within
  the hop. Unknown, stale or unconfirmed observations use continuous allocation without resetting
  the clock; biomass/resources stay continuous. Flora has no `metric()` opt-in or opt-out.
  Supported tonal and residual amplitude targets, including joint normalization,
  follow current biomass every hop. A lane's first 80 ms keep the full-scale birth
  slew; afterwards each new target is reached linearly over 0.5 s (one nominal
  opportunity at the 2 Hz reference), so window and peak reassignments do not step.
  The support-action projection reads the same slew plan. Live `amp()` glides over the
  Flora's `fade()` seconds (at least 80 ms). Confirmed action
  crossings gate births and discrete replacements, not amplitude refreshes.
  Unknown timing retains continuous allocation without resetting the clock.
  Flora `pace(k)` (default 1, initial and live) scales ecological time relative
  to private beat velocity f/2. If k > 20 and a fresh confirmed beat has positive
  subdivision confidence and ratio 2, 3 or 4, phase-times-ratio crossings also
  allow action. Otherwise use beat crossings. Layer switches preserve phase;
  span/gap transitions retain beat crossings. `temporal.opportunity_ratio` records
  the selected layer. Saturation is one RENEWAL_SEC (10 s) per nominal opportunity:
  `dt_eco = (f / (2 Hz)) * min(k, 20*r) * dt`, with r=1 in fallback.
  Growth, spread, seeding, recovery, both consumption paths and retirement share
  this speed; birth slew and macro fade keep physical time. Phase correction
  moves crossings without changing the nominal speed law. The positivity substep
  rule remains unchanged. Pace keeps its 1/64 finite-retirement minimum
  (48 kHz / hop 512, 0.5 Hz), with no cost-based upper clamp.
  Whole-scene real-time cost remains the composer's responsibility.
  NaN, negative infinity and subminimum pace warn and use the minimum; positive
  infinity and positive f32 overflow warn and use f32::MAX (internal saturation).
  Flora initial/live `glide()` preserves peak tracking by default.
  `reattack()` fixes tonal lane frequency at birth through retirement, including
  between crossings; loss of the 50-cent claim permits replacement under existing
  beat/slew/tail rules. Live changes preserve lanes and take effect at the next
  allocation. On a `FloraSpec`, combining `glide()` and `reattack()` is rejected.
  Residual noise retains its centroid motion.
  Flora initial-only `rest_on_habituation(w)` defaults to 0 (no private state/RNG).
  Positive finite weights enable the existing shared onset-habituation observer
  from run start. Instance Span exit uses target-power-weighted heard habituation
  at sounding tonal carrier frequencies. Gap begins at a private T1 crossing,
  retires tonal and residual lanes, suppresses births and preserves ecology.
  Return integrates only after every tail ends, using private S_own driven by
  executed lane births; a crossing permits ordinary allocation without forcing it.
  Voice's SpanGap law, unknown/future handling and independent RNG are reused with
  a Flora discriminator. Release/fade take priority. Reports use span_gap with
  flora_id, generation 0, weighted heard and representative carrier means.
  Flora initial-only `respond_to_onsets(w)` (Author rule, Experimental, ledger
  §9.3.138) defaults to 0: no state, no history read and no pace multiplication.
  Positive finite weights reserve the same shared onset-habituation observer from
  run start. Each new known observation reads the largest history rise inside the
  extent, skipping bins within 1.5 ERB (`onset_habituation::SUPPORT_ERB`) of
  non-Free sounding lanes; the rise owes `w*tau*rho` extra seconds
  (`tau = satiation_sec/ln 10`), spent at most `w*hop` per hop as a multiplier
  `1 + spend/hop` on the spec pace before `ecological_pace` saturation. Births stay
  on crossings; no RNG draw. Unknown/future/regridded observations re-prime without
  contribution. Loud sharp own attacks can leak past the exclusion; Flora-shaped
  births at moss level do not (inline acoustic test). Reports add `respond` only
  for positive weights; storage is allocated at placement and reused.
  Flora residual rendering defaults to false; explicit
  `.residual(true)` remains available.

### Naming Note
- `field_level` is a 0..1 gate/strength used by behavior and prediction.
- `density_mass` is pre-normalization non-negative mass before PMF conversion.
- For prose, "level" and "mass" are preferred names.

#### Suffix convention (avoid ambiguity)
Use explicit suffixes when needed:
- `_scan`: frequency-indexed arrays (Log2Space bins)
- `_scalar`: summary values (total/max/p95 etc.)

Example:
- `r_state01_scan` (Log2Space-aligned)
- `pred_c_field_level_scan` (prefixed because a `perc_` counterpart exists)
- `loudness_mass` (a scalar summary; `_scalar` is only needed when a `_scan` of the
  same name would otherwise be ambiguous)

### Frequency Space: Log2Space invariants

We represent frequency-direction terrains as **Log2Space-aligned scans**.

#### Rules
- **F1**: Any vector suffixed with `_scan` MUST be aligned to Log2Space bins:
  `scan.len() == space.n_bins()`.
- **F2**: Any function that accepts/returns a `_scan` MUST assert the invariant at boundaries.
  The O(1) length comparison is a hard `assert`, live in release as well as debug:
  call `Log2Space::assert_scan_len_named` (`src/core/log2space.rs`) so the panic
  identifies the offending scan. (A bare `assert_scan_len` also exists,
  `src/core/log2space.rs`, but it has no production callers — do not reach for it.)
  Never return a sentinel for a length mismatch — it is a
  programming error, not a runtime condition (`sample_scan_linear_log2`,
  `src/core/log2space.rs`, panics on a length mismatch). Invalid or out-of-range
  frequency coordinates return `0.0` after that length check.
  Per-element and per-bin checks stay `debug_assert`. A hop-path function that can
  degrade instead of aborting the performance may keep a `debug_assert` plus a graceful
  fallback, but it must say so: see `exact_loo_consonance_score_scan`
  (`src/life/pitch_core/scoring.rs`), which falls back to the approximate score.
  Tests must cover every boundary (`tests/log2space_scan_invariants.rs`).
- **F3**: Hz / ERB (or other psychoacoustic coordinates) are allowed as internal representations
  (e.g. oscillators, note events, intermediate grids), but any exposed terrain field is converted to
  Log2Space bins.
- **F4**: Candidate evaluation against terrains MUST use log2->bin mapping (interpolation allowed).
  Never index `_scan` with linear-Hz indices.

#### Naming
- `_scan`: Log2Space bins terrain vector
- `_hz`: linear frequency array in Hz
- `_erb`: ERB-domain array (psychoacoustic helper)
- `_log2`: log2-frequency coordinate
- `_idx` / `_bin`: bin index into Log2Space scans

## Scene Configuration and Rhai

### Config Keys
- The score declaration `room("off" | "presentation" | "both")` overrides TOML `[room].mode`;
  `room(mode, kind)` also overrides `[room].kind` (`maes_howe`, `st_andrews_lyddington`,
  `r1_reactor_hall` or `york_minster`, the default; see `docs/room-generation.md`).
  The last finite declaration applies from sample zero. In endless scores declare it before time advances.
  The optional TOML section requires `mode`. Without either setting, a 48 kHz run uses
  `"presentation"` and other rates use dry mono, like `"off"`. The native
  instrument selects the device and stream configuration once. Validation,
  room selection, gain, channel routing and playback use that same selection.
  At 48000 Hz, `"presentation"` and `"both"` produce stereo output
  with common direct sound and distinct reflected responses. `"both"` also
  applies the left room response to the mono habitat and self-return histories.
  The only enabled self-return setting is `self_return = "strict"` (implicit when
  omitted). A score override makes explicit self-return inactive outside both. TOML alone with explicit self-return and `"off"` is invalid. Use `"both"` for offline strict-source research.
  Without sites, the audience hears sources at 12 m in `presentation` (or at the
  measured distance in a smaller room) and at the measured distance in `both`.
  For York Minster the default wet output gain is -5.0 dB for `presentation` and
  `both` with sites, and -10.5 dB for `both` without sites; the other rooms use
  their presentation calibration in both modes (README). Natural endings wait for dry releases
  and the finite tails of all wet output buses.
- `[analysis.felt_beat]` enables a research-only joint circular-grid beat/no-beat
  observer on the habitat audio-only MeterNetwork. Omission owns no observer.
  Its source-figure defaults are seconds-coordinate `sigma2=0.05^2`, `v=0.0001`,
  `lambda=0.05`, `lambda_0=0.01`, `weak_v=0.0005`, `weak_lambda=0.01` (Candidate,
  Cannon 2021; illustration values, not fitted human data). The weak position is the Author-rule half cycle used by generation;
  the source swing example at 0.6 cycles is not the adopted template. Each hop converts using the actual meter period;
  `meter_stability` multiplies both peak strengths by `1 + stability`.
  Inference and the beat/no-beat Markov switching rate `2*pi^2*sigma2/T` per
  cycle are Author rules. The co-moving grid uses integrated Gaussian absence
  likelihood, cell-averaged onset likelihood and a cyclic tridiagonal backward
  Euler diffusion solve, without FFT or grid interpolation. The 2048-point grid
  and eight numerical subintervals are chosen by end-to-end consumer error; the
  source model and parameters do not change. Existing detector
  onsets split a hop at `frac`. A meter seed gives uniform beat mass 1/2 and
  no-beat probability 1/2. Missing input, coordinate reset or invalid arithmetic
  invalidates the observer until a meter seed; silence and rain are represented
  continuously by c and P(beat), with no variance threshold.
  Copy snapshots expose instantaneous phase, co-moving phase offset, c, half-circle
  R/pi/margin, hypothetical half-onset m_plus, P(beat), surprise and descriptive
  crossings between the seed coordinate's half-circles. Only positive felt-beat
  generation controls consume them; presentation observation and GUI do not. The optional per-hop
  felt_beat report allocates only through existing serialization when enabled.
  Arrays and one Box are constructed once; steady processing/snapshots allocate
  nothing (`profile-alloc`). Grid-size error, causal checks and StepEngine timing
  belong to FB-6, separately from the retained FB-1 Gaussian source witness.
- Felt input confirmation is an Author rule: read only onsets with a sustained
  level rise of at least 1 dB across 60 ms. AttackListener candidates and
  frac are retained; neither it nor DorsalStream nor the ordinary meters change.
  The window is ceil(REFRACTORY_SEC / hop_seconds) whole hops (six at 48 kHz/512),
  with the same upward rounding as the refractory interval. Three-band positive
  differences of post/pre window means are summed before division by total pre
  energy. No new energy floor is used; zero-to-positive power passes, zero-to-zero
  does not. Incomplete prefix windows are not evidence. Optional rings are built
  only with the observer, at wiring, and have zero steady allocations. Each hop
  rolls three pre/post sums and one frame queue in constant time; a candidate adds
  one log10. Missing bands or clock/coordinate gaps reset this storage in place.
  Inference advances window_hops-1 hops behind; P(beat), c, m_plus and R are from
  posterior_end. Only phase is projected to availability time by the sum of queued
  frequency*dt; no extra diffusion or speculative inference is added. Onset
  timestamps retain their source hop/frac. Felt reports keep both clocks,
  candidate decisions and band means/dB; other reports are unchanged
  for observer-only scenes. Hover docs identify the input as an Author rule.
- The habitat meter's felt-period guard is an Author rule, enabled only for
  scenes containing a positive syncopate Voice. Finite scenes pre-scan placements;
  endless scenes enable it on their first positive spawn.
  Observer reservation/config alone leaves the meter unchanged. While the prior
  completed felt snapshot is known and P(beat) >= 1/2, a confirmed interval within
  min(0.2*expected,60ms) of k/2 current periods (k=1,3,5,7) issues no replacement.
  Integer-period re-estimation retains its existing path.
  Large-Jones period correction, tempo prior and unmatched intervals are unchanged.
  This adds at most four scalar comparisons per confirmed onset, no storage or
  steady allocations; no grid scan or additional observer update is needed.
- Research-only initial `syncopate(w)` (finite nonnegative, no upper bound)
  is an Author rule on explicit metric() Voices with microtiming(0); invalid
  targets warn and use zero. Existing vetoes precede private independent RNG
  draws. Confirmation uses (1-c)^w, otherwise hypothetical half-onset m_plus
  chooses a half-cycle target or omission. Half targets use the private clock's
  fractional crossings without changing microtiming or jumping its phase.
  Positive consumers use habitat frequency, felt mean phase
  and P(beat)*R for the existing wrapped-linear coupling. Reading changes move
  only the target. Unknown observations bypass without draws. Templates inherit
  weights; respawn allocates fresh private state/RNG. Zero owns no state/RNG,
  reads no observation and requests none. Finite event pre-scanning reserves the
  observer from sample zero; endless requires header observe_felt_beat(), with
  positioned errors for late declarations or unreserved positive placement.
  Finite declarations warn and are ignored. Config research overrides win.
  The optional Box and reusable crossing/pending/report storage are constructed
  at birth; decision processing allocates nothing. Reports retain opportunity,
  observation and actual execution/pitch, draws and phase error.
  Vetoed clock opportunities also retain phase/error without drawing, so target
  changes and convergence remain readable through rests and other vetoes.
  Cost includes the shared observer, positive Voice decisions and conditional
  reports; FB-3 records declared-load StepEngine ABBA and profile-alloc checks.
- `[analysis].nfft`: analysis window in samples: the warm-up after birth or a gap before
  power and onset history publish (Flora resource coverage), and the source span of
  temporal taps. H/R resolution and the power scan's frequency resolution are fixed by
  the auditory filterbank independently of this window. `kernel_align` was removed with
  the NSGT.
- `[analysis].tau_ms`: S6 density smoothing (default 10 ms).
- Power and H/R density both come from the auditory filterbank.
- The provisional auditory grid starts at approximately 20.015 Hz and extends to
  approximately 12.5 kHz at 32/44.1/48 kHz. Lower rates select the largest grid
  whose margin channels all lie below Nyquist; integer rates below 16351 Hz are
  rejected before analysis construction. The autonomous Voice pitch range remains
  approximately 29.989..8000 Hz, independently of the auditory grid. T2's separate
  bank and the PS-1/TC sample-rate conditions remain unchanged.
- `[audio].output_gain_db` defaults to +4.0 dB for dry mono, -5.0 dB for `presentation`
  or `both` with sites, and -10.5 dB for `both` without sites. The calibrations
  use bundled sample peaks and the 0.98 ceiling. An explicit value takes precedence. The scene gain adds in dB before
  the cpal, WAV or browser limiter. Analysis, listener, report and UI inputs
  stay at their original levels.
- `[psychoacoustics.consonance.field.kernel]`
- `a, b, c, d` (defaults: `1.0, -1.35, 1.0, 0.0`)
- `[psychoacoustics.consonance.field.level]`
- `beta, theta` (defaults: `2.0, 0.0`)
- `[psychoacoustics.consonance.density]`
- `roughness_gain` (`rho`, default: `1.0`)
- `rho` is density roughness sensitivity. Config validation requires a finite value
  in `[0, 1000000]`; the kernel guards direct internal callers separately.
- `[psychoacoustics.habituation]`
- `enabled` (default: `true`), `satiation_sec` (`5.0`), `recovery_sec` (`8.0`),
  `ref_drive` (`0.25`)
- `drive` (default `"channel_p"`, author adoption 2026-11-19, ledger §9.3.140):
  `"channel_p"` and `"channel_q"` drive frequency-channel states from peak-normalized
  S6 density, without extra smoothing. P uses those states directly, so only places
  that sounded erode; Q averages states at the candidate partials with the H kernel
  harmonic count and weights (default 16, k^-0.4), linear interpolation, and zero for
  out-of-grid partials while retaining their denominator weights. `"root_projection"`,
  the former default (field level times the harmonic root projection), also erodes
  silent harmonic relatives; selecting it reproduces the former law bit for bit.
  Both ecology and listener use the selected drive. Adaptation of the sounded
  channels is the principle; the mappings and the unchanged dynamics are Author
  rules, with no published-model agreement claimed. This is not a Rhai composer
  control. Under the default `move_cost` a line still does not leave by adaptation
  alone; that is the composer's `move_cost` choice.
- Defaults come from `HabituationParams::default()` in `src/core/habituation.rs`.
- When `enabled = false` the `_eff` consonance views equal their base variants.

Other top-level sections exist and are defined in `src/config.rs`:
`[analysis]`, `[dcc]`, `[playback]`. They are not enumerated here —
read `src/config.rs` for their keys and defaults.

Note: every config struct carries `#[serde(deny_unknown_fields)]`, so a misspelled TOML
key is a hard error rather than a silent fallback. `#[serde(default)]` still fills in
*missing* keys. `AppConfig::load_or_default` (`src/config.rs`) returns
`anyhow::Result`: only an omitted config path with no default `config.toml` writes and
returns defaults. An explicit missing `--config` path, unreadable/malformed file,
unknown key, or invalid numeric range fails the run.

### Rhai Spawn API
Placement builders produce a `Placement` (defined in `src/scripting/placement.rs`,
registered in `src/scripting/engine.rs`), which lowers to `SpawnStrategy`
in `src/scenario.rs`.

- Range form `(lo, hi)`: `consonance` / `dissonance` / `edge` / `gap` / `random`
  build `SpawnStrategy::Field` with `FieldTarget::Consonance` / `Dissonance` /
  `Edge` / `Gap` / `Uniform` respectively (`src/scenario.rs`).
- `line(lo, hi)` builds `SpawnStrategy::Linear`.
- `at(freq)` fixes pitch unless the final spec retains explicit `seek_consonance()`
  intent and Free pitch; for that mover it sets only the initial position.
- `consonance(root)` also has a one-argument root form; `.range(min_mul, max_mul)`
  is the multiplier band around that root.
- Modifiers: `.peak()` / `.density()` set `FieldSampling` (`src/scenario.rs`;
  `Density` is the default), `.tension(t)` sets the tension degree in `[0,1]`
  (Consonance target only), `.count(n)` sets the batch size, `.spacing(erb)` sets the
  requested separation. Existing Voices count only if routed to the habitat bus.
  Pitches already reserved in the same batch also count.
- Spawn sampling is range-local in `Community::decide_frequency`
  (`src/life/community/frequency.rs`): it builds local masses with occupancy masks
  and normalizes in-range.
- If range-local total mass is zero, fallback stays in-range and remains well-defined
  (unoccupied-uniform first, then full-range uniform if all occupied).

### Scenario Authoring Principles

**Keep simple things simple, and complex things possible.**

Scenarios should be approachable for newcomers while remaining expressive for advanced use cases:

- A minimal scenario should require only essential parameters
- Complex behaviors emerge from composition, not configuration bloat
- The full parameter space remains accessible for those who need it

Dedicated beat-carrier Voices or temporal scaffolds may be used in samples only
when explicit synchronization is essential to the demonstration or assay.
Do not add them as general musical support or merely to make synchronization
easier. Routing a beat carrier only to the habitat bus does not exempt it.
The current top-level exception is `07_heartbeat.rhai`, which demonstrates
explicit synchronization. Research scaffolds require synchronization to be an
explicit experimental variable.
This restriction concerns dedicated synchronization support, not pitch-only
`anchor()` or the collective's own `metric()` / `entrained()` behavior.

### Documentation and Sample Maintenance

- A feature can span the shared engine, hosts, site and documentation.
  Keep edits tied to the requested behavior and check each affected surface.
  Publishing and deployment require separate authorization.
- The public technote (`web/content/technote.md` + `.ja.md`) describes only the implemented
  state. Its final chapter is a condensed ledger of Manifesto commitments (implemented /
  partial / open) plus a short open-problems list. Design decisions, first-principles
  findings, numerical registrations and upstream revisions go to
  `docs/design-notes/technote-ledger.md` (+ `.ja.md`), which preserves the former
  chapter-9 numbering (§9.2–§9.4, §9.3.x) and anchors. Update the technote only when an
  implementation lands; never add research state or pending decisions to it.
  `samples/README.md` is an index of the études, not a rules document.
- `web/content/technote.md` (+ `.ja.md`) is hand-curated; keep it in sync with the code when core algorithms change. There is no generation pipeline.
- `docs/rhai_book` is the English Rhai API reference; build with `mdbook build docs/rhai_book`.
- `rhai-defs/conchordal.d.rhai` and `docs/rhai_book*/src/reference/api.md` are generated
  by `cargo run --bin gen_rhai_defs`. Never hand-edit them; `tests/rhai_defs_in_sync.rs`
  fails if they drift from the registry.
- `samples/` top-level études must not pin a seed; `samples/research/` assays must pin one.
  This is enforced by `tests/sample_seed_policy.rs`.
- Numbered samples follow the chapter order of the Rhai guide. `samples/README.md` and
  `docs/rhai_book*/src/reference/samples.md` list them under the chapter titles. When a
  sample is added, moved or renamed, update both lists and the closing sample line of
  its chapter in both books.
- `docs/rhai_book_ja` is a Japanese adaptation, not a sentence-by-sentence translation. Follow
  `docs/rhai_book_ja/README.md`: write natural Japanese prose, preserve canonical ontology names
  such as Voice and Population in English, and translate only ordinary explanatory language. Build with
  `mdbook build docs/rhai_book_ja` and keep its chapter paths and executable Rhai examples aligned
  with the English book.

## Mechanism Evidence and Composer Controls

Follow [ledger §9.3.104](../design-notes/technote-ledger.md#mechanism-evidence-and-composer-controls)
(adopted 2026-10-27). Classify each mechanism as principle, candidate or author rule;
separate mixed-tier parts of a term. A candidate has a published formal model but an
unidentified brain mechanism or task-fitted parameters: preserve its source equations
and values, and identify author-rule additions. This does not change §9.3.57's
source-matched versus original computation rule or §9.3.56's five listener layers.

- Do not introduce human-authored harmony without warning: written progressions,
  scores, or stylistic priors such as key and functional-harmony profiles.
  Under the author's 2026-10-27 criterion, generatively computed functional harmony
  may remain an optional composition choice outside the main line; fixed harmonic
  profiles are presets and must be removed. Research assays may use authored
  harmony only when the brief, listening guide and report state at the top what
  was written, by whom, and that the ecology did not generate it.
- Keep defaults > presets > individual axes. Principles operate by default;
  candidate and author-rule axes are neutral by default. Qualifying candidates may
  enter one default listener preset after source agreement and author adoption by
  listening; allow removal or replacement of that preset with one term. Check the
  preset and existing vocabulary before adding a term, and prune displaced author
  rules after candidate layers arrive.
- Existing author-rule defaults that run the instrument (movement cost, tessitura
  gravity, consonance evaluation coefficients, habituation constants, participation,
  metabolism and lifecycle rules) remain the default base behavior with author-rule
  labels. "Neutral by default" applies to mechanism axes added under §9.3.104;
  changing the existing base is a separate change with its own audition.
- The composer chooses hypothesis use and weight, and style-dependent priors, in
  layer-3 cognitive coordinates. Do not expose layer-4 memory/learning dynamics or
  change layer-1 sensation. Initial conditions and macro form remain author choices.
- Accept principles and candidates by source agreement, registered causal difference
  and real-time operation on the declared load. Candidate acceptance verifies the
  implementation of a hypothesis, not its truth. Author rules require implementation
  checks (default agreement, causal difference, real time) and author listening.
  Audition a bundled default listener preset once; do not rank parameter values by
  listening. Apply subjective selection only to free parameters left open
  by the principle and its consumer, once on the intended configuration.
  Composer-control upper bounds come only from failure or saturation,
  not cost. Principle-layer acceptance still has no subjective gate.
- §9.3.55's three conditions now qualify default-active principles; they no longer
  prohibit candidate or author-rule connections to generation under this policy.
  Default-off passive diagnostics and research code remain allowed.
- Add evidence labels to the registry, LSP hover and generated API pages as those
  surfaces are implemented: Principle / Candidate (source) / Author rule. These are
  distinct from Core / Experimental / Tuning / Research disclosure tiers. Keep the
  bilingual composer guide aligned; describe labels and the default listener preset
  in the public technote only after implementation. Inventory existing terms and
  return divided classifications, including default-active author-rule parts, to
  the author; do not silently change their defaults during documentation work.

## Listener Profile

- `listener_profile("sensory" | "tonal")` is a `research`-only initial Director
  setting before scene actions/scopes. The default build uses the neutral sensory
  behavior. Research builds use `"sensory"` by default through
  `DEFAULT_LISTENER_PROFILE`. Changing that default needs separate author adoption.
- Tonal inherits SQ 0.05, ME 0.00076066292, PX 1 and final-section arch/ritard 1/1.
  These are audition weights, not adopted defaults. Explicit Population weights,
  including zero, win; unsupported final forms are silently skipped.
- TC is excluded from tonal: its table costs about 1 GB/80 seconds, and the
  declared approximation acceptance range is [0.25,1] (measured at 0.25/0.5/1).
  This is not an upper bound or an extra warning on the individual word.
- Implicit expression uses the last completed section and existing whole-scene
  PE-1 support. No suitable section means no effect; explicit expressive_section
  (including zero) wins. Runtime rejection is silent only for profile expression.
- Profile selection has no mechanism evidence claim. Keep the constituent
  candidate and author-rule labels; do not extend their supported consumers.

## Optional Mechanisms and Observer Reservations

### Environment-weighted pitch proposals

- `melodic_continuity(w)` is initial-only, finite nonnegative f64, default zero.
  Candidate: von Hippel (2000), text-consistent AR(1) mean and variance; the printed
  distribution omits the mean offset and scale, and no authorized erratum is claimed.
  Full-prefix sample variance and adjacent-series Pearson estimation, committed
  self-On input, log-density scoring and replacement of old costs are author rules.
- ME shares the deferred execution producer with SQ-1 but owns independent state.
  A certified snapshot removes movement cost and fixed-center gravity before peak
  extraction, maps candidates and baseline into the legal range, deduplicates mapped
  pitches, then adds ME followed by SQ-1. ME failure replays the old scorer from the
  saved RNG with the same SQ-1 snapshot; SQ-1 failure removes only SQ-1. Unknown
  statistics retain the old costs. No state or new random draws exist at weight zero.
- At most 16 resident ME states (including retiring Voices), 4,801 unique On identities,
  38,400 decisions and 600 seconds from Scenario sample zero; 64 scored candidates.
  Exceeding these limits disables ME until replacement. Statistics use constant
  storage; the bounded deduplication sets and shared producer are separate costs.
  Three or fewer onsets and uncertified positive residual variance are unknown;
  outward-rounded f64 moment intervals reject numerical degeneracy without clipping.
  Reconfiguration of center, range or support flushes with both models disabled and
  starts a new ME epoch. Weight-only inheritance starts empty. Reports distinguish
  ME-absent full-path decisions from SQ-1-absent decisions on ME's candidate set.


- `follow_own_sequence(w)` is initial-only, finite nonnegative, default zero.
  PPM-Decay (Harrison et al. 2020, ppm v0.1.1) is a candidate model; the 100-cent
  executed-interval encoder, execution adapter and positive follow score are author
  rules. It supports free HillClimb with stepwise sustained participation only;
  glide, positive rearticulation thresholds and persistence warn and disable it.
  Existing tie behavior, including metric default tie(1), is retained.
- Sequence-enabled pitch controls retain their original field, rhythm, neighbors
  and sample inputs, then execute between committed phonation segments. Learn only
  actual self onsets, never proposals; one retrieval snapshot serves a whole decision.
  Counterfactual selection shares candidates and clones the selection RNG state.
  Weight zero retains the original execution path and random consumption.
- Retain all traces within the declared 16-state, 600-second, 4,800-interval,
  38,400-decision, 64-candidate envelope. Resource exhaustion disables sequence
  scoring until replacement. Support loss starts a new epoch; pause/release and
  inferred phrase boundaries do not reset it. Do not claim harmony or rhythm learning.

- `dwell(w)` is an initial-only author rule for free `seek_consonance()` Voices,
  default zero. Finite nonnegative f32 values have no upper clamp; negative or
  non-finite values (including f32 conversion overflow) warn and become zero.
  Unsupported positive weights warn and become zero.
- Positive weights integrate a separate proposal phase at
  `max(0, 1 + w * (1 - 2 * L))`. For w > 1 it stops at
  `L >= (1 + 1/w)/2`, with maximum speed `1+w` at L=0.
  `L` converts the interpolated current-pitch score
  using the field representation, after shared habituation. Pitch self-exclusion
  uses matching ID/generation PCM ownership when available; environment-only
  observers do not change pitch ownership. Non-finite scores use neutral `L=0.5`.
- Real seconds still drive adaptation, glide and private attack recovery. Movement
  cost windows stay unchanged. Gap neither pauses nor resets proposal phase.
  Replacements inherit weight without mutation and start with zero phase.
- Reports retain proposal elapsed time, phase, remainder, level, source, pitch and
  weight, plus the end state. Reporting does not change actions or random draws.
  This does not implement tonal stability, motive formation or phrase closure.

### Attack habituation and span/gap

- `rest_on_habituation(w)` is initial-only on PopulationSpec, finite `[0, infinity)`,
  default zero; explicit sustain with metric/entrained/steady/flow is required.
  Invalid or unsupported values warn and are ignored. Templates inherit the
  weight without mutation; births reset all private state. Weights above one
  proportionally increase exit rate without changing its law.
- One optional habitat AnalysisStream observer owns attack history from run start
  whenever any effective positive weight appears in the scenario, including later
  placements. It reuses auditory band powers. Listener, synchronous body and Flora
  power observers do not own this history; Voice LOO observers own a copy only
  for positive `respond_to_onsets`.
- Band detector and sparse Gaussian storage allocate at construction. Processing
  reuses scratch. Published scans share Arc storage across Voices; copy-on-write
  copies a scan after publication. The private state and dedicated RNG exist only
  for positive weights. Transition reporting allocates only with reports enabled.
- A scan travels with its observed end sample and validity. Unknown freezes exit
  and return integrals; future snapshots retain the previous holding value. Voice
  time, segmented at opportunities and pitch control samples, advances integrals.
- Renderer tail completion is registered for rest or span/gap Voices and routed
  by ID and generation. Rest Waiting/Gap freezes both integrals, while private
  attack recovery and ordinary clocks continue. Early Off cancels its pending Off.
- Voice `respond_to_onsets(w)` (Author rule, Experimental, ledger §9.3.138) is
  initial-only, default 0: no state, no detector copy, unchanged proposal clock and
  RNG. It requires free `seek_consonance()`, `sustain()`, rearticulate with
  `reattack_above(0)` and no SQ-1/ME; other forms warn to 0, and missing
  `leave_self_out(true)` warns once with no effect. A positive weight reserves the
  mixed attack detector from run start (later placements included) and clones it,
  with its pre-birth state, into that Voice's LOO observer, which then hears the
  habitat minus own PCM; publication carries the scan, end and known flag by ID
  and generation. Never fall back to the shared history. New known observations
  owe `w*tau*rho` proposal-clock seconds (rho = largest rise inside the pitch range,
  `tau = satiation_sec/ln 10`), spent at most `w*dt` per control step on the dwell
  phase path. Until one ordinary proposal threshold of real time has passed since
  the last pitch change (birth included), nothing is owed or spent, so the move
  cadence is unchanged. Unknown/future/regridded observations re-prime. The
  detector copy and previous scan allocate at birth; processing and control steps
  are allocation-free; copy-on-write follows publication. `respond` reports
  (spend steps, proposals with cycle extra seconds, moved, protected) allocate only
  with reports enabled.

### PX-1 local self boundaries

- `phrase_boundary(w)` is initial-only, default 0. Its LBDM equations are a
  candidate (Cambouropoulos 2001); finite completion, causal publication and
  post-boundary gain are author rules. See ledger 9.3.106.
- PX-1 uses renderer-executed receipts, published after a hop and read next hop.
  SQ-1 retains issuance records and same-hop learning. Share identity and record
  representation only; never describe these as one confirmed stream.
- Six On events and five effective Offs supply one local window. Caps are 12
  semitones and four initial bodily periods for IOI/rest, fixed at birth. The
  quarter-note mapping is an author convention. Missing support discards the
  unfinished window and response, without resetting SQ-1 or TC-1.
- The first existing candidate consumes the response even on veto. A reservation
  applies to one legal Sine Tone only after identity, freshness and support checks
  at execution. Gain lives in Tone and multiplies its final PCM once. Preserve
  it across Update, clone, representative reset and supported predictions.
- Positive PX-1 sources use chronological sample-major rendering for receipts;
  the default block renderer is unchanged. Analysis stores six notes per Voice;
  receipt buffers retain capacity, and boundary trace allocation requires reports.

### Known final expression (PE-1, §9.3.109)

`expressive_section` is initial-only authored form. Its candidate kernels live in
`scenario/expression.rs`; scripting validates the completed event stream, wiring
checks actual delivery hops and transforms the schedule once. Neutral calls use
ordinary section scope/events with no runtime expression. Nonzero unsupported
scenes warn and ignore the whole effect, preserving other controls. The initial
support is immediate Once without free rearticulation and non-sustained synchronized Coupled;
Flora, participation, sustained metric and rest are excluded. The fixed score
clock is private to generation; physical DSP, ecology, perception and memory do
not change clocks. Gain is applied once before Tone PCM branches. Reborn clocks
initialize independently. Do not feed authored endpoints to perceived closure.

### Tonal context

`core/tonal_context` owns the IPEM sensory-memory candidate and the authored
1-cent probe decoder. `AnalysisStream` owns continuous mixed/presentation state;
LOO observers clone complete pre-birth history and reset the TC epoch on live
ownership changes. A PCM gap invalidates that run. `follow_tonal_context` is an
initial-only, default-zero stepwise sustained pitch control. Pin one snapshot for
dwell and candidate/baseline rescoring; one unknown candidate disables the whole
selection term, while dwell falls back independently. Preserve the disabled
path's RNG and clocks. Tables exist only for enabled runs and are shared;
include construction memory and every LOO/retiring observer in cost reports.
Use the fixed C/NumPy fixtures for observation agreement and consumer decisions
for decoder acceptance. No preset adoption or modulation guarantee is implied.

### Shared harmonic rhythm (HRY-1, §9.3.113)

`harmonic_rhythm(N)` is an initial scene-wide author rule; omission/0 bypass it.
One sample-zero clock counts beat crossings using a remainder independent of N.
All Flora and birth-qualified Once/WhileAlive/Free/Rearticulate/threshold-zero
Voices consume the same ticks. Keep Flora private span/gap clocks and ecological
pace independent of N. Hold Flora pitch and sigma/window geometry between shared
opportunities; supported amplitude and joint normalization follow biomass each hop.
Voice audible-target holds are unchanged; support loss and terminal release win. Voice pitch time advances chronologically
once, with LOO ownership prepared before collection; no off-grid frequency Update.
Temporary range exits resume only at an opportunity, including same-pitch resumes.
Reject conflicting live pitch patches without dropping unrelated controls. N=4
in the audition is a fixture, not an adopted default. No authored harmony or
perceptual foreground classifier is implied.

### Heard periodicity memory (PS-1, §9.3.114)

`remember_pitch_set(w)` is an initial-only scene author rule, default 0 and
Experimental. The IPEM observation is a candidate; continuous-lag adaptation,
normalization, cumulative occupancy, peak proposals and scores are author rules.
One mixed habitat owner includes self; never train from planned pitches or clone
PS learning into LOO/listener observers. Preserve TC invalidation over gaps while
PS retains experience and starts a fresh observation epoch. Free HillClimb uses
legal peaks and the same snapshot for baseline and candidates, including ME/SQ
fallback. Omission/0 bypass observation, candidate changes and score arithmetic.
No fixed scale, octave folding, memory-time control or profile adoption is implied.

The PS continuous-lag evaluator batches four independent channels with
`fearless_simd::f64x4`, preserving temporal accumulation and final channel order.
Its per-level tests compare every coefficient bit against the retained scalar
evaluator; it does not lower the spline resolution or alter the memory rule.

### Endless observation reservations (author adoption, 2026-11-01 22:5x JST)

Endless scenes reserve shared onset habituation from run start, even without a
consumer in the initial prefix. Finite scenes retain the positive-consumer pre-scan.
For TC, `observe_tonal_context()` is an Author-rule header declaration before time
advances. It reserves mixed/listener TC state and the shared decoder from run start.
A positive `follow_tonal_context` placement in an undeclared endless scene is a
positioned script error. In finite scenes the declaration warns and is ignored;
placement pre-scanning still determines TC costs. V6/V8 must measure integrated
reservation costs; prior allocation census values do not certify the endless path
and require reacquisition for that configuration.

### Harmonic support valuation (HV-3)

- Support focus/conflict/related-novelty preferences are finite cursor weights,
  default zero (novelty nonnegative). Zero bypasses all consumer score/RNG changes.
- `core::harmonic_support` uses the existing H downward projection, including its
  lower halo. New inner products use log2 grid coordinates; only the silence gate
  uses the shared ERB mass floor. Timestamped p/M/C/D is support, not root probability.
- Observers publish first-order gC/gD and related-support k scans. Bodies integrate
  these at their partial positions using densities cached from their spectral
  self-report at birth/reconfiguration. Bodies without a self-report use a labeled
  single partial at the fundamental. This is local valuation, not mixed-PCM prediction.
  Movement requires the matching Voice/generation PCM observer;
  spawn uses mixed evidence and Flora lane choice uses its existing ownership.
- Keep habituation, ListenerTwin and Flora growth on their existing inputs.
  Support publication reuses two buffers; retained snapshots may require owned
  publication copies. Do not call the whole asynchronous pipeline allocation-free.
- GUI wiring publishes mixed-habitat support in every scene, including with all
  three preferences zero. This display-only reservation survives zero updates and
  gaps, without reserving temporal relations or LOO support. If no event can make
  a preference nonzero and no history is reserved, the projection is completed only
  when a GUI frame is built. Headless/offline and report-only wiring retain their
  existing support-enablement conditions.

### Harmonic temporal relations (HV-9)

- `follow_harmonic_relations(w)` and `follow_harmonic_continuation(w)` are Author rule
  cursor events: finite `[-1,1]`, default zero. Relations value support/departure among
  changing destinations; continuation values retaining/waiting/no-spawn versus acting.
  Add paired `tanh(difference/development_IQR)` consequences to existing native scores,
  retaining habituation and bodily costs; never replace scores by compatibility or a
  convex mixture. Unsupported paired columns are zero. With continuation zero, relations
  cannot change the baseline action class. Both zero bypass prediction/preview/new draws.
  Development scales use HV-8 calibration, floor 1e-6, frozen before acceptance.
  Weight changes retain memory. There are no key profiles,
  progression tables, chord labels or external harmonic training corpora.
- Timestamped mixed support and actual renderer source/onset/offset events feed
  the bounded temporal worker. Candidate previews use mixed or actual-PCM LOO
  baselines. Missing or stale current predictions are neutral.
- Previews add density to support amount and normalize it projectively; C/D use
  first-order gC/gD and M is additive. Preserve observer, time and coordinate identity;
  do not replace this with hypothetical mixed PCM analysis or power recompression.
- Categorical arrival/cadence retain the observation-error envelope. Separate predictive
  arrival/cadence use frozen conditional successor sample variance, with residual/scale
  and compatibility evidence. Alternative mappings of one successor are not independent
  samples; expired evidence and missing attributes cannot create tolerance. These
  records do not change consumer utility or certify a listener's sense of closure.
- Consumer choices keep existing candidate sets, opportunity clocks and random streams.
  Temporal zero branches before prediction/preview/RNG. Birth includes no-spawn;
  Flora includes hold. Runtime mechanism tests, scientific causal acceptance,
  declared-load timing and author audition are distinct records.

- Extend the retained Hmax bank only with new anchors. Retrieve bounded seeds through
  the square-root support index; generation and context attribution share the current
  resource chunk's proposal bank. Do not restore whole-history DP or prefix rescoring.
  A missing observed successor remains unknown. Expire index entries in one batch.
  Distinguish dense declared capacity, sparse live payload and allocated capacity.

- The revised bounded worker passed the recorded HV-7 four-Voice/two-Flora ABBA
  windows with zero audio deadline misses, consumer prediction misses and pending
  background work at audio end. This is declared-load evidence, not an arbitrary-load
  or full-retention-duration guarantee. Keep unavailable evidence neutral and counted.
  Collector records at a hop's right boundary stay queued until the next batch;
  expected query and background observation must use exactly the same record set.

#### Endless harmony observation reservations

Endless scenes publish vertical support scans from sample zero, including while all
three valuation weights are zero. The temporal observer is separately reserved by
`observe_harmonic_relations(max_sources)` before time advances. The positive integer
bounds simultaneous Voice and Flora lane sources, including retiring sources; its
ceiling is the existing structural-record capacity of 38,400, not a musical limit.
Both signed nonzero temporal controls require this declaration; missing or late
reservation is a positioned script error. Finite scenes warn and ignore the declaration,
retaining event pre-scanning for observer and source capacity. Observation does not
activate either valuation weight. The declaration is an Author rule and does not
change the existing 600-second rolling history or the supported event density.
