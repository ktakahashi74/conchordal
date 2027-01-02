# Changelog

## 0.6.12 — 2027-01-03

- The browser demo no longer suspends its audio device after a stop. In one record from
  iOS, a piece started about one second after a stop stayed silent. An idle device is
  now closed after ten seconds, and one that has stopped is replaced at the next start.
- While the browser holds the sound back, a press anywhere on the demo page asks for it
  again. Start begins the piece again if it has not sounded yet.

## 0.6.11 — 2026-12-31

- A louder attack now marks the head of a group for a body from `move_along()`. An
  attack was sized by its share of what is heard, which after a silence is nearly the
  same for every attack. It is now sized by the loudness that it adds. In music with a
  strong downbeat the bodies begin their groups there. Entrances plays differently.
- `gather_moves()` also works for notes of a set length, as with `cycles(1)`. It did
  nothing for them, without a warning.
- The guide says that `gather_moves()` passes repeats of a pitch too, not only moves to
  a new one. This is how it has worked since 0.6.8.
- The demo page lists Entrances first and opens with it.

## 0.6.10 — 2026-12-31

- Voices with the same `move_along()` value now move alike, whenever they enter. A
  Voice used to start its body anew at its entry and often began its groups at
  another place than the Voices already sounding. Entrances plays differently: its
  pitch changes gather in more of its performances, and also after the new Voices
  enter near the end. It attacks about as often as before.

## 0.6.9 — 2026-12-30

- Line layers its copies half as wide and more softly, with `spread(1/6)` instead of
  1/3. The few-Hz beating within each note is much weaker.
- A Voice that takes a pitch for consonance tunes its partials to the ones already
  sounding: at birth through `consonance()` or `respawn_consonance()`, and at every move
  by `seek_consonance()`. Until now it could miss the simple ratio by several cents, and
  partials that should coincide beat at a few Hz. Existing pieces change slightly.
  `at()`, `random()` and the other placements are unchanged, and `spread()` still adds
  beating on purpose.
- Colony keeps its newborns at least 210 cents from living Voices instead of 10, and
  they are born from 98 Hz up instead of 68. Low Voices beat against each other much
  less.
- Let Voices listen before they enter. With `listen_first(1)` a `metric()` Voice waits
  for an attack and enters on the next beat, and an `entrained()` Voice with
  `follow_rhythm()` and `move_along()` waits for the first arrival of its own part. The
  word is a candidate and does nothing unless a score calls it.
- The sample Heartbeat uses `listen_first(1)` and declares the smaller
  `st_andrews_lyddington` room, so it plays differently and drier.

## 0.6.8 — 2026-12-29

- Build with the current stable Rust instead of a fixed version, and refresh the
  dependencies.
- Keep a shown beat on the display, dimmed, while the listener still holds it. It
  appears from a confidence of 0.3 as before and now stays down to 0.08, so it
  drops out less often.
- Give Voices a moving body. With `move_along(w)` an `entrained()` Voice that
  follows the shared rhythm moves a body of heavy and light parts with the attacks
  it hears and takes its turns when a part arrives. With `gather_moves(w)` it keeps
  a moved pitch until more of that body arrives, so pitch changes gather every few
  seconds. Both are candidates and do nothing unless a score calls them.
- Entrances uses both and a higher `move_on()`, so the piece plays differently
  from 0.6.7. Its Voices attack about as often as before.

## 0.6.7 — 2026-12-26

- Compute the auditory analysis with fewer operations. In the browser engine a hop
  of Entrances takes 40% less time, and one of Rain 37% less. Only rounding changes,
  but in long pieces it can lead a seed to another course.
- Count an iPad as iOS in the performance counters. Safari on an iPad names
  itself a Mac, so the demo page sends one flag for it and lists the flag among
  the counters.

## 0.6.6 — 2026-12-24

### Sound

- Read the beat from the attacks that are heard. The meter counted the ripple of
  held sounds as attacks, so the display showed about 200 BPM for every piece. The
  beat shown now also uses the tempo range of the score, and it is hidden while it
  is uncertain.
- Hold the tempo when Voices or Rain follow the beat that they make. They now act a
  little before the beat, by the delay with which they are heard.
- Voices, Flora and Rain follow this beat, so the bundled samples and the demo
  pieces play differently from 0.6.5. Their scores are unchanged.

### Scores and demo

- Replace Weave with Entrances as the fourth piece of the live demo. It uses the
  three new words below, moss, lichen and rain.
- Move the attacks of Voices toward moments that fit the rhythm heard from all
  sounds in the habitat, with `follow_rhythm(w)`. Voices of different rates share
  one time and keep their own rates. This word and the next two are off by default.
- Let a settled Voice leave for another consonance peak at a chosen rate, with
  `move_on(rate)`. `temperature()` alone moves it only onto worse pitches.
- Extend a held Tone when the next attack would repeat its pitch, with
  `tie_repeats(p)`.
- Rename the report field `flux` of the `flora` record to `salience`, the share of
  the heard loudness that is new.

## 0.6.5 — 2026-12-23

### Sound

- Propose pitches on the heard subdivision, or on the beat when no
  subdivision is heard. Proposals used to fall half a cycle away. Samples 05
  to 09 and 11 sound different.
- Return a quiet held Voice to its full level after a pitch move. Samples 05,
  07, 08, 09 and 11 sound different.
- Scale `flow()` intervals with `intrinsic_rate()` over its whole range. They
  were limited to 0.035–4 s.
- Keep the seat open when `respawn_min_consonance()` refuses a replacement, and
  try again after about two seconds.
- Choose founder and replacement pitches of a `site()` Population in the field
  heard at that site.
- Keep Rain at its rate when `follow_meter()` has a very large focus. Rounding
  changes the later course of `Rain`.
- Keep the declared length of `endurance()` for lives of an hour or more.

### Scores and rendering

- Fail `conchordal-render` after a script error or an interruption. It keeps the
  previous WAV and names the partial file. One Ctrl-C still ends the render with
  its release fades.
- Exit the instrument with an error status after a script error. The performance
  still plays on.
- Stop evaluating a finite score that never ends, and point at the loop. The
  limit is 2 million actions or a billion operations. Use `endless()` for an open
  performance.
- Report errors and warnings as `path:line:col: message`, at the statement that
  failed. Print the warnings that arise after an endless performance starts.
- Accept a finite script that ends with an expression.
- Reject numbers that are not finite. Warn when a value is outside its range and
  name the value used. `sustain_drive()` now stops at 1e12.
- Warn about Population words that have no effect.
- Write `spectral_history` records only with `--report-spectral-history`. They
  made up most of a report.
- Keep the finished runs of an interrupted Atelier trial and resume it.
- Fit the window to small screens. Run a GUI without audio at the pace of the
  score. Colour the log only on a terminal and honour `NO_COLOR`.

### Live demo and site

- Reuse one audio device for every performance, so that Repeat no longer hangs in
  Safari. Hold a performance that the browser interrupts, and continue it from
  the same place.
- Say once when the device cannot compute the performance in real time.
- Let swipes and Tab leave the embedded display. Do not take the keyboard focus
  on load.
- Keep the files of the previous release for a page left open across a
  deployment. Ask for a reload when a file is missing.
- Count audio interruptions in the performance counters. Accept only well-formed
  records from the site itself.
- Load the Home page from the site alone, at about 0.4 MB instead of 1.6 MB. Give
  the Japanese Home page a Japanese title and description.

### Evaluation and maintenance

- Run the beta evaluation without a configuration file and print why a case
  failed. Remove `--timing synchronized` from `evaluate_rt.py`, and the finished
  `evaluate_stage2.py` campaign.
- List every report record in the guides. Mark the settings that need a research
  build and give the default output gain of each room.
- Remove finished acquisition tests and their hooks from the source.

## 0.6.4 — 2026-12-19

- **Atelier compatibility.** New trials use schema 2. Use v0.6.3 to read
  schema 1 trials, or rerun them with v0.6.4. For a named choice, use
  `decide DIR --variant NAME --note TEXT`. For a blind choice, use
  `decide DIR --audition ID --pick LABEL --note TEXT`.
- Pin the renderer and scores for each Atelier comparison, verify trial
  artifacts before use, and protect score and configuration files from
  conflicting output paths.
- Apply `parallel()` edits to shared handles in score time. A later release
  preserves earlier updates, and an override cancels subsequent ramp steps.
  A placement after a valuation change at the same time uses the new field.
  Voice onset responses now follow live `leave_self_out()` changes.
- Keep automatic release tails out of the last section and exclude normal
  shutdown from Atelier extinction counts. Bound a finite performance's
  profile by the shorter of its duration and the requested limit.
- Preserve the final display snapshot when browser playback ends and keep
  timing counters aligned during long performances. Use the engine and GUI
  from the same release. The display packet format has changed from 5 to 6.
- Reduce score copying and repeated searches during rendering. Align gate
  statistics with the display at hop boundaries. Update the English and
  Japanese Rhai guides and report evaluation tools.

## 0.6.3 — 2026-12-12

- Require WebGL2 for live demo playback. If the display loses its WebGL2
  context during a performance, stop the audio, cancel repeat and prompt
  the listener to reload the page.
- Keep a delayed audio device shutdown from ending the next performance.
  Count both stereo channels in local playback diagnostics, counting each
  frame once.
- Mark both 12-second absences of the melody in `Line`. Clarify the English
  and Japanese listening notes for `Colony`, `Line` and `Weave`.
- When performance reporting is enabled and playback fails, include the
  error message in both the preview and the submitted report.
- Check the selected release archive and play the built demo before
  deployment. Limit Pages write permissions to the deployment job.

## 0.6.2 — 2026-12-10

- Flush decaying `f32` states in the auditory filterbank, spectral reassignment,
  density normalization, modal resonator bank and oscillator envelopes before
  they enter subnormal range, eliminating x86-64 WebAssembly SIMD128 stalls
  while preserving native/Wasm SIMD bit-identity and conformance.
- Trim the demo pieces' `output_gain()` to keep pre-limiter headroom across room
  and dry playback (`Line` `9.0` to `2.0`, `Rain` `9.0` to `5.0`, `Colony`
  `-0.5` to `-2.5`), and add a bounded demo headroom regression test.
- Move keyboard focus on the live demo page from Start to Stop once playback
  begins, and back to Start when playback stops.
- Parse iOS Safari, Chrome, Firefox and Edge user agents in the demo counter
  worker (`web/metrics-worker/`).
- Split the Ubuntu CI `research`, `profile-and-scripts` and three-platform build
  jobs to run in parallel.

## 0.6.1 — 2026-12-07

- Replace the 5 Hz vibrato and the 8-sample pink jitter of harmonic bodies with
  a 1/f pitch fluctuation: six piecewise-linear zero-mean octaves spanning about
  0.09–2.9 Hz, held on 64-sample age blocks. `motion(cents)` sets its depth in
  cents RMS on harmonic founders and live Populations (default `0`); `noise()`
  uses `24.5`. Scripts that use neither `motion()` nor `noise()` render
  bit-identically.
- The demo piece Weave uses `motion(0.5)`.
- The demo piece Colony starts eight Voices instead of sixteen, with
  `output_gain(-0.5)` instead of `-3.0`. Line raises its sustain from 0.25 to
  0.55 and declares `room("both", "r1_reactor_hall")` instead of
  `st_andrews_lyddington`.
- Drop the demo page's Full screen button where the browser offers no element
  full screen (iPhone Safari), instead of reporting an error on press.
- Build with Rust 1.100.1. `libm` is now a dependency of the `research` feature
  only.
- Pin the third-party GitHub Actions to commits and check the Binaryen download
  of the demo build against its published sha256.

## 0.6.0 — 2026-12-07

- Reduce the samples from eighteen to eleven and renumber them in the order of
  the chapters of the Rhai guide; `samples/README.md` and the guide's Curated
  Samples page list them by chapter. The set is kept small for now because a
  published sample is hard to withdraw. Removed: `03_gravity`, `05_settling`,
  `06_bells`, `13_three_windows`, `14_stone_and_wire`, `15_folded_air` and
  `16_open_court`. With them `measure_accent()`, `modal_table()`,
  `stiff_string_modes()`, `rest()`, `gate_snap()` and
  `articulation_persistence()` appear in no sample; `reattack_above()`,
  `proposal_interval()` and `leave_self_out()` appear only in the demo pieces.
  Old to new: `04_tension` to `06`, `09_rain` to `09_flow` (renamed because it
  uses `flow()`, not the Rain inhabitant), `10_generations` to `05`,
  `11_autumn_cycle` to `10`, `12_emergence_and_resolution` to `11`, `17_flora`
  to `03` and `18_rain_on_glass` to `04`; 01, 02, 07 and 08 keep their numbers.
  The renumbering changes no sound: seed-21 renders of the renumbered scripts
  are identical before and after. The scene-wide meter settings of samples 7,
  8, 9 and 11 moved from inside `section()` to the top of the script.

- Reduce `samples/research/` from 100 scripts to 26: the assays that a test or
  an evaluation script reads, and the documented Hereditary Adaptation set.
  Removed: the 65 comparison points behind the demo pieces (`demo_p1*`,
  `demo_rain_*`), `temporal_scaffolding_{off,shared,scrambled}` (the shared and
  scrambled scripts rendered identical audio in the current engine),
  `flora_basin_{slow,fast}`, `brain_seq_authored_event`,
  `consonance_field_control`, `drift_flow` and `hillclimb_stable_convergence`.
  All of them remain in the git history. No bundled script now calls
  `scaffold_off()`, `scaffold_shared()` or `scaffold_scrambled()`.

- Compile the candidate-layer and harmonic-extension words only with the
  `research` feature: `listener_profile`, `expressive_section`, `dwell`,
  `phrase_boundary`, `follow_tonal_context`, `observe_tonal_context`,
  `melodic_continuity`, `follow_own_sequence`, `remember_pitch_set`,
  `set_support_focus_preference`, `set_support_conflict_preference`,
  `set_related_novelty_preference`, `follow_harmonic_relations`,
  `follow_harmonic_continuation`, `observe_harmonic_relations` and
  `tail_roughness_aversion`. All defaulted to zero, so pieces that do not use
  them sound the same. Default builds report them as unknown functions;
  `harmonic_rhythm()` and the GUI Harmony display remain in every build. The
  browser engine is 7% smaller. The library, web and wasm32 builds now compile
  without warnings.

- Add the demo piece Colony: sixteen sustained harmonic Voices start at 237 Hz,
  one every 0.4 s, and are replaced under selection across 68–824 Hz. The score
  uses the body's default sustained phonation with `endurance()`, `recovery()`
  and `consonance_viability()` for continuous energy drain, recharge and death.
  `respawn_spacing(cents)`, neutral at zero, keeps `respawn_consonance()`
  replacements apart from living Voices: it prefers consonance peaks at least
  that far from every living Voice and displaces a replacement only when no such
  peak exists; Colony uses 10 cents. Under `harmonic_rhythm(N)`, replacements
  enter one per shared opportunity, after hearing the previous replacement;
  departures are not delayed (ledger §9.3.144, §9.3.148, §9.3.149, §9.3.153).

- Add the demo piece Weave: five sustained harmonic Voices start on consonance
  peaks in 330–622 Hz and move, each in its own `flow()` time, to the consonant
  pitch each hears without itself, avoiding neighbours. Its three sections
  raise and lower the search temperature.

- Make `respawn_consonance()` draw peaks within the `respawn_settle()` range
  instead of the founders' placement range. A founder at one fixed frequency
  previously sent replacements across the whole Voice range. Random and
  hereditary candidate rules are unchanged (ledger §9.3.148).

- Show a load gauge at the right of the GUI header, in the native GUI and the
  browser demo: the mean processing time per hop as a percentage of the
  real-time budget, with a bar and a mark for the recent peak. Hovering shows
  the times in milliseconds and the slow-hop count.

- Show the GUI's peak level, level meters and waveform, and the engine's peak
  warnings, after the output gain. Previously they read the mix before the gain,
  so a piece with a negative `output_gain()` appeared clipped while its output
  was not.

- Keep the meter's established beat period. A recurring lag replaces the beat
  only when it matches at least three more onsets of the 4.06-second history than
  the beat does (one more for a refinement inside the beat's window) and exceeds
  chance coverage at the heard onset rate; otherwise only phase is corrected.
  The shared production meter, Flora, Rain and the listener's tempo display all
  use the repaired estimator (ledger §9.3.145, §9.3.149).

- Unify Voice timing, Flora, Rain, felt-beat observation and T2 on one meter driven
  only by acoustic flux, replacing commanded onset drive and a separate Flora
  meter. Remove the script words `brain`, `rhythm_freq`, `rhythm_reward`,
  `rhythm_coupling_vitality`, `pulse`, `pulse_lock`, `adaptive_duration`, `social`,
  `once`, `repeat` and `steady`. Choose one of `metric()`, `entrained()` and
  `flow()`, or leave timing unspecified for continuous sustained sound
  (ledger §9.3.149).

- Resolve Population builders by independent axes at placement, rejecting
  conflicting choices on one axis. Replace the removed `pitch_apply_mode()` and
  `rearticulate_above()` with `glide()` / `glide(tau)`, `gate_snap()` and
  `reattack_above(cents)` on Populations, and `glide()` / `reattack()` on Flora.
  Timing, `sustain()`, `cycles()` and `rest()` resolve independently of builder
  order (ledger §9.3.149).

- Replace Flora's `tone("sine" | "resonant")` with `sine()` and `resonant()`;
  using both on one FloraSpec is a script error. The sound is unchanged. The
  English and Japanese Rhai guides open the concepts with a Habitat and
  Inhabitants chapter, give Rain its own chapter, and state what each placement
  word chooses for a Population (founder pitches) and for Flora or Rain (the
  occupied extent).

- Add stepped live parameter curves with `ramp(from, to, over)`, `.linear()`,
  `.exp()` and `.step(seconds)`, and array release with `release(handles)`.
  A later patch on the same parameter, release or scope exit cancels pending
  curve steps. Add argument-free enabling forms of `leave_self_out()`,
  `leave_drops_out()`, `objects_follow_drops()` and `residual()`
  (ledger §9.3.149).

- Add `conchordal-atelier` for multi-seed trials, blind auditioning and bit-exact
  WAV identity checks across revisions. Rewrite the English and Japanese Rhai
  guides around the current composing surface, with rhythm, memory and form,
  Flora and Rain examples; keep API references generated from the documentation
  registry. Rewrite the public technical notes around the implemented engine
  (ledger §9.3.149).

- Replace the GUI's Sound bodies bars with a Habitat panel showing Populations,
  Flora and Rain as points and ground/canopy bands over the habituated field.
  Fold the score plot by default and show roughness as text instead of a progress
  bar. Runtime telemetry includes Rain counts and keeps interval births/deaths
  separate from the GUI's lifecycle totals (ledger §9.3.150). The legend names
  each group by the score line of its `place()` call and the variable passed to
  it, read from Rhai's parse of the score (`moss L18 (9)`; `Flora L18` when the
  spec is built inline); placements from one line, such as a loop, form one entry,
  and each call site keeps one colour for the whole performance. The demo page
  numbers the score's lines. The display wire is version 5.

- Use one sample-counted linear gain ramp for Flora and Rain. Flora retains its
  existing ramp; Rain now uses a duration rounded up to a whole sample and a
  closed-form value instead of accumulated increments. Rain pieces can change
  as small rounding differences feed back through habitat sound
  (ledger §9.3.150).

- Replace uniform-partition room convolution with four-stage non-uniform
  partitioning, real FFTs and SIMD. Synthesize Flora in 64-sample segments over
  active lanes, retaining its per-sample sum order. Without sites in `room("both")`,
  share the presentation room's result while both dry buses match bit for bit;
  the first difference copies its state and starts independent habitat convolution.
  Room rounding changes can alter pieces whose ecology hears the reflections
  (ledger §9.3.151).

- Remove the NSGT. Flora and site resource power, spectral history and temporal
  observation taps now read linear power projected from the auditory filterbank.
  Remove the GUI's raw NSGT power view and the `analysis.kernel_align` setting;
  `[analysis].nfft` remains the analysis warm-up and temporal-tap window.
  Flora pieces can change because their resource measure changes
  (ledger §9.3.151).

- Share stream analysis with self-exclusion observers whose input has matched
  the stream since birth, while it supplies everything they request. Before the
  first differing hop or a gap/reset, copy the state and continue independently.
  This avoids separate analysis for sources that have not sounded yet
  (ledger §9.3.151).

- Build browser engine and GUI WASM with one codegen unit and abort-on-panic.
  The browser build script runs an optional `wasm-opt -O3` pass when installed;
  release-asset CI installs Binaryen and checks SIMD support (ledger §9.3.151).

- Keep a Voice's own-sound history only when its timing reads participation,
  render steady oscillators in 64-sample slices, and use SIMD for groups of
  fewer than eight partials. Output is bit-identical (ledger §9.3.154).

- Perform the committed demo scores unchanged and remove the Room toggle. Line
  declares `room("both", "st_andrews_lyddington")` and Weave
  `room("presentation", "st_andrews_lyddington")`; Rain and Colony use the
  default presentation room.
  Honor Global Privacy Control on entry, remove old stored opt-ins and store only
  an opt-out. Show the exact counter record that is sent, including the ending
  and any separately approved hardware report. Reject malformed counter records
  and bodies above 16 KiB of UTF-8 bytes. Include browser-GUI dependencies in the
  generated third-party notices (ledger §9.3.148; demo-site design §5.6–§5.7, §8).

- Check the WASM engine wrapper in CI and add web script syntax and counter
  endpoint checks. Site deployment builds without a demo only when no tag is
  pinned; failure to fetch or unpack a pinned release archive fails the job and
  leaves the published site intact (demo-site design §5.7).

- Replace inhabitant-kind branches in core observation and placed-source runtime
  loops with explicit requests, opaque owner keys and a common lifecycle contract.
  Reuse timing primitives, Voice lifecycle/execution state and a recycled tone pool
  (ledger §9.3.149, §9.3.150).

- Harmonic pitch fluctuation now preserves partial and unison ratios across
  restrikes and overlapping releases of a Voice generation. Add the optional
  placement method `harmonic().attack_noise(db)` for a seeded 15 ms attack
  burst. The burst follows strike strength and decays independently of the ADSR.
  The demo piece Line uses it on its line at -12 dB.

- Add an acoustic room, defaulting to `presentation` at 48 kHz and dry at other sample
  rates; `room("off")` disables it. `room("off" | "presentation" | "both")` in a
  score, or `[room] mode` in the config, selects dry mono, stereo reflections heard
  only at the audience, or reflections heard by the ecology as well (`both` needs a
  finite score). The default reflected field is synthesized from published York
  Minster measurements (band T30, direct-to-reflected ratio, onset and length); no
  recording is distributed. `room(mode, kind)` or `[room].kind` chooses `york_minster`
  (default), `maes_howe`, `st_andrews_lyddington` or `r1_reactor_hall`. The right
  channel is a second random field matched to diffuse-field binaural coherence.
  `site(x, y)` gives a placement fixed coordinates in metres in a finite offline
  score; without sites, `presentation` places sources 12 m from the audience or
  at the measured distance if shorter. Wet modes require 48 kHz, and sites require
  a finite offline render with `conchordal-render`. With the room off, ecology,
  listener and output before gain are unchanged bit for bit
  (ledger §9.3.146, §9.3.147).

- Make the default output gain follow the room. Off is now +4.0 dB (was +4.5 dB,
  recalibrated on the current samples). York Minster uses -5.0 dB for
  `presentation` and `both` with sites, and -10.5 dB for `both` without sites.
  The other rooms use their presentation calibration for both wet modes:
  Maes Howe -0.5 dB, St Andrew's Lyddington -6.5 dB and R1 Reactor Hall -11.0 dB.
  An explicit `[audio].output_gain_db` still wins, and the scene's `output_gain()`
  adds in dB. Dry pieces play 0.5 dB quieter (ledger §9.3.146, §9.3.147).

- Change the default habituation drive to `channel_p`: the modeled listener now tires
  only where sound was actually heard. The former default, `root_projection`, also
  eroded silent places harmonically related to the sound, the reverse of the
  distance fall-off reported for auditory adaptation (ledger §9.3.140). Every
  consumer of the eroded consonance views changes: Voice pitch choice, `dwell`,
  Voice spawn placement, Rain, body metabolism, the listener and the GUI display.
  Existing pieces sound different. Set `drive = "root_projection"` under
  `[psychoacoustics.habituation]` to keep the former behavior, which is unchanged
  bit for bit; `channel_q` is a research alternative. The state law and its
  constants are unchanged, and no script word was added.

- Add experimental `respond_to_onsets(w)` for Flora and Voice, neutral by default.
  A Flora speeds its ecological time after attacks heard outside its own partials;
  a Voice brings its next pitch proposal forward after attacks heard without its
  own sound (requires `leave_self_out(true)`). Births and moves stay on their
  existing opportunities, and no random draw is added (ledger §9.3.138).

- Add experimental Rain words, all neutral by default: `leave_drops_out` reads a
  field without the Rain's own impacts, `objects_follow_drops` lets a silent object
  take the pitch of the impact that strikes it, `ring` lets impacts on more
  consonant places ring longer, and `follow_meter(focus)` gathers impacts where the
  meter heard in the habitat expects them without adding any. The impact pool grows
  from 64 to 256 slots; scenes that never filled 64 render identically
  (ledger §9.3.139).

- Smooth Flora amplitude transitions. A live `amp()` now glides over the Flora's
  `fade()` seconds (at least 80 ms), and a lane older than 80 ms reaches each new
  target linearly over 0.5 s; births keep their slew. Flora scenes sound different
  where lane amplitudes were redistributed in a few milliseconds.

- Make `spread` the amount of unison layering. With `unison(n)` above one, a copy at
  relative offset u now has relative amplitude `spread^|u|`, and the squared weights
  sum to one. With an odd count a small spread gives narrow, shallow layering around
  the centre copy; an even count has no centre copy, so its central pair keeps equal
  weight. Spread 1 gives equal copies, now power-normalized instead of
  amplitude-normalized, so layered bodies keep their mean level of incoherent copies
  (they were about 4.8 dB quieter with three copies); short-window level and peaks
  still depend on phase. Single-copy bodies are unchanged bit for bit.

- Add research-only felt-beat settings, off by default: the `[analysis.felt_beat]`
  observer (expected beat phase and its precision from habitat audio), the header
  declaration `observe_felt_beat()` for endless pieces, and `syncopate(w)` on
  explicit `metric()` Voices, which skips or displaces onsets where the beat is
  already certain. Grouping above the beat is not implemented (ledger §9.3.141).

- Add the live demo page (`/demo/` and `/ja/demo/` on conchordal.org, in English and
  Japanese). It performs the
  pieces in `samples/demo/` in the visitor's browser, shows the whole score being
  played, and keeps no recording. Publishing a release builds the demo from its tag
  and attaches it to the release; `web/src/data/demo-release.json` chooses the
  release the site serves; `tag: null` builds the site without a demo page. A
  pinned archive that cannot be fetched or unpacked fails deployment. The page
  sends one playback-counter record per performance to a Cloudflare Worker, with
  a notice and an off switch; sound and anything made from sound are never sent.
  The browser player now starts with 2 s of lookahead and doubles it after a
  dropout (up to 8 s), and reports per-stage and per-5-second hop times.

- Restore CI on all three platforms. The obsolete no-default all-target check,
  added when the default feature only selected wide SIMD, is replaced by core and
  `web` library checks; tests and binaries need the default `native` feature.
  The x86-only filterbank lane path is compiled out on other architectures, and
  a scripting test escapes Windows temp paths inside Rhai string literals.

- Separate the autonomous Voice pitch range (approximately 29.989–8000 Hz) from
  the provisional auditory grid (approximately 20.015 Hz–12.5 kHz at 32/44.1/48 kHz).
  Lower sample rates select the largest filterbank below Nyquist, retaining the
  16351 Hz minimum. Flora, analysis and listener fields use the wider grid;
  explicit placement and respawn policies retain their existing meaning. Keep
  A-weighting and the H/R/C laws unchanged, including the H root halo.

- Run the instrument in the browser. A new `web` feature builds the engine without
  threads, file system or audio I/O, and `StepEngine` advances the worker, ecology
  analysis and listener analysis one hop at a time. `crates/conchordal-web` plays it
  through a Web Worker and an AudioWorklet, and `gui/` draws the existing GUI with
  WebGL. Nothing in the browser saves or sends audio. Native output is unchanged;
  the browser build is not bit-identical to native (ledger §9.3.130).

- Remove the private Voice self-exposure term. A Voice's exposure to its own position
  acts only through the shared listener habituation, which already erodes its
  leave-self-out score; the other-Voice occupancy term is unchanged. Voices now hold
  a position across proposals instead of moving at almost every proposal.

- Add experimental `remember_pitch_set(w)`, neutral by default. Actual habitat
  periodicity supplies cumulative experience and legal peak proposals for free
  HillClimb Voices. IPEM observation is a candidate; memory and generation coupling
  are author rules. No scale, octave folding or listener-profile default is added.

- Add neutral-by-default `harmonic_rhythm(N)`: shared background change opportunities
  for all Flora and supported stepwise held Voices. Preserve local pitch selection,
  private rest clocks and ecological pace; retain release/support-loss precedence.
  This scene-wide initial author rule does not prescribe harmony or a measure length.

- Remove `follow_own_tonality(w)` and its tonal listener-profile weight. Its fixed
  Krumhansl–Kessler major/minor profiles are style presets, not generatively
  computed harmony, and fail the author's criterion for retaining such priors.
  Sequence learning, melodic continuity and heard tonal context remain available;
  sensory stays the default. The removed word now uses Rhai's ordinary unknown-function error.

- Extend optional `listener_profile("tonal")` with the melodic continuity audition
  weight 0.00076066292. Explicit values, including zero, override inheritance;
  unsupported final Voices remain silent. Sensory stays the default. Tonal context
  remains an individual axis because of table cost and approximation scope.
- Add initial `listener_profile("sensory" | "tonal")`. Sensory remains the default;
  tonal bundles provisional sequence, phrase and final-section expression
  audition weights. Explicit axes (including zero) win; unsupported consumers are
  silently skipped without widening their support. Author adoption remains pending.
- Add initial-only `melodic_continuity(w)`, neutral by default. A von Hippel (2000)
  candidate predicts pitch from committed self-onset range and mobility; explicit
  author rules estimate prefix statistics and score existing proposals. Known
  predictions replace movement cost and fixed-center gravity; unknown or failed
  predictions restore them. SQ-1 remains independent. Legal-pitch scoring, bounded
  execution histories and numerical support checks preserve the selection contract.
- Add opt-in `follow_tonal_context(w)` for stepwise sustained Voices. The IPEM
  sensory-memory candidate observes continuous PCM; an authored tabulated sine
  probe rescores existing pitches and couples to dwell. Weight 0 preserves the
  existing path. Birth, ownership changes and gaps retain explicit context
  availability; presentation and habitat observations stay separate.

- Label all scripting terms and AppConfig keys by mechanism evidence in the
  documentation registry, generated bilingual API references and function hover.
  Mixed terms distinguish principle inputs, candidate models (including pending
  source matches) and author rules. Add English and Japanese composer guides;
  disclosure tiers and existing defaults are unchanged. This metadata change itself introduces no listener profile.

- Add initial-only `phrase_boundary(w)`, neutral by default, for discrete
  sustained Sine Voices. The LBDM candidate analyzes six executed On events;
  author rules publish local boundaries and soften one later legal On without
  changing strength, clocks or release. Renderer receipts remain distinct from
  SQ-1 issuance records. Veto, expiry, cancellation and loss of support discard
  the reaction; unsupported final forms warn and ignore the word.

- Add `expressive_section(name, arch, ritard, callback)` for a known final interval.
  Candidate Todd intensity and Friberg–Sundberg timing curves are separated from
  authored gain and clock rules. Zero keeps the original path; unsupported scenes
  warn and ignore the effect. Support covers immediate sustained Voices without
  timing or free reattacks, and finite `metric()` Voices, excluding Flora and
  participation (ledger §9.3.149).
  Gate durations follow the common score map; auditory and body time stay physical.

- Add initial-only `follow_own_sequence(w)` for stepwise sustained Voices, default
  zero. A fixed PPM-Decay candidate model learns executed self pitch intervals;
  an author rule adds positive follow after candidate generation. Sample-ordered
  execution records and paired counterfactual decisions distinguish learned sound
  from rejected targets. Glide and unsupported configurations warn and disable it.
  This does not learn rhythm or harmonic context, form phrases, or change defaults.

- Extend the shared production analysis grid down to 55·2^(−7/8) Hz
  (approximately 29.989 Hz), adding 84 low-frequency bins and four auditory
  channels. Runtime analysis, sample-rate validation, and body fallbacks use
  the same definition. H/R/C formulas and the 8 kHz upper bound remain unchanged;
  normalization and field-driven behavior can change across the whole grid.

- Flora now holds tonal and residual amplitude targets and their joint normalization
  between confirmed action opportunities, retaining slew and immediate support-loss
  exits. Unknown, stale or unconfirmed timing continues to update each hop.
  Faster-than-beat ecological renewal uses confirmed subdivisions (ratios 2–4)
  without resetting beat phase. Ecology and retirement saturate at one renewal
  per nominal opportunity, replacing the previous per-hop cap. Span/gap transitions
  retain beat crossings. Flora sound changes under these adopted rules.

- Flora adds initial-only `rest_on_habituation(w)` (default 0). Positive weights
  reuse the shared acoustic attack history to alternate spans and gaps. Exit uses
  tonal target-power-weighted habituation; all lanes retire at a private beat
  crossing while ecology continues. Return waits for every tail and private
  recovery, then permits births at a crossing. Reports identify Flora span/gap
  transitions; zero weight preserves the previous audio and report.

- Flora adds initial/live `glide()` and `reattack()` (replacing the removed
  `pitch_apply_mode()`). Glide remains the default. Reattack holds each tonal
  lane's pitch through retirement and replaces it when its peak moves beyond the
  50-cent claim radius, using existing beat opportunities and tails. Live changes
  preserve sounding lanes. Combining both modes on a spec is an error
  (ledger §9.3.149).

- Flora adds initial and live `pace(k)`, default 1, to scale ecological time relative
  to its private beat clock. Growth, spread, seeding, recovery, consumption and
  retirement share the multiplier. Beat opportunities, birth slew and macro fade
  retain their clocks. Pace retains the 1/64 finite-retirement minimum with no cost-based upper
  bound; ecological time now saturates at 10 seconds per nominal opportunity. The composer owns
  whole-scene real-time cost. `rest_on_habituation(w)` and `dwell(w)` accept
  finite nonnegative weights above 1 without changing their laws.

- Flora now removes its actual own habitat PCM by default before computing growth
  consonance and seed harmonicity, sharing the subtraction with external resource power.
  Other Flora remain audible. Base views retain the mixed landscape's current
  kernel and sigmoid parameters; reports expose the consumed scans. Placement
  still uses mixed density mass before own sound exists. Presentation-only Flora
  reads mixed C/H without an H/R observer. Analysis gaps retain the existing
  runtime stop rule, with no mixed fallback for own-excluded observations.
  Initial-only `flora().leave_self_out(false)` selects mixed growth/seed C/H
  without an H/R observer, retaining resource-power self-exclusion. Flora defaults
  to true and Voice to false: Flora's many partials can sustain their own lattice.

- Initial-only `dwell(w)` slows free `seek_consonance()` pitch proposals while the
  current habituated environment level is high. A separate weighted phase leaves
  adaptation in real seconds and preserves existing movement costs and legal
  onset decisions. Default zero retains the previous behavior. Reports include
  proposal clocks, environment source and terminal state. This is an author rule,
  not a model of tonal stability or motive formation.

- Initial-only `rest_on_habituation(w)` adds probabilistic spans and tail-aware
  pauses to explicit sustained `metric()` / `entrained()` / `flow()` Voices.
  Habitat PCM supplies shared attack habituation; executed private attacks govern
  return.
  Existing opportunities and vetoes remain in force. Default zero allocates no
  observer or private random stream. Reports include state transitions and the
  shared scan. Recovery excludes front-end restart transients using the existing
  analysis window, band boxcars and filter-derived settling times.

- Every Flora now uses the existing T1 beat-opportunity rule. The shared habitat
  audio-only meter runs from scene start whenever Flora is placed; each Flora has
  its own confidence-weighted clock. Unknown, stale or unconfirmed observations
  retain continuous allocation and basin pace. `FloraSpec.metric` and
  `flora().metric()` are removed. Birth slew, finite retirement, resource laws and
  routing are unchanged. The old T0/T1 research pair is archived in history;
  the remaining basin pair compares tempo priors under the new default.

- Auditory validation retains the V2 consumer tools and ordinary conformance
  tests while removing completed one-shot acquisitions. V3 onset and V4 history
  checks now run as ordinary tests without writing acquisition artifacts.

- Runtime wiring computes filterbank power only for reports, temporal observation
  taps and resource consumers, and spectral history only for reports. The GUI no
  longer requests power. Listener streams skip it without a report or listener-side
  temporal tap.
  Auditory H/R/C and gap recovery retain their existing rules (ledger §9.3.151).

- Listener stability and resolvability now aggregate components defined by local
  mass maxima. Adjacent bins representing one component no longer offer an
  internal resolution move. Evidence thresholds, movement costs and tension
  coefficients retain their values. The validation fixture compares stable,
  resolved and settled tension with the tension cluster, accounting for audible
  upper partials that the former input pruned.

- H/R perception now uses a causal complex auditory filterbank (bandwidth factor
  1/4), channel-dependent hop boxcars, reassigned power and critical-band
  loudness compression. Self-exclusion uses the same auditory front end; resource
  consumers and spectral history use its linear power projection.
  Full-hop boundaries and sample-rate validation apply before analysis. Reported
  loudness and roughness values follow the new density; configuration adds no keys.

- All Flora derives ecological pace from the shared heard meter, falling back to
  the tempo-basin center (2 Hz by default) without a confirmed beat.
  All retiring lanes use a finite metabolic tail, bounded by macro fade;
  explicit `fade(0)` remains immediate. Independent `rate`
  and `renewal` methods are removed. Research assays use tempo priors, changing
  former growth-only comparisons into whole-ecology pace comparisons. Sample 17
  uses the 2–4 Hz basin for its sustained scene.

- Flora lowers its fixed Allee half-saturation density from 0.576 to 0.144 mass
  per octave, reducing the growth barrier for small biomass. Seed rain, rate,
  ecological pace and beat opportunities retain their existing rules.

- Flora resources now consume other habitat sound as well as their own latent
  biomass. Each instance subtracts its actual habitat PCM before power analysis;
  growth C/H are also self-excluded by default. Power uses a fixed nominal sine
  reference of 0.03, with the auditory filterbank's linear power projection and
  existing band integration. Unknown windows retain resource state or timestamped
  consumption.
  Resource and lane telemetry expose depletion and lifecycle changes. Temporal
  opportunities follow the shared habitat meter; no seed or Allee constants change
  (ledger §9.3.151).

- Bundled samples set per-scene playback gain with `output_gain(...)`, measured
  across seeds 21–23 at the then-default +4.5 dB config gain. Values move average
  integrated loudness toward -23 LUFS within the existing 0.98 sample-peak
  ceiling, rounded toward zero in 0.5 dB steps; the samples retain fresh seeds.

- Rhai `output_gain(db)` sets scene-wide playback gain (default 0 dB; last
  declaration wins). It adds to `[audio].output_gain_db` immediately before the
  instrument/WAV output limiter. Analysis, listener, ecology and JSONL bus records
  keep their original levels; GUI peaks, meters and waveform include the gain.
  Invalid or unrepresentable gains report the declaration position.

- `[audio].output_gain_db` applies fixed playback gain immediately before the
  output limiter in both the instrument and offline renderer. Ecology, listener
  and JSONL bus records retain the original bus levels; GUI peaks, meters and
  waveform include the gain. The original +4.5 dB default was calibrated
  from the peaks of all 17 bundled studies across three seeds, below the 0.98
  peak-limiter ceiling; current defaults follow the room. Set it to `0.0` for no
  config gain.
  With +4.5 dB and seed 21, research runs `hereditary_adaptation_heredity_selection` / `temporal_scaffolding_shared` recorded maximum limiter reductions of 1.832700 / 3.741124 dB, respectively.

- Voice self-exclusion now subtracts each Voice's actual habitat PCM before the
  shared auditory filterbank and H/R/C pipeline. Pitch movement and environment
  viability reuse the same frame and the usual habituation. Observers retain the
  complete mixed history before birth, then follow Voice identity and generation.
  All registered Flora cases, including nearby residual sound, are assertions.
  Production spectral ownership, residual redistribution and the Flora-only
  analysis stream are removed; the existing shared silence floor is unchanged.
  Source capture and per-Voice analysis reuse scratch; publication still allocates.
  The A-to-B comparison (spectral ownership at `af8b6b0` to PCM self-removal at
  `b59a830`, seed 21 for top-level samples) confirms changed WAV and telemetry for
  `08_murmuration`, `13_three_windows` and `16_open_court`; their scripts are unchanged.
  Earlier redistribution and shared-floor comparisons, recorded at `05d9d37`,
  also changed `10_generations` and `12_emergence_and_resolution` against their
  `a30b44c` captures, and `14_stone_and_wire` and `15_folded_air` against their
  `a02e529` captures. Those comparisons used matching scripts, configuration and
  seed 21; the four are historical differences, not newly acquired A-to-B differences.

- Flora adds an Experimental composition mode: spectral biomass grows over the shared
  consonance landscape, with sine or resonant tones and optional residual sound.
  It coexists with Populations through sound alone. Its consumer–resource dynamics
  are authored rules. Sample 17 demonstrates the mode; the Rhai Book documents it
  in English and Japanese.

- Flora grows and seeds from the base consonance field and density mass before
  habituation. Its consumer–resource depletion supplies its band fatigue; Voices
  and the listener retain habituation, including the drive from Flora's sound.
  Residual band noise is now off by default; `.residual(true)` enables it.
  Research assay templates explicitly retain their residual-on configurations.

## 0.5.0 — 2026-10-18

### Composer-facing

- `steady()` offers private, regular opportunities; acoustic context selects sound or skip without shifting the grid.
  It joins `entrained()`, `flow()`, and `metric()` as a timing preset.
- `intrinsic_rate(hz)` sets the founder bodily rate for entrained, steady, and flow timing; omission retains 2 Hz.
  Metric Voices instead start at the final scene tempo-basin center, with independent phases before beat confirmation.
- Explicit `sustain()` combines with acoustic participation or metric synchronization in either builder order.
  A living Tone can continue across withheld opportunities; the initial Hold onset remains immediate.
- `pitch_apply_mode("rearticulate")` supports attacks at adopted pitch targets and live pitch-mode changes.
  `rearticulate_above(cents)` measures net distance from the last sounded onset; its default is zero.
- Sustained participation defers GateSnap targets until a sounded opportunity; bounded Rearticulate slides small moves and defers large ones.
  Finite note lengths and `rest()`/`rest(periods)` support gaps measured from completion of all Tone tails.
- `articulation_persistence(p)` retains a private Base/Connect policy for eligible free-pitch sustained Voices.
  It requires Rearticulate and a positive movement boundary; the initial, template-inherited value defaults to zero.
- `tie(p)` probabilistically extends pending-free opportunities in free-pitch sustained GateSnap/Rearticulate.
  Omission is zero for participation and one for metric synchronization; explicit `tie(0)` requests repeated beat attacks there.
- `at(freq)` sets only the initial position when a Free-pitch spec explicitly retains `seek_consonance()` intent.
  Other `at()` placements keep fixed pitch.
- Samples 13–16 add Three Windows, Stone and Wire, Folded Air, and Open Court as composed scenes.
  Samples 1–12 remain capability demonstrations; sample 12 no longer supplies a dedicated beat carrier.
- Samples 08, 10, and 12 use rounded lifecycle constants; Generations uses `endurance(9.0)`.
- Rhai enums require exact lowercase canonical names; unknown names, aliases, whitespace, and case variants give positioned errors.
  Unknown `modal_table` names no longer silently select the harmonic table.
- Explicit `glide`, `pitch_core`, and `viability_scope` survive preset resolution regardless of builder order.
  Ineffective settings produce positioned warnings; generated API definitions include names, ranges, defaults, and hover documentation.

### Behavior

- Landscape habituation is enabled by default for ecology and listener analysis, eroding behavioral and spawn views under sustained activity.
  `enabled = false` under `[psychoacoustics.habituation]` restores the base views; the UI shows the un-eroded terrain.
- `set_roughness_aversion(w)` changes roughness valuation in consonance fields and spawn mass while leaving sensed roughness unchanged.
- Entrained and flow participation use causal external-audio context to choose near-due onsets, waits, or skips.
  Only actual onsets update onset-context memory; hold lengths follow the intrinsic period independently of cadence adaptation.
- Phonation invariant failures are reported without terminating the performance.
- `leave_self_out(true)` and `viability_scope("environment")` now remove only the Voice's own spectral share,
  estimated from each Voice's body projection, instead of the whole field at its partials; samples 08, 10, 12 and 13–16 sound different.

### Runtime and CLI

- `--compile-only` evaluates and validates scripts without starting audio or the GUI, and lists positioned warnings.
- `--wait-user-exit` enables waiting without a value; `--wait-user-exit=false` disables it.
- An explicit missing `--config` path is an error; only omission may generate a default `config.toml`.
  Unknown keys and invalid numeric values fail validation instead of falling back or being silently adjusted.
- Headless `--profile` writes hop timings and device counters; `conchordal-render --report` writes JSONL telemetry.
  The renderer's `--reserve-runtime-ids-through` keeps generated Voice IDs above a comparison's reserved range.
- Shutdown flushes reports/profiles once, joins observation workers, and propagates worker, callback, capture, and output failures to exit status.
  A stalled GUI closes after runtime cleanup; headless and offline runs skip UI snapshots.
- Output-underrun accounting starts after the first audio chunk, avoiding startup counter races.
- SoftClip preserves signals below its knee and stays below its ceiling; limiter meters retain interval maxima.
  `limiter` under `[audio]` selects the mode, defaulting to peak limiting; the `CONCHORDAL_LIMITER` override was removed.

### Analysis and DCC

- Acoustic onset recurrence corroborates an adaptive beat with integer-ratio subdivision and measure layers.
  Beat confidence stays zero until corroboration; `meter_stability` also weights the cultural tempo prior within `temporal_basin`.
- Production timing follows habitat radiation, while ListenerTwin timing follows presentation audio.
- The top-level `temporal_meter_t2 = true` opts the production meter into continuous raw habitat-T2 recurrence and later forecast confirmation.
  Its default is false; it shares the existing meter and is independent of the `[temporal_t2]` group-accent path.
- Optional whole-bus T2 preprocessing supplies direct group accents and Periodic arrival forecasts.
  Arrival costs feed the configured participation comparison; representative body-onset footprints can replace its energy proxy.
- Body-footprint delivery uses deterministic observation cutoffs in offline renders and preserves source-generation identity.
  Participation reports expose decision terms, observation coverage, and actual-onset joins.
- Terrain sampling outside the valid frequency range returns zero; scan-length mismatches remain hard errors.
  Latest analysis delivery retains the newest result when its queue is full.
- Habituation defaults have one definition; the base consonance PMF is normalized once, independently of erosion.

### Sound bodies

- `render_prototype = true` opts both the instrument and offline renderer into excitation-based synthesis; legacy rendering remains the default.
  ADSR shapes excitation, body radiation has separate state, and closed tails retain their source-generation identity.
- Excitation Sine/Harmonic follows the requested attack without added free ringing; fluctuation is disabled by default.
- Optional body-aware Field birth placement scores supported Sine/Harmonic recipes using integrated body spectra.
  Legacy final respawn selection also uses body scores for supported policy/family combinations; native final selection retains point scoring.
- `[body_metabolism]` with `enabled = true` uses current-position body scoring, source-PCM self-subtraction, and fair round-robin updates.
  Sine/Harmonic support both renderers; unavailable or unsupported evaluations use point scores, and unvisited Voices retain their last score.
- Block rendering shares oscillator kernels and reuses unchanged oscillator/modal coefficients and roughness geometry.
  Tone retirement is checked once per source generation; energy spans split at bank refreshes and modal forecasts match rendering magnitude.
- Tone updates from other source generations are ignored, and source energy remains attributed across slot reuse.

### API and report changes

| Previous API | Current API |
| --- | --- |
| `pitch_smooth(tau_sec)` | Removed; it had no runtime reader |
| `variant(spec)` | Assign the value and apply builders to the copy |
| `selection_approx_loo(true/false)` | `viability_scope("environment"/"total")` |
| `respawn_min_c_level(level)` | `respawn_min_consonance(level)` |
| `leave_self_out_mode(name)` | Removed; one self-exclusion method remains |
| `leave_self_out_harmonics(count)` | Removed; the body projection supplies the partials |
| `set_control_update_mode(name)` | `control_update_mode(name)` |
| `set_scaffold_off()` | `scaffold_off()` |
| `set_scaffold_shared(freq_hz)` | `scaffold_shared(freq_hz)` |
| `set_scaffold_scrambled(freq_hz, seed)` | `scaffold_scrambled(freq_hz, seed)` |

- `unison`, `top_k`, `random_candidates`, and `respawn_capacity` take integers only.
  Floating-point parameters accept integer arguments where applicable.
- `pitch_apply_mode`: `gate_snap`/`glide`/`rearticulate`; `pitch_core`: `hill_climb`/`peak_sampler`.
- `move_cost_time_scale`: `legacy`/`proposal_interval`.
- `rhythm_reward`: `attack_phase_match`/`none`; `set_pitch_objective`: `consonance`/`dissonance`.
- `control_update_mode`: `snapshot_phased`/`sequential_rotating`.
- Participation JSONL renames `observed_external_band_energy` to `perc_external_band_energy`
  and `memory_external_band_energy` to `perc_memory_external_band_energy`; body observations expose capture state.
- Rust callers use `Landscape`; the `LandscapeFrame` alias was removed.
  Removed internal fields and unused update APIs have no compatibility aliases.

### Developer

- Streaming, body analysis, and exact leave-self-out evaluation share perception scratch and numerical kernels.
  Analysis clones at publication; participation, pitch proposals, social updates, and no-death respawn reuse storage.
- Allocation profiling and assertions require `profile-alloc`; runtime profiles record the work performed along enabled paths.
- Runtime, phonation, and scripting modules are split by responsibility.
  The [documentation guide](docs/README.md) links current plans, preserved histories, design records, and operating instructions.
- CI checks formatting, all-target Clippy, Python tests, English/Japanese books, allocation profiles, and release recovery.
  Linux also checks `plotcheck` and `--no-default-features`; Rust and scientific Python dependencies are pinned.
- Documentation-only changes skip Rust CI, and superseded runs are cancelled.
  Concurrent profile/listener fixtures use unique names; render-binary identification and failure tests respect platform differences.
- The tracked `.githooks/pre-commit` checks formatting without staging files; enable it with `git config core.hooksPath .githooks`.
  `just test` records full Rust output and exit status; Python tests live under `scripts/tests`.
- Successful render tests remove temporary output; failed-output retention is bounded.
- The public site uses Astro; English/Japanese book HTML is built during site deployment rather than tracked in Git.
