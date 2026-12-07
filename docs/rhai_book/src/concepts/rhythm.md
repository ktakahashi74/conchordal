# Rhythm — Opportunities, Actions, and Rest

In Conchordal, rhythm is never a fixed timeline of commanded triggers. A single
shared meter listens strictly to the sound radiated onto `habitat_bus`, and
each Voice decides what to do whenever its own clock reaches an **opportunity**.
The timing surface splits cleanly into four orthogonal parts — opportunities,
actions, rest and response, and the director's rhythmic terrain — that compose
in any builder order.

## 1. Opportunities: `metric`, `entrained`, and `flow`

Choose at most one timing verb on a `PopulationSpec` (calling two distinct
timing verbs on the same spec is an error at `place()`):

| Verb | Relationship to heard sound | Default `entrainment()` | Tempo reference |
|---|---|---|---|
| `metric()` | Pulls rate and phase toward the acoustically confirmed shared beat; free-runs with independent initial phase before confirmation. | `0.95` | Scene `temporal_basin()` center (default `2` Hz). |
| `entrained()` | Adapts its participation cadence toward heard recurrences near its own bodily rate, choosing to sound, wait, or skip based on overlap cost. | `0.5` | Per-Voice `intrinsic_rate()` (default `2` Hz). |
| `flow()` | Draws bounded, irregular renewal intervals at its own bodily scale without adapting its period to a shared pulse; acoustic context still weighs sounding, waiting, or skipping. | `0.05` | Per-Voice `intrinsic_rate()` (default `2` Hz). |

Modifiers refine any timing choice independent of builder order
(`metric().entrainment(0.8)` equals `entrainment(0.8).metric()`):

- `entrainment(strength)` — weight in `[0, 1]` controlling how strongly heard
  sound shapes rate/phase attraction (`metric()`) or acoustic participation
  costs (`entrained()`, `flow()`). At `0`, acoustic timing influence is turned
  off (`flow()` still draws irregular renewal intervals).
- `intrinsic_rate(hz)` — sets the bodily scale (`0.01..=200` Hz, default `2`
  Hz) for `entrained()` and `flow()`. The same bodily period (`1/hz`) scales
  finite note lengths (`cycles()`) and `rest(periods)` together, while ADSR
  release stays in physical seconds.
- `rhythm_role("beat" | "subdivision" | "accent" | "texture")` — chooses the
  Voice's metrical role on `metric()`. `accent` radiates a stronger onset so a
  recurring downbeat can organically seed an emergent measure through real
  sound.
- `microtiming(offset)` — signed beat-phase offset in `[-0.5, 0.5]` for
  `metric()` (`0.5` targets the half-beat).
- `measure_accent(amount)` — weak onset emphasis (`[0, 1]`, default `0`)
  aligned with an emergent measure whenever the meter detects one; never forces
  a grouping on uniform input.
- `sway(octaves)` — lets a Population's participation density drift slowly with
  a shared 1/f fluctuation (`[0, 4]` octaves, default `0`), thinning
  opportunities without shifting their timing.

```rhai
meter_stability(0.85);
temporal_basin(1.8, 2.2);

let pulse = harmonic().metric().rhythm_role("accent").cycles(2);
let flock = harmonic().entrained().intrinsic_rate(1.6).cycles(2);
let drift = harmonic().flow().intrinsic_rate(1.2).cycles(1);
let offbeat = harmonic().metric().microtiming(0.5).cycles(2);

place(pulse, at(110.0));
place(flock, consonance(110.0).peak().count(3));
place(drift, consonance(300.0, 1200.0).count(4));
place(offbeat, at(220.0));
wait(12.0);
```

## 2. Actions: turning opportunities into notes

An opportunity is not automatically an attack. Duration, sustain, pitch change,
ties, and policy persistence determine whether an opportunity starts a new
Tone, extends a living Tone, or glides:

- **Continuous hold (`sustain()` alone)**: one Tone starts at placement and
  holds until release.
- **Finite pulsed notes (`metric()`, `entrained()`, or `flow()` with
  `cycles(n)`)**: each sounded opportunity opens a finite note lasting `n`
  rhythmic cycles (`flow()` multiplies finite holds by three). Pitch snaps at
  each onset by default (`gate_snap()`).
- **Sustained timing (`sustain()` + `metric()`, `entrained()`, or `flow()`, in
  either order)**: keeps a Tone sounding continuously between opportunities.
  Choosing to sound at an opportunity releases the previous Tone (letting its
  tail decay naturally) and attacks a fresh Tone; waiting or skipping keeps the
  living Tone unbroken.

Combine sustained timing with a pitch-change verb to control how pitch
proposals and rhythmic opportunities meet:

| Combination | Behavior |
|---|---|
| `sustain().glide(tau)` | Continuous Tone; pitch glides smoothly with time constant `tau`. |
| `sustain().reattack_above(0)` | Continuous Tone without a clock; every newly adopted pitch triggers a fresh attack immediately. |
| `sustain().reattack_above(50).glide(0.03)` | Without a clock: moves up to 50 cents glide; larger moves re-attack on adoption. |
| `sustain().entrained().glide(0.03)` | Sounded opportunities attack at the current body pitch while pitch moves glide between them. |
| `sustain().flow().gate_snap()` | Adopted pitch waits as a pending target until the next sounded opportunity attacks it. |
| `sustain().metric().reattack_above(50).glide(0.03)` | Small moves (up to 50 cents) glide immediately; larger moves wait for the next sounded beat. |

Two additional modifiers shape sustained articulation on free-pitch
`gate_snap()` / `reattack_above()` Voices:

- **`tie(p)`** (`p` in `[0, 1]`): probability of extending the living Tone
  instead of re-attacking at an opportunity that has no pending pitch target.
  Defaults to `1` for `sustain().metric()` (attack only when pitch changes,
  unless you write `tie(0)`) and `0` for `sustain().entrained()` /
  `sustain().flow()`.
- **`articulation_persistence(p)`** (`p` in `[0, 1]`, default `0`, requires a
  positive `reattack_above(cents)` threshold): adds policy inertia so a Voice
  tends to stay either in connected gliding passages or in articulated attacks
  across several consecutive events rather than flipping on every move.

```rhai
let strand = harmonic()
    .sustain()
    .entrained()
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03)
    .tie(0.5)
    .articulation_persistence(0.75);

let voices = place(strand, consonance(220.0, 660.0).count(2));
wait(8.0);
voices.glide();
wait(4.0);
release(voices);
```

Switching live between `glide()`, `reattack_above()`, and `gate_snap()` on a
placed `Population` preserves the sounding Tone and cancels only pending
unrendered requests.

## 3. Rest and response

Four composer controls open space between phrases or let local acoustics
modulate how often a Voice looks for a new pitch:

- **`cycles(n)` + `rest(periods)`** (on `sustain()` with `metric()`,
  `entrained()`, or `flow()`): bounds each sustained span to `n` cycles, lets
  its release tails finish completely, and then waits `periods` bodily cycles
  (default `1`) before the next legal opportunity may sound. If no timing verb
  is written, `sustain().cycles(n).rest(p)` defaults to `entrained()`.
- **`rest_on_habituation(w)`** (default `0`, on `sustain()` with `metric()`,
  `entrained()`, or `flow()`): ends sustained spans probabilistically as
  repeated attacks near the Voice's pitch become habituated in the habitat,
  then lets the Voice return after its tails finish and private recovery
  completes.
- **`dwell(w)`** (research build only, default `0`, on free `seek_consonance()`): slows pitch
  proposals while the habituated field level at the current pitch is high, and
  accelerates them when the pitch loses support (for `w > 1`, proposals pause
  at strongly supported pitches until habituation or a scene change erodes
  them).
- **`respond_to_onsets(w)`** (default `0`, requires `sustain()`,
  `seek_consonance()`, `reattack_above(0)`, and `leave_self_out(true)`): brings
  the next pitch proposal forward whenever new unhabituated onsets are heard
  outside the Voice's own sound, while keeping at least one ordinary proposal
  cycle after every pitch change.

```rhai
let breathing = harmonic()
    .sustain()
    .entrained()
    .cycles(1)
    .rest(1.5)
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03);

let voices = place(breathing, consonance(220.0, 660.0).count(2));
wait(8.0);
release(voices);
```

## 4. Director's rhythmic terrain

One shared acoustic-flux meter serves the entire ecology — Voices, Flora, and
Rain alike. It listens strictly to the positive spectral flux of the mixed
`habitat_bus` audio, tracking a beat layer together with integer-ratio
subdivision and measure layers whenever sound corroborates them.

Two scene-wide initial settings shape that meter without ever scheduling a note:

- `temporal_basin(min_hz, max_hz)` — defines the preferred tempo band in Hz.
  Its center (default `2` Hz) sets the starting pace for `metric()` Voices and
  for Flora, and attracts the emerging beat according to `meter_stability()`.
  `entrained()` and `flow()` keep their own `intrinsic_rate()`.
- `meter_stability(value)` — attractor depth in `[0, 1]` (default `0`). Higher
  values help a real periodicity lock in more readily and pull ambiguous
  tempi toward the `temporal_basin()` center; it never fabricates a beat out of
  silence or non-metric noise.

### Research controls

- **`temporal_meter_t2 = true`** (top-level `config.toml` key, default
  `false`): lets the shared meter infer recurrence directly from continuous
  habitat filterbank output instead of onset flux peaks.
- **`scaffold_off()`, `scaffold_shared(hz)`, `scaffold_scrambled(hz, seed)`**:
  impose an external reference pulse for comparison assays; omit them in normal
  compositions.
- **`syncopate(w)`** (with `observe_felt_beat()` in endless scores): research
  control for testing felt-beat confirmation and half-beat deferral on
  `metric()` Voices.

For melodic sequence memory, local phrase boundaries, harmonic rhythm, and
expressive endings, see [Musical Memory and Form](memory_and_form.md).

Samples for this chapter: `samples/11_heartbeat.rhai` (`metric()`),
`samples/12_murmuration.rhai` (`entrained()`) and `samples/13_flow.rhai`
(`flow()`) set the three timing verbs side by side.
`samples/14_stone_and_wire.rhai` and `samples/15_folded_air.rhai` turn
opportunities into finite notes, held lines, and rests.
