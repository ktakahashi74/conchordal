# Musical Memory and Form

The memory, harmonic valuation and relations, expressive ending, and listener-profile controls on this page require a `--features research` build. The Harmony display and `harmonic_rhythm()` are available in the default build.

Beyond moment-to-moment roughness, harmonicity, and beat tracking, Conchordal
provides optional higher-level layers for melodic memory, local phrasing, heard
tonal and harmonic context, shared harmonic pacing, and expressive endings. All
of these layers start **neutral (`0`) by default** so simple scenes rely purely
on the sensory terrain; activate individual controls or choose a listener
profile when a piece calls for them.

## Melodic memory and local phrasing

Three per-Population modifiers let a sustained, stepwise Voice respond to its
own recent melodic history. All three are initial-only and require free
`seek_consonance()` with `sustain()` and discrete pitch (`reattack_above(0)` or
`gate_snap()`):

- **`follow_own_sequence(w)`** (default `0`, example `0.05`): trains a
  per-Voice PPM-Decay sequence model on the Voice's own committed pitch
  intervals (rounded to semitones for learning while keeping actual sound
  continuous) and adds the log-probability advantage to pitch candidates.
  Respawn replacements inherit the weight with fresh memory.
- **`melodic_continuity(w)`** (default `0`, example `0.0008`–`0.1`): fits an
  online von Hippel AR(1) range-and-mobility predictor once at least four
  committed onsets establish positive variance, replacing the default movement
  cost and fixed-center tessitura gravity with the predictor's log-density
  preference. Combines cleanly with `follow_own_sequence()`.
- **`phrase_boundary(w)`** (default `0`, `sine()` only): runs an online Local
  Boundary Detection Model (LBDM) over a six-onset window of the Voice's own
  executed notes and softens the next opportunity's Tone amplitude by
  `1 / (1 + w * B)` after a confirmed local boundary `B`.

```rhai,research
let voice = sine()
    .sustain()
    .entrained()
    .seek_consonance()
    .reattack_above(0)
    .follow_own_sequence(0.05)
    .melodic_continuity(0.001)
    .phrase_boundary(1.0);

let p = place(voice, consonance(220.0, 880.0));
wait(12.0);
release(p);
```

## Heard tonal and harmonic context

Several scene-level and per-Population controls respond to the wider harmonic
context heard on `habitat_bus`:

### Tonal context (`follow_tonal_context`)

`follow_tonal_context(w)` (initial-only, default `0`, 48 kHz) scores pitch
candidates against a short-term periodicity memory of recently heard habitat
sound (respecting `leave_self_out()`), and feeds the same fit into `dwell()`.
It applies to free sustained `seek_consonance()` Voices with
`reattack_above(0)` (no glide or `articulation_persistence()`). When enabled,
startup builds a shared probe lookup table (roughly 1 GB and ~80 seconds on a
typical workstation). In `endless()` pieces, declare `observe_tonal_context()`
before the first `wait()`.

```rhai,research
let voice = modal()
    .sustain()
    .metric()
    .seek_consonance()
    .reattack_above(0)
    .dwell(0.6)
    .follow_tonal_context(0.25);

let p = place(voice, consonance(196.0, 784.0));
wait(12.0);
release(p);
```

For longer-term periodicity reuse across a whole scene, see
`remember_pitch_set(weight)` in
[Consonance Field](consonance.md#remembering-heard-periodicity).

### Shared background pacing (`harmonic_rhythm`)

`harmonic_rhythm(N)` (scene-wide initial setting, default `0`) paces background
changes onto shared opportunities every `N` beats of the habitat meter (`1` =
every beat, `4` = every four beats). It applies to all Flora and to sustained
free Voices with `reattack_above(0)`, letting slow harmonic shifts move
together without introducing chord tables or written progressions. Respawn
replacements enter one per shared opportunity; releases are never delayed.

### Vertical harmonic support preferences

Three cursor events shape how Voices (with `leave_self_out(true)`) and Flora
(with `residual(false)`) weigh multi-partial harmonic support across the live
scene. All three default to `0` and take effect from the current script time:

- `set_support_focus_preference(weight)` — signed preference for concentrated
  harmonic support (positive favors focus, negative favors diffusion).
- `set_support_conflict_preference(weight)` — signed preference for competing
  harmonic templates (positive favors harmonic ambiguity/conflict, negative
  favors single-template agreement).
- `set_related_novelty_preference(weight)` — nonnegative preference for new
  partials that share harmonic support with heard sound without duplicating
  already dense frequencies.

### Learned harmonic relations and continuation

Two cursor events (`[-1, 1]`, default `0`) learn multi-source harmonic
transitions online from the live scene without fixed key profiles or chord
tables:

- `follow_harmonic_relations(weight)` — among changing pitch destinations,
  positive values favor learned harmonic support and negative values favor
  departure.
- `follow_harmonic_continuation(weight)` — favors holding a current pitch,
  waiting at an opportunity, retaining a Flora lane, or deferring respawn when
  learned continuation supports it (negative favors departure).

In `endless()` scores, declare `observe_harmonic_relations(max_sources)` before
the first `wait()` if either weight will become nonzero.

## Expressive ending (`expressive_section`)

`expressive_section(name, arch_weight, ritard_weight, callback)` shapes the
final section of a finite piece with a loudness arch and a shared slowing clock
(`arch_weight` and `ritard_weight` in `[0, 1]`, neutral at `0`). It scopes and
releases populations just like `section()`.

```rhai,research
temporal_basin(1.6, 2.4);
meter_stability(0.55);

let pluck = modal()
    .metric()
    .cycles(1)
    .modes(stiff_string_modes(0.004).count(12))
    .brightness(0.42)
    .adsr(0.004, 0.18, 0.0, 0.35)
    .amp(0.04);

let pulse = place(pluck, line(196.0, 392.0).count(3));
section("opening", || {
    wait(4.0);
});
expressive_section("ending", 1.0, 1.0, || {
    wait(8.0);
    release(pulse);
});
```

`expressive_section()` supports held non-reattacking Voices and finite
`metric()` Voices; all populations must be released by its end, and at most one
nonzero expressive section may appear. Flora, `entrained()`, `flow()`,
sustained `metric()`, and `rest()` are outside its scope and trigger a warning
that skips the effect cleanly.

## Listener profiles (`listener_profile`)

Declare `listener_profile("sensory")` (default) or `listener_profile("tonal")`
at the top of a script before any scene actions or scopes:

- `"sensory"` leaves every optional cognitive axis at `0`.
- `"tonal"` turns on a bundled set of audition weights where each inhabitant
  supports them: `follow_own_sequence(0.05)`,
  `melodic_continuity(0.00076066292)`, `phrase_boundary(1.0)`, and an implicit
  `1.0 / 1.0` arch and ritard on the final completed `section()` when the scene
  satisfies `expressive_section()` rules. `follow_tonal_context()` is excluded
  because of its table startup cost.

Any explicit weight on a `PopulationSpec` or `expressive_section()` — including
`0` — overrides the profile, and unsupported voices or sections are skipped
silently. See [Mechanism Evidence and Choices](evidence.md) for how these
layers are classified.
