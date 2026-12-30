# Consonance Field — A Terrain for Evaluating Pitch

Conchordal's perception core (the **Landscape**) analyzes the habitat bus in
log-frequency space and computes two sensory potentials: **roughness**
(amplitude-modulation beating within critical bands) and **harmonicity**
(periodicity and virtual-root support). Their combination is the **Consonance
Field**, the terrain read by placement, pitch movement, viability, and
landscape-aware timbre.

Every inhabitant routed to `habitat_bus` deforms this terrain for every other
inhabitant; a `presentation_bus`-only voice does not. Harmony emerges from that
physical feedback rather than from a chord chart. See
[Voice and Landscape — Sound–Environment Feedback](ecological_loop.md) for how
potential, score, level, mass, and density relate.

## Placing into the field: `consonance`, `dissonance`, `edge`, `gap`

A field placement names a region of the live terrain and realizes it either as
a stochastic **density cloud** (the default) or as a deterministic extremum
with `.peak()`:

- `consonance` — high-consonance positions (harmonic centers and fusion).
- `dissonance` — low-consonance positions (beating, clusters, and strain).
- `edge` — the boundary between consonance and dissonance (metastable middle).
- `gap` — empty spectral registers (low occupancy; fills open space).

`consonance(root_hz)` takes a harmonic window around a root (use `.range(lo,
hi)` for frequency multiples, default `1.0` to `4.0`); all four targets also
accept an absolute `(min_hz, max_hz)` band. Use `.count(n)` for founder count
and `.spacing(min_erb)` to separate voices in ERB units (default `1.0` ERB for
`consonance`).

A Voice placed with `consonance` tunes its partials to the ones already
sounding, so partials that coincide do not beat. Later moves by
`seek_consonance()` can still land a few cents off. For beating on purpose, give
the pitch with `at(hz)` or layer the Voice with `unison()` and `spread()`.

```rhai
let anchor = harmonic()
    .amp(0.06)
    .sustain()
    .anchor();

let voice = harmonic()
    .amp(0.04)
    .sustain();

section("field placement", || {
    place(anchor, at(110.0));
    wait(1.0);

    place(voice, consonance(110.0).peak().range(1.0, 4.0).count(6).spacing(0.9));
    wait(6.0);
});
```

Without `.peak()`, the same target yields a density cloud distributed across
supported regions:

```rhai
let cloud = harmonic().amp(0.035).sustain();

place(cloud, consonance(90.0, 1200.0).count(10).spacing(0.8));
wait(8.0);
```

Field-agnostic placements are `random(min_hz, max_hz)` (log-uniform), `at(hz)`
(exact frequency), and `line(start_hz, end_hz)` (linearly spaced endpoints).

## Placement tension: `tension(τ)`

`tension(degree)` (`degree` in `[0, 1]`, valid on `consonance()`) shifts
placement from the strongest consonance peak toward a more tense, metastable
step below the range maximum. At `0`, ordinary consonance placement is
unchanged; higher values aim proportionally lower in field score. Combine with
`.peak()` for a sharp metastable step, or leave as a cloud to gather voices
around that tension level.

```rhai
let tense = harmonic().amp(0.035).sustain();

// A metastable step below the strongest peak -- placed, not resolved.
place(tense, consonance(110.0, 1200.0).peak().tension(0.4).count(6).spacing(0.8));
wait(6.0);
```

## Naming frequencies: ratios of a root

When writing explicit frequencies with `at()` or `line()`, anchor one sounding
root in Hz and express other pitches as frequency ratios — `root_hz * 1.5`,
`root_hz * 4.0 / 3.0`, `root_hz * 2.0`. Ratios are what the auditory field
actually responds to, keeping the script in physical pitch relationships rather
than importing an equal-tempered grid.

```rhai
let root_hz = 110.0;
let voice = harmonic().amp(0.04).sustain();

place(voice, at(root_hz * 1.5));
wait(2.0);
```

## Consonance movement: `seek_consonance`

Add `seek_consonance()` when Voices should actively move toward better field
positions after entry. Shape the motion with:

- `glide(tau_sec)` — smooth pitch sliding time constant (default `0.30` s).
- `temperature(value)` — search exploration (`0` settles greedily on better
  peaks; higher values accept restless, exploratory moves — the movement twin
  of placement `tension()`).
- `avoid_neighbors(strength)` — crowding repulsion so moving Voices spread out
  rather than collapsing onto a single peak (optional second argument sets the
  width in cents).
- `proposal_interval(seconds)` — how often a Voice proposes a new destination.
- `move_on(rate)` — how often a settled Voice leaves for another peak of its own
  score, in departures per second (default `0`). A settled Voice otherwise moves
  only when `temperature()` accepts a worse pitch. With `move_on()`, the rate sets
  how often it moves and `temperature()` sets how freely it chooses among the
  peaks. It always lands on a peak at least 50 cents away.

```rhai
let mover = harmonic()
    .amp(0.045)
    .sustain()
    .seek_consonance()
    .glide(0.35)
    .avoid_neighbors(0.6)
    .temperature(0.15);

place(mover, consonance(80.0, 900.0).count(8));
wait(12.0);
```

The opposite of movement is `anchor()`, which holds a Voice at its placed
pitch so it shapes the terrain without drifting. With `at(hz)`:

- Without `seek_consonance()`, `at(hz)` fixes the pitch.
- With `seek_consonance()`, `at(hz)` sets only the starting pitch and lets the
  Voice move from there. Calling `anchor()` or `freq(hz)` later locks it again.

### How pitch changes become sound

Three flat verbs control how an adopted pitch reaches the sounding Tone — both
on a `PopulationSpec` and live on a placed `Population`:

| Verb | Effect |
|---|---|
| `glide()` / `glide(tau)` | Slide smoothly toward each adopted pitch (default for `sustain().seek_consonance()`). |
| `reattack_above(cents)` | Re-attack when net displacement from the last onset exceeds `cents`; smaller moves glide using `glide(tau)`. `reattack_above(0)` re-attacks on every adopted pitch change. |
| `gate_snap()` | Hold the latest adopted pitch and snap to it at the next sounded rhythmic opportunity (default for finite `cycles()` voices). |

On a `PopulationSpec`, `reattack_above(cents)` and `glide(tau)` compose in
either order (`reattack_above(50).glide(0.03)` equals
`glide(0.03).reattack_above(50)`). Incompatible choices on the same axis (such
as `gate_snap()` with `glide()` or `reattack_above()`) fail cleanly at
`place()`.

```rhai
let moving = harmonic()
    .sustain()
    .seek_consonance()
    .reattack_above(50)
    .glide(0.03);

let voices = place(moving, consonance(220.0, 660.0).count(2));
wait(4.0);
voices.reattack_above(100);
wait(4.0);
voices.glide();
wait(4.0);
release(voices);
```

Switching live between `glide()`, `reattack_above()`, and `gate_snap()` keeps
the sounding Tone alive without forcing an extra attack. For how pitch changes
interact with rhythmic clocks, ties, policy persistence, and rests, see
[Rhythm — Opportunities, Actions, and Rest](rhythm.md).

## Shaping the terrain globally

Director verbs shift how the modeled listener values the field from the current
script time onward without altering raw roughness or harmonicity sensation:

- `set_roughness_aversion(weight)` — how strongly roughness is penalized
  (default `1.0`; `0` ignores roughness).
- `set_harmonicity_preference(weight)` — how strongly harmonic support is
  favored (default `1.0`; `0` removes harmonicity from valuation).
- `set_pitch_objective("consonance" | "dissonance")` — invert the valuation
  sign so moving Voices actively seek tension instead of resolution.

## Landscape-aware timbre

For `modal()` bodies, the field can also choose a Voice's partial ratios at
placement:

- `landscape_density_modes()` — picks the strongest separated positions from
  the live consonance density mass (sharpened by `.gamma(g)`).
- `landscape_peaks_modes()` — picks the strongest separated local peaks of the
  Consonance Field.

```rhai
let shimmer_modes = landscape_density_modes()
    .count(10)
    .range(1.0, 5.5)
    .gamma(1.6)
    .spacing(0.7);

let shimmer = modal()
    .amp(0.025)
    .sustain()
    .seek_consonance()
    .modes(shimmer_modes)
    .brightness(0.7);

place(shimmer, consonance(200.0, 1600.0).count(4));
wait(8.0);
```

Other mode constructors include `harmonic_modes()`, `odd_modes()`,
`power_modes(beta)`, `stiff_string_modes(stiffness)`, `custom_modes([ratios])`,
and `modal_table(name)`.

## Remembering heard periodicity

Declare `remember_pitch_set(weight)` (research build only, default `0`) before scene
actions to accumulate a running periodicity distribution from the mixed habitat
audio at 48 kHz. Free `seek_consonance()` Voices then include the strongest and
nearest remembered peaks among their pitch candidates, letting recurring
registers persist organically without introducing a fixed scale or pitch-class
grid. See [Musical Memory and Form](memory_and_form.md) for the other memory
and harmonic-context layers.

Samples for this chapter: `samples/02_constellation.rhai` (placement) and
`samples/06_tension.rhai` (`temperature()`).
