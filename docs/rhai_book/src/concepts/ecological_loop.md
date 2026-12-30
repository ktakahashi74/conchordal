# Voice and Landscape — Sound–Environment Feedback

Any inhabitant routed to the habitat bus — whether a **Voice**, a **Flora**, or
a **Rain** — reshapes the **Landscape**. The reshaped Landscape then alters
placement, pitch movement, growth, impact decay, and survival for every
inhabitant listening to it. This chapter traces that shared sound-to-terrain
feedback loop and the energy, death, and respawn dynamics it drives in Voices.

```text
Voice / Flora / Rain
    |-- presentation bus --> audience / ListenerTwin
    |
    `-- habitat bus --> Landscape --> placement, movement, viability, meter
                              ^                         |
                              `------ new sound <------'
```

By default every inhabitant feeds both buses, so the audience and the ecology
share the same physical sound. Splitting the two buses is an intentional
compositional choice; see [Routing and the Listener Twin](routing.md).

## From sound to terrain

The Landscape analyzes the habitat bus in log-frequency space and derives:

- **roughness potential**: beating and interference within critical bands;
- **harmonicity potential**: periodicity and virtual-root support across
  harmonics;
- **Consonance Field**: the combined pitch-evaluation terrain read by
  placement, movement, and viability.

Because these scans come from live audio rather than symbolic note lists,
`consonance(...).peak()` has no fixed scale — its peaks move whenever the
sounding scene changes.

## Score, level, mass, and density

Several quantities derive from the same terrain and serve different roles:

| Representation | Range | Used for |
|---|---:|---|
| potential | kernel-dependent | Raw roughness and harmonicity output. |
| field score | unbounded real value | Ranking positions, hill-climb, and placement `tension()`. |
| field level | `0..1` | Bounded sigmoid fit for viability and threshold checks. |
| density mass | non-negative | Unnormalized placement weight before sampling. |
| density / PMF | sums to 1 over the range | Stochastic cloud placement. |

`.peak()` chooses a deterministic extremum, whereas the default cloud placement
samples the normalized density so multiple Voices spread across supported
regions instead of collapsing onto a single bin. Report fields keep the same
naming distinction (for example `mean_c_field_score` vs `mean_c_field_level`).

## Placement is not movement

Placement decides *where* founder Voices enter; pitch policy decides *what they
do afterward*.

```rhai
let fixed_strain = harmonic()
    .amp(0.035)
    .sustain()
    .anchor();

let resolving_strain = harmonic()
    .amp(0.035)
    .sustain()
    .seek_consonance()
    .glide(0.4);

section("two responses to dissonance", || {
    place(fixed_strain, dissonance(140.0, 900.0).count(3));
    place(resolving_strain, dissonance(140.0, 900.0).count(3));
    wait(6.0);
});
```

Both Populations enter a dissonant region. One holds that tension; the other
treats it as a departure point toward consonance.

## Evaluate the environment, not the self

Because a Voice feeds the habitat bus, a loud Voice could look consonant merely
by hearing its own harmonics. Conchordal therefore separates **environment
evaluation** from **total-field evaluation** by subtracting each Voice's actual
radiated habitat PCM before running the auditory front end on the remainder:

- **Viability (`consonance_viability()`)** uses environment-relative evaluation
  by default so a Voice must fit the *rest* of the scene to survive. Pass
  `viability_scope("total")` only when self-support is explicitly intended.
- **Pitch movement (`leave_self_out()`)** defaults to `false` for Voices and
  `true` for Flora (whose many partials easily build a self-sustaining harmonic
  lattice). Enable `.leave_self_out()` on a moving Voice so it chooses pitch
  purely against external sound.
- **Outgoing release tails (`tail_roughness_aversion(w)`)** (research build only): when
  `leave_self_out(true)` is active on a re-attacking Voice, `w` in `[0, 1]`
  (default `0`) blends roughness against the Voice's own outgoing release tail
  back into candidate scoring while keeping harmonicity self-excluded. Use `0`
  to ignore self-overlap (useful for fast or pedal-like passages) and larger
  values up to `1` to steer fresh attacks clear of clashing with their own
  decaying tail.

## Energy, death, and replacement

Each Voice carries normalized energy in `[0, 1]`. Mortality becomes active
whenever you configure lifecycle parameters on a `PopulationSpec`:

1. `endurance(seconds)` sets the nominal lifetime at zero field fit (excluding
   the release tail).
2. `recovery(seconds)` enables continuous recharge scaled by
   `consonance_viability(low, high)` (written in unbounded field scores).
3. `attack_cost_fraction()` and `attack_recharge_fraction()` add a per-onset
   energy economy where consonant attacks replenish energy and dissonant
   attacks drain it.
4. `dissonance_penalty()` controls how strongly good fit extends life beyond
   zero-fit endurance.
5. When energy reaches zero, the Voice enters its release fade and dies.
6. If a respawn policy is configured, the Population creates a replacement.

```rhai
let settlement = consonance(70.0, 1100.0).spacing(0.8);

let ecology = harmonic()
    .entrained()
    .cycles(2)
    .seek_consonance()
    .endurance(8.0)
    .recovery(4.0)
    .attack_cost_fraction(0.017)
    .attack_recharge_fraction(0.70)
    .consonance_viability(0.32, 0.82)
    .respawn_consonance()
    .respawn_capacity(8)
    .respawn_settle(settlement);

place(ecology, consonance(70.0, 1100.0).count(8));
wait(20.0);
```

Choose the respawn policy that matches the musical lineage you want:

- `respawn_random()` — draws candidates from the Population's placement without
  parent lineage, weighted by the live scene score (not uniform random).
- `respawn_hereditary(sigma_oct)` — picks an energy-weighted living parent,
  proposes nearby offspring (Gaussian width in octaves), and keeps the best
  Consonance Field level.
- `respawn_consonance()` — chooses among high field-score peaks biased around
  an energy-weighted living parent. Combine with `respawn_spacing(cents)` to
  favor pitches away from other living habitat Voices. If the local search
  finds no free position, the replacement keeps the original pitch. In that
  case the `respawn` record reports `spacing_met` as `false`. Like founders
  placed with `consonance()`, each replacement tunes its partials to the ones
  already sounding.
- `respawn_capacity(n)` sets the maximum living membership (at least the
  founder count); `respawn_settle(placement)` overrides the region from which
  replacements are drawn; `respawn_min_consonance(level)` sets a minimum
  acceptance level (a refused seat stays open and tries again about every two
  seconds); `respawn_background_death_rate(rate)` adds steady turnover.

Respawn preserves the `Population` and its `population_id` while individual
`voice_id` and `generation` values advance.

## Runtime feedback and human revision

Two distinct loops shape a piece:

- **Runtime feedback** is automatic: radiated sound reshapes the Landscape,
  which redirects movement, timing, and survival.
- **Human revision** happens between runs: listen, inspect a JSONL report if
  needed, adjust the scenario, and perform again (see
  [Performance](../tutorial/observing.md)).

Sample for this chapter: `samples/05_generations.rhai` (energy, death, and
replacement).
